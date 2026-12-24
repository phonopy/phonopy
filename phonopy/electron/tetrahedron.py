# SPDX-License-Identifier: BSD-3-Clause
"""Electronic thermal properties by the linear tetrahedron method.

The electronic states themselves and their file format are in
phonopy.electron.states, and the sum over irreducible k-points, which is
what runs where there is no sampling grid, in phonopy.electron.kpoint_sum.

"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from phonopy.electron.states import (
    ElectronicStates,
    ElectronicThermalProperties,
    entropy_terms,
    fermi_dirac_occupation,
    heat_capacity_from_moments,
    prepend_zero_kelvin,
    resolve_spin_degeneracy,
)
from phonopy.phonon.grid import (
    BZGrid,
    get_grid_shift_from_kpoints,
    get_ir_grid_points,
    get_ir_kpoint_map,
)
from phonopy.phonon.spectrum import TetrahedronDOSAccumulator
from phonopy.physical_units import get_physical_units
from phonopy.structure.symmetry import Symmetry

# Temperature in K standing in for 0 K, where k_B T is a division by zero.
_ZERO_TEMPERATURE = 1e-10


class _TetrahedronElectronicStates:
    """One set of electronic states set up for the tetrahedron method.

    The instance holds the BZ grid, its irreducible k-points and the
    eigenvalues mapped onto them. Building these takes longer than integrating
    at a few energies. compute_thermal_properties_by_tetrahedron integrates
    the same states twice, first to find the chemical potential at 0 K and
    then to build the density of states, so it builds one instance and uses
    it for both.

    Parameters
    ----------
    electronic_states : ElectronicStates
        States carrying kpoints, mesh and cell.
    symmetrize_tetrahedra : bool, optional
        Average the tetrahedron weights over the point group. Default is False.

    """

    def __init__(
        self,
        electronic_states: ElectronicStates,
        symmetrize_tetrahedra: bool = False,  # CHANGE-AT-V5: default True
    ) -> None:
        """Init method."""
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        states = electronic_states
        if states.kpoints is None or states.mesh is None or states.cell is None:
            raise ValueError(
                "The tetrahedron method needs kpoints, mesh and cell on the "
                "ElectronicStates; without them only the k-point sum is "
                "available."
            )
        symmetry_dataset = Symmetry(states.cell).dataset
        self._bz_grid = BZGrid(
            states.mesh, lattice=states.cell.cell, symmetry_dataset=symmetry_dataset
        )
        # The states carry where their k-points are but not how the mesh was
        # placed, so the shift is read off the k-points and the grid rebuilt
        # with it. A Gamma-centred mesh stops here.
        shift = get_grid_shift_from_kpoints(states.kpoints, self._bz_grid)
        if shift.any():
            self._bz_grid = BZGrid(
                states.mesh,
                lattice=states.cell.cell,
                symmetry_dataset=symmetry_dataset,
                is_shift=shift,
            )
        (
            self._ir_grid_points,
            self._ir_grid_weights,
            self._ir_grid_map,
        ) = get_ir_grid_points(self._bz_grid)
        self._id_map = get_ir_kpoint_map(states.kpoints, states.weights, self._bz_grid)
        self._eigenvalues = np.asarray(states.eigenvalues, dtype="double")
        self._degeneracy = resolve_spin_degeneracy(states)

    def dos_and_count(
        self,
        energies: Sequence[float] | NDArray[np.double],
        max_bytes: float = 2.0e8,
    ) -> tuple[NDArray[np.double], NDArray[np.double]]:
        """Return the density of states and the number of states at the energies.

        The density of states is in states/eV per cell, summed over the spin
        channels. The number of states counts the states below each energy,
        from minus infinity, integrated by the same tetrahedra. It is
        continuous in energy, so the chemical potential can be solved from it.

        The spin channels are summed here because the occupation depends only
        on the energy and the chemical potential. The electron count, the band
        energy and the entropy are then integrals of the summed density of
        states, and a spin-polarized calculation needs no other treatment.

        The energies are processed in blocks. The integration weights of a
        block form an array of shape (ir points, energies in the block, bands),
        one for the density of states and one for the number of states. On a
        dense mesh with a fine energy grid, the arrays for all energies at once
        do not fit in memory. The energies are independent of one another, so
        the blocks give the same result as a single pass.

        Parameters
        ----------
        energies : array_like
            Energies at which the density of states and the number of states
            are evaluated, in eV. shape=(energies,)
        max_bytes : float, optional
            Approximate upper limit of one integration-weight array of a block,
            in bytes. Default is 2e8. A larger value uses more memory and
            fewer blocks.

        Returns
        -------
        tuple of ndarray
            The density of states and the number of states, each
            shape=(energies,), dtype='double'

        """
        sampling_points = np.asarray(energies, dtype="double")
        # A band that stays outside the sampled energies has a zero integration
        # weight everywhere, so it is left out rather than integrated to zero.
        low = sampling_points.min()
        high = sampling_points.max()
        eigenvalues_all = self._eigenvalues
        reaches = np.logical_and(
            eigenvalues_all.max(axis=(0, 1)) >= low,
            eigenvalues_all.min(axis=(0, 1)) <= high,
        )
        n_ir = len(self._ir_grid_points)
        n_band = int(np.count_nonzero(reaches))
        # The bands left out are full or empty over the whole mesh, and a full
        # one holds exactly one state per spin channel.
        below = np.logical_and(~reaches, eigenvalues_all.max(axis=(0, 1)) < low)
        outside = float(np.count_nonzero(below)) * eigenvalues_all.shape[0]

        dos = np.zeros(len(sampling_points), dtype="double")
        count = np.full(len(sampling_points), outside, dtype="double")
        if n_band == 0:
            return dos, count * self._degeneracy

        affordable = max_bytes / (8.0 * n_ir * n_band)
        block = len(sampling_points)
        if affordable < block:
            block = max(1, int(affordable))
        for eigenvalues in eigenvalues_all[:, :, reaches]:
            mapped = np.ascontiguousarray(eigenvalues[self._id_map])
            for start in range(0, len(sampling_points), block):
                chunk = sampling_points[start : start + block]
                result = TetrahedronDOSAccumulator(
                    mapped,
                    self._bz_grid,
                    ir_grid_points=self._ir_grid_points,
                    ir_grid_weights=self._ir_grid_weights,
                    ir_grid_map=self._ir_grid_map,
                    sampling_points=chunk,
                    symmetrize_tetrahedra=self._symmetrize_tetrahedra,
                ).result
                dos[start : start + len(chunk)] += result.density[0, :, 0]
                count[start : start + len(chunk)] += result.cumulative[0, :, 0]
        return dos * self._degeneracy, count * self._degeneracy


def _solve_chemical_potential(
    tetrahedron_states: _TetrahedronElectronicStates,
    n_electrons: float,
    centre: float,
    window: float,
) -> float:
    """Return the energy at which the tetrahedron count reaches n_electrons.

    The count is continuous in energy and the tetrahedron evaluates it at any
    energy asked for, so this is a root and not a table lookup: it owes
    nothing to the grid the density of states is later sampled on.

    """
    from scipy.optimize import brentq

    def count(mu: float) -> float:
        return float(tetrahedron_states.dos_and_count(np.array([mu]))[1][0])

    low, high = centre - window, centre + window
    n_low, n_high = count(low), count(high)
    if not n_low <= n_electrons <= n_high:
        raise ValueError(
            f"{n_electrons} electrons are outside the {n_low} to {n_high} "
            f"states between {low} and {high} eV; widen the window."
        )
    return float(brentq(lambda mu: count(mu) - n_electrons, low, high, xtol=1e-10))


def resolve_energy_window(
    window: float | None, temperatures: Sequence[float] | NDArray[np.double]
) -> float:
    """Return the half-width of the energy window around the Fermi level in eV.

    None takes 16 k_B T of the highest temperature and at least 0.5 eV. Both
    numbers are empirical. The width is set by the heat capacity, whose
    integrand f (1 - f) (E - mu)^2 has the heaviest tails; the free energy
    and the entropy would do with less. The floor is what acts at low
    temperatures, where 16 k_B T is a few tens of meV.

    """
    if window is not None:
        return float(window)
    t_max = float(np.max(np.asarray(temperatures, dtype="double")))
    return max(0.5, 16.0 * get_physical_units().KB * t_max)


def compute_free_energy_by_tetrahedron(
    electronic_states: ElectronicStates,
    temperatures: Sequence[float] | NDArray[np.double],
    window: float | None = None,
    energy_spacing: float = 0.0005,
    symmetrize_tetrahedra: bool = False,  # CHANGE-AT-V5: default True
) -> tuple[NDArray[np.double], NDArray[np.double]]:
    """Return F(T) - F(0) and the entropy through the tetrahedron method.

    .. deprecated::
        Use compute_thermal_properties_by_tetrahedron, which takes the same
        parameters and returns ElectronicThermalProperties.

    Returns
    -------
    tuple of ndarray
        (F(T) - F(0) in eV, S(T) in eV/K), each of shape
        (len(temperatures),).

    """
    # REMOVE-AT-V5
    warnings.warn(
        "compute_free_energy_by_tetrahedron() is deprecated. Use "
        "compute_thermal_properties_by_tetrahedron(), whose free_energy and "
        "entropy fields hold the same values.",
        DeprecationWarning,
        stacklevel=2,
    )
    properties = compute_thermal_properties_by_tetrahedron(
        electronic_states,
        temperatures,
        window=window,
        energy_spacing=energy_spacing,
        symmetrize_tetrahedra=symmetrize_tetrahedra,
    )
    return properties.free_energy, properties.entropy


def compute_thermal_properties_by_tetrahedron(
    electronic_states: ElectronicStates,
    temperatures: Sequence[float] | NDArray[np.double],
    window: float | None = None,
    energy_spacing: float = 0.0005,
    symmetrize_tetrahedra: bool = False,  # CHANGE-AT-V5: default True
) -> ElectronicThermalProperties:
    """Return the electronic thermal properties by the tetrahedron method.

    The counterpart of compute_thermal_properties_by_kpoint_sum, which sums
    Fermi-Dirac occupations over irreducible k-points. Which one runs is the
    caller's choice rather than an inference from the data: this one needs
    kpoints, mesh and cell on the states and raises without them.

    Parameters
    ----------
    electronic_states : ElectronicStates
        States carrying kpoints, mesh and cell. mu_0 is searched for within
        the window around fermi_energy, or around the energy counted from the
        eigenvalues when fermi_energy is None. The energy grid is then placed
        around mu_0.
    temperatures : array_like
        Temperatures in K. shape=(temperatures,)
    window : float, optional
        Half-width of the energy window around the Fermi level in eV. None,
        the default, takes 16 k_B T of the highest temperature and at least
        0.5 eV; see resolve_energy_window.
    energy_spacing : float, optional
        Spacing of the energy grid inside the window in eV. Default is
        0.0005. The entropy and the heat capacity need it no larger than
        k_B T of the lowest temperature above 0 K.
    symmetrize_tetrahedra : bool, optional
        Average the tetrahedron weights over the tetrahedra rotated by the
        point group, so that the sum over irreducible k-points equals the sum
        over all of them. Default is False.

    Returns
    -------
    ElectronicThermalProperties
        dos_at_fermi_level is set, evaluated at the chemical potential at
        0 K.

    """
    fermi = electronic_states.fermi_energy
    if fermi is None:
        fermi = _fermi_level_by_counting(electronic_states)
    window = resolve_energy_window(window, prepend_zero_kelvin(temperatures)[0])
    tetrahedron_states = _TetrahedronElectronicStates(
        electronic_states, symmetrize_tetrahedra=symmetrize_tetrahedra
    )
    mu_0 = _solve_chemical_potential(
        tetrahedron_states, electronic_states.n_electrons, fermi, window
    )
    # mu_0 is at the midpoint of two adjacent points of a uniform energy grid,
    # with n = round(window / energy_spacing) grid points on each side.
    n = int(round(window / energy_spacing))
    offsets = np.arange(-n, n, dtype="double") + 0.5
    energies = mu_0 + energy_spacing * offsets
    dos, _ = tetrahedron_states.dos_and_count(energies)
    properties = thermal_properties_from_dos(
        energies,
        dos,
        electronic_states.n_electrons,
        temperatures,
        mu_0,
        mu_0=mu_0,
    )
    dos_at_mu_0, _ = tetrahedron_states.dos_and_count(np.array([mu_0]))
    return dataclasses.replace(properties, dos_at_fermi_level=float(dos_at_mu_0[0]))


def free_energy_from_dos(
    energies: NDArray[np.double],
    dos: NDArray[np.double],
    n_electrons: float,
    temperatures: Sequence[float] | NDArray[np.double],
    fermi_energy: float,
    window: float | None = None,
    mu_0: float | None = None,
) -> tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]]:
    """Return F(T) - F(0), the entropy and mu(T) from a density of states.

    .. deprecated::
        Use thermal_properties_from_dos, which takes the same parameters and
        returns ElectronicThermalProperties. Unlike it, this function needs
        the first temperature to be 0 K.

    Returns
    -------
    tuple of ndarray
        (F(T) - F(0) in eV, S(T) in eV/K, mu(T) in eV), each of shape
        (len(temperatures),).

    """
    # REMOVE-AT-V5
    warnings.warn(
        "free_energy_from_dos() is deprecated. Use thermal_properties_from_dos(), "
        "whose free_energy, entropy and chemical_potential fields hold the same "
        "values.",
        DeprecationWarning,
        stacklevel=2,
    )
    temps = np.asarray(temperatures, dtype="double")
    if len(temps) == 0 or temps[0] != 0.0:
        given = temps[0] if len(temps) else "an empty list"
        raise ValueError(
            "The first temperature has to be 0 K, since the free energies are "
            f"reported against it, but {given} was given."
        )
    properties = thermal_properties_from_dos(
        energies,
        dos,
        n_electrons,
        temps,
        fermi_energy,
        window=window,
        mu_0=mu_0,
    )
    return (
        properties.free_energy,
        properties.entropy,
        properties.chemical_potential,
    )


def thermal_properties_from_dos(
    energies: NDArray[np.double],
    dos: NDArray[np.double],
    n_electrons: float,
    temperatures: Sequence[float] | NDArray[np.double],
    fermi_energy: float,
    window: float | None = None,
    mu_0: float | None = None,
) -> ElectronicThermalProperties:
    """Return the electronic thermal properties from a density of states.

        N(mu, T) = n_below + int_window g(E) f(E) dE = n_electrons
        E(T)     = int_window g(E) E f(E) dE
        T S(T)   = -k T int_window g(E) [f ln f + (1-f) ln(1-f)] dE
        F(T)     = E(T) - T S(T)
        C_V(T)   = [A_2 - A_1^2 / A_0] / (k T^2),
        A_n      = int_window g(E) f (1-f) (E - mu)^n dE

    The A_1^2 / A_0 term of C_V is the change of mu with T; see
    heat_capacity_from_moments.

    **Every integral is restricted to a window around the Fermi level, and
    that is a matter of correctness rather than speed.** Taking the difference
    of two whole band sums would lose the free energy in their roundoff.
    Outside the window nothing depends on temperature: states below are
    occupied to better than 1e-17 at 40 k_B T and contribute a constant that
    cancels in F(T) - F(0), states above are empty.

    **The states below the window are never integrated.** The count below it
    is defined by anchoring to mu_0, the chemical potential at T = 0,

        n_below := n_electrons - int_window g(E) theta(mu_0 - E) dE

    so that every remaining integral runs over a smooth stretch of the density
    of states. The trapezoid counts that step up to the midpoint of the grid
    interval holding mu_0, so the T -> 0 limit of mu is that midpoint. It is
    mu_0 itself only when mu_0 lies midway between two adjacent energies, as
    compute_thermal_properties_by_tetrahedron arranges. Anchoring to the
    Fermi level the calculation reports is not enough on its own; see mu_0
    below.

    Parameters
    ----------
    energies : ndarray
        Energies the density of states is sampled at, in eV.
    dos : ndarray
        Density of states in states/eV per cell.
    n_electrons : float
        Number of electrons in the cell.
    temperatures : array_like
        Temperatures in K. shape=(temperatures,) 0 K is computed whether
        given or not, since it is the reference the free energies are
        reported against and the one temperature at which mu is mu_0 rather
        than solved for.
    fermi_energy : float
        Fermi energy in eV, used as the anchor described above.
    window : float, optional
        Half-width of the window around the Fermi level in eV. None, the
        default, takes every energy given, which is what a caller that built
        the grid inside its own window wants. A number narrows that grid
        further.
    mu_0 : float, optional
        Chemical potential at T = 0 in eV. Defaults to the Fermi energy,
        which the calculation reports from its own integration scheme and
        which therefore need not reproduce n_electrons on this density of
        states. Solving for it here instead would mean solving a step
        function on this grid, which quantizes mu(0) to the spacing and moves
        F(T) - F(0) by of order a ueV; the caller is expected to have it from
        the tetrahedron count, which is continuous in energy.

    """
    from scipy.optimize import brentq

    kb = get_physical_units().KB
    temps, start = prepend_zero_kelvin(temperatures)
    if window is None:
        e_win = np.asarray(energies, dtype="double")
        g_win = np.asarray(dos, dtype="double")
    else:
        inside = (energies >= fermi_energy - window) & (
            energies <= fermi_energy + window
        )
        if not inside.any():
            raise ValueError(
                f"The window {fermi_energy - window} to {fermi_energy + window} eV "
                "contains no density-of-states samples."
            )
        e_win = energies[inside]
        g_win = dos[inside]
    low, high = float(e_win.min()), float(e_win.max())
    if mu_0 is None:
        mu_0 = fermi_energy
    # The count below the window is anchored with the occupation of the
    # temperature loop's own T = 0, so that the reference and the finite
    # temperatures use the same trapezoid.
    kt_zero = kb * _ZERO_TEMPERATURE
    n_below = n_electrons - float(
        np.trapezoid(g_win * fermi_dirac_occupation(e_win, mu_0, kt_zero), e_win)
    )

    def excess_electrons(mu: float, kt: float) -> float:
        """Return the electron count at (mu, kt) less the target count."""
        counted = n_below + float(
            np.trapezoid(g_win * fermi_dirac_occupation(e_win, mu, kt), e_win)
        )
        return counted - n_electrons

    free_energies = np.zeros(len(temps), dtype="double")
    entropies = np.zeros(len(temps), dtype="double")
    heat_capacities = np.zeros(len(temps), dtype="double")
    mus = np.zeros(len(temps), dtype="double")
    for i, temperature in enumerate(temps):
        kt = max(kb * float(temperature), kt_zero)
        if temperature == 0.0:
            mu = mu_0
        else:
            mu = brentq(excess_electrons, low, high, args=(kt,), xtol=1e-12)
        occupation = fermi_dirac_occupation(e_win, mu, kt)
        band_energy = float(np.trapezoid(g_win * e_win * occupation, e_win))
        if temperature == 0.0:
            # Exactly zero by the third law. The step at mu_0 leaves one
            # half-occupied sample when mu_0 falls on the grid, and its
            # -k [f ln f + (1-f) ln(1-f)] would otherwise survive.
            entropies[i] = 0.0
        else:
            entropies[i] = -kb * float(
                np.trapezoid(g_win * entropy_terms(occupation), e_win)
            )
            spread = g_win * occupation * (1.0 - occupation)
            a0, a1, a2 = (
                float(np.trapezoid(spread * (e_win - mu) ** n, e_win)) for n in range(3)
            )
            heat_capacities[i] = heat_capacity_from_moments(
                a0, a1, a2, float(temperature)
            )
        free_energies[i] = band_energy - float(temperature) * entropies[i]
        mus[i] = mu

    return ElectronicThermalProperties(
        temperatures=temps[start:],
        free_energy=(free_energies - free_energies[0])[start:],
        entropy=entropies[start:],
        heat_capacity=heat_capacities[start:],
        chemical_potential=mus[start:],
    )


def _fermi_level_by_counting(electronic_states: ElectronicStates) -> float:
    """Return the energy the electrons fill up to, counted over the k points.

    A stand-in for a Fermi energy the calculation did not report. It only has
    to place the energy window, which is a fraction of an eV wide, and the
    chemical potential the window is then used to solve for is what the free
    energy is built on.

    """
    states = electronic_states
    eigenvalues = np.asarray(states.eigenvalues, dtype="double")
    weights = np.asarray(states.weights, dtype="double")
    weights = weights / weights.sum()
    per_state = np.tile(
        np.repeat(weights, eigenvalues.shape[2]), eigenvalues.shape[0]
    ) * resolve_spin_degeneracy(states)
    flat = np.concatenate([spin.ravel() for spin in eigenvalues])
    order = np.argsort(flat)
    filled = int(np.searchsorted(np.cumsum(per_state[order]), states.n_electrons))
    return float(flat[order][min(filled, len(flat) - 1)])
