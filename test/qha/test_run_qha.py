# SPDX-License-Identifier: BSD-3-Clause
"""Tests for run_qha in phonopy.qha.qha."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
from numpy.typing import NDArray
from qha_utils import (
    MESH,
    TEMPERATURES,
    internal_energies,
    scaled_phonopy,
    thermal_properties,
)

from phonopy import Phonopy, PhonopyQHA, run_qha  # REMOVE-AT-V6
from phonopy.electron.kpoint_sum import compute_thermal_properties_by_kpoint_sum
from phonopy.electron.states import ElectronicStates
from phonopy.physical_units import (
    get_calculator_physical_units,
    get_physical_units,
)
from phonopy.qha.calc import compute_entropy_heat_capacity_from_free_energies
from phonopy.qha.lattice import LatticeParametersFit
from phonopy.qha.qha import QHAResult
from phonopy.qha.thermal import compute_electronic_thermal_properties_from_states
from phonopy.structure.atoms import PhonopyAtoms


def _electronic_structures(volumes: NDArray[np.double]) -> list[ElectronicStates]:
    """Return synthetic metallic states with volume-dependent bandwidth."""
    rng = np.random.default_rng(12345)
    base = np.sort(rng.uniform(-5.0, 15.0, size=(1, 24, 40)), axis=2)
    states = []
    for v in volumes:
        scale = (v / volumes.mean()) ** (-2.0 / 3.0)  # free-electron-like
        states.append(
            ElectronicStates(
                eigenvalues=base * scale,
                weights=np.ones(24),
                n_electrons=8.0,
                volume=v,
            )
        )
    return states


@pytest.mark.parametrize("pressure", [None, 5.0])
def test_run_qha_matches_phonopy_qha(
    nacl_qha_phonopys: list[Phonopy], pressure: float | None
) -> None:
    """All quantities agree with the legacy PhonopyQHA on identical inputs."""
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    el_energies = internal_energies(volumes)

    result = run_qha(
        nacl_qha_phonopys,
        TEMPERATURES,
        internal_energies=el_energies,
        mesh=MESH,
        pressure=pressure,
    )

    fe_phonon, entropy, cv = thermal_properties(nacl_qha_phonopys)
    ref = PhonopyQHA(
        volumes=volumes,
        electronic_energies=el_energies,
        eos="vinet",
        temperatures=TEMPERATURES,
        free_energy=fe_phonon,
        cv=cv,
        entropy=entropy,
        pressure=pressure,
    )

    np.testing.assert_allclose(
        result.equilibrium_volumes, ref.volume_temperature, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.gibbs_free_energies, ref.gibbs_temperature, rtol=0, atol=1e-12
    )
    # QHAResult is in eV, angstrom and K; PhonopyQHA reports J/K/mol and
    # GPa, so the reference is brought into the new unit system here.
    ev_to_jmol = get_physical_units().EvTokJmol * 1000.0
    to_gpa = get_physical_units().EVAngstromToGPa
    np.testing.assert_allclose(
        result.entropies,
        ref.entropy_temperature / ev_to_jmol,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.enthalpies, ref.enthalpy_temperature, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.bulk_moduli,
        ref.bulk_modulus_temperature / to_gpa,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.thermal_expansion, ref.thermal_expansion, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.gruneisen_parameters, ref.gruneisen_temperature, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.helmholtz_volume, ref.helmholtz_volume, rtol=0, atol=1e-12
    )
    assert result.heat_capacity_P is not None
    np.testing.assert_allclose(
        result.heat_capacity_P.heat_capacities,
        np.array(ref.heat_capacity_P_polyfit) / ev_to_jmol,
        rtol=0,
        atol=1e-12,
    )


def test_lattice_data(
    qha_result_nacl: QHAResult, nacl_qha_phonopys: list[Phonopy]
) -> None:
    """Lattice output is consistent with a direct LatticeParametersFit."""
    result = qha_result_nacl
    assert result.lattice is not None

    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    lattice_lengths = np.array(
        [np.linalg.norm(ph.unitcell.cell, axis=1) for ph in nacl_qha_phonopys]
    )
    fit = LatticeParametersFit(volumes, lattice_lengths)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = fit.evaluate(result.equilibrium_volumes)

    np.testing.assert_allclose(
        result.lattice.lattice_parameters, expected, rtol=0, atol=1e-12
    )
    # Exact volume consistency: k * a * b * c == V_0(T)
    np.testing.assert_allclose(
        fit.primitive_volume_abc_ratio * result.lattice.lattice_parameters.prod(axis=1),
        result.equilibrium_volumes,
        rtol=1e-13,
    )


def test_axial_expansion_invariant(qha_result_nacl: QHAResult) -> None:
    """alpha_a + alpha_b + alpha_c matches the volumetric beta."""
    result = qha_result_nacl
    assert result.lattice is not None

    alpha_sum = result.lattice.axial_thermal_expansions.sum(axis=1)
    np.testing.assert_allclose(alpha_sum[0], 0.0, atol=1e-30)
    # The identity is exact in the continuum; central differences of a and
    # of V commute only to O(dT^2), so allow for that discretization error.
    np.testing.assert_allclose(alpha_sum[1:], result.thermal_expansion[1:], rtol=1e-2)


def test_monoclinic_disables_lattice(ph_nacl: Phonopy) -> None:
    """Triclinic and monoclinic crystals skip the lattice fit with a warning.

    A constant shear keeps the cell angles (and hence k) constant over the
    volume series, so only the symmetry-based gate can catch this case.

    """
    phonopys = []
    for s in np.linspace(0.98, 1.04, 5):
        ph_new = scaled_phonopy(ph_nacl, np.array([s, s, s]))
        cell = ph_new.unitcell
        lattice = cell.cell.copy()
        lattice[2] += 0.05 * lattice[0]  # constant shear -> monoclinic
        sheared_cell = PhonopyAtoms(
            symbols=cell.symbols,
            cell=lattice,
            scaled_positions=cell.scaled_positions,
            masses=cell.masses,
        )
        ph_sheared = Phonopy(
            sheared_cell,
            supercell_matrix=ph_new.supercell_matrix,
            primitive_matrix=ph_new.primitive_matrix,
            log_level=0,
        )
        ph_sheared.force_constants = ph_new.force_constants
        phonopys.append(ph_sheared)

    assert all(ph.symmetry.dataset.number <= 15 for ph in phonopys)

    volumes = np.array([ph.primitive.volume for ph in phonopys])
    with pytest.warns(UserWarning, match="Lattice parameter fitting was skipped"):
        result = run_qha(
            phonopys,
            TEMPERATURES,
            internal_energies=internal_energies(volumes),
            mesh=MESH,
        )

    assert result.lattice is None
    assert result.equilibrium_volumes.shape == (len(TEMPERATURES) - 1,)


def test_validation_errors(nacl_qha_phonopys: list[Phonopy], ph_nacl: Phonopy) -> None:
    """Malformed inputs raise before any phonon calculation."""
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    el_energies = internal_energies(volumes)

    with pytest.raises(ValueError):
        run_qha(nacl_qha_phonopys[:4], TEMPERATURES, internal_energies=el_energies[:4])
    with pytest.raises(ValueError):
        run_qha(nacl_qha_phonopys, TEMPERATURES[::-1], internal_energies=el_energies)
    with pytest.raises(ValueError):
        run_qha(nacl_qha_phonopys, TEMPERATURES, internal_energies=el_energies[:-1])
    with pytest.raises(ValueError):
        run_qha(
            nacl_qha_phonopys,
            TEMPERATURES,
            internal_energies=el_energies,
            lattice_fit_degree=10,
        )
    with pytest.raises(ValueError):
        run_qha(
            nacl_qha_phonopys, TEMPERATURES, internal_energies=el_energies, eos="bogus"
        )

    ph_bare = Phonopy(
        ph_nacl.unitcell,
        supercell_matrix=ph_nacl.supercell_matrix,
        primitive_matrix=ph_nacl.primitive_matrix,
        log_level=0,
    )
    with pytest.raises(RuntimeError):
        run_qha([ph_bare] * 5, TEMPERATURES, internal_energies=el_energies[:5])


def test_run_qha_electronic_structures(nacl_qha_phonopys: list[Phonopy]) -> None:
    """electronic_structures input matches the legacy PhonopyQHA reference.

    The legacy PhonopyQHA is fed with F_el(T, V) built manually from the
    same electronic states, so the EOS fitting inputs are identical and
    the fitted quantities agree bitwise. C_P is checked against the
    legacy numerical -T d2G/dT2, which contains all contributions by
    construction; the two methods differ where C_V changes steeply
    (low T) and must agree tightly at high T.

    """
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    el_static = internal_energies(volumes)
    states = _electronic_structures(volumes)

    result = run_qha(
        nacl_qha_phonopys,
        TEMPERATURES,
        internal_energies=el_static,
        electronic_structures=states,
        mesh=MESH,
    )

    el2d = np.zeros((len(TEMPERATURES), len(volumes)))
    for i, electronic_states in enumerate(states):
        fe = compute_thermal_properties_by_kpoint_sum(
            electronic_states, TEMPERATURES
        ).free_energy
        el2d[:, i] = el_static[i] + fe

    fe_phonon, entropy, cv = thermal_properties(nacl_qha_phonopys)
    ref = PhonopyQHA(
        volumes=volumes,
        electronic_energies=el2d,
        eos="vinet",
        temperatures=TEMPERATURES,
        free_energy=fe_phonon,
        cv=cv,
        entropy=entropy,
    )

    np.testing.assert_allclose(
        result.equilibrium_volumes, ref.volume_temperature, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.thermal_expansion, ref.thermal_expansion, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        result.gibbs_free_energies, ref.gibbs_temperature, rtol=0, atol=1e-12
    )
    # Legacy PhonopyQHA does not store S_el, so S and H from V-combinations
    # are refused there. run_qha already added S_el to the entropy grid.
    with pytest.raises(RuntimeError, match="temperature dependent"):
        _ = ref.entropy_temperature
    # S is in eV/K alongside G in eV, so H = G + TS needs no conversion.
    np.testing.assert_allclose(
        result.enthalpies,
        result.gibbs_free_energies + result.temperatures * result.entropies,
        rtol=0,
        atol=1e-12,
    )

    # The tolerances below are in J/K/mol, so C_P is converted to compare.
    ev_to_jmol = get_physical_units().EvTokJmol * 1000.0
    cp_new = result.heat_capacity_P.heat_capacities * ev_to_jmol
    cp_ref = np.array(ref.heat_capacity_P_numerical)
    np.testing.assert_allclose(cp_new[2:], cp_ref[2:], atol=1.5)
    np.testing.assert_allclose(cp_new[6:], cp_ref[6:], atol=0.3)


def test_run_qha_passes_the_tetrahedron_parameters(
    nacl_qha_phonopys: list[Phonopy], monkeypatch: pytest.MonkeyPatch
) -> None:
    """electronic_window, electronic_spacing and symmetrize_tetrahedra arrive."""
    import phonopy.qha.qha as qha_module

    seen = []
    original = qha_module.compute_electronic_thermal_properties_from_states

    def spy(*args, **kwargs):
        seen.append(
            (
                kwargs["window"],
                kwargs["energy_spacing"],
                kwargs["symmetrize_tetrahedra"],
            )
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(
        qha_module, "compute_electronic_thermal_properties_from_states", spy
    )
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    run_qha(
        nacl_qha_phonopys,
        TEMPERATURES,
        internal_energies=internal_energies(volumes),
        electronic_structures=_electronic_structures(volumes),
        mesh=MESH,
        electronic_window=0.6,
        electronic_spacing=0.001,
        symmetrize_tetrahedra=True,
    )
    assert seen == [(0.6, 0.001, True)]


def test_run_qha_adds_the_electronic_heat_capacity(
    nacl_qha_phonopys: list[Phonopy], qha_result_nacl: QHAResult
) -> None:
    """The C_V that run_qha fits is the phonon one plus the analytic C_el."""
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    states = _electronic_structures(volumes)
    result = run_qha(
        nacl_qha_phonopys,
        TEMPERATURES,
        internal_energies=internal_energies(volumes),
        electronic_structures=states,
        mesh=MESH,
    )
    electronic = compute_electronic_thermal_properties_from_states(
        states, TEMPERATURES, primitive_volumes=None
    )
    c_el = np.column_stack([p.heat_capacity for p in electronic])

    # volume_cv holds C_V at temperatures[1:-1], one (V, C_V) row per volume.
    cv_with = result.heat_capacity_P.volume_cv[:, :, 1]
    cv_without = qha_result_nacl.heat_capacity_P.volume_cv[:, :, 1]
    assert np.all(c_el[1:-1] > 0)
    np.testing.assert_allclose(cv_with - cv_without, c_el[1:-1], rtol=1e-10)


def test_run_qha_converts_the_length_unit(ph_nacl: Phonopy) -> None:
    """Cells in bohr give the same result as the same cells in angstrom."""
    vasp = get_calculator_physical_units("vasp")
    qe = get_calculator_physical_units("qe")
    phonopys = [
        scaled_phonopy(ph_nacl, np.array([s, s, s])) for s in np.linspace(0.98, 1.03, 6)
    ]
    phonopys_qe = []
    for ph in phonopys:
        ph_qe = Phonopy(
            PhonopyAtoms(
                symbols=ph.unitcell.symbols,
                cell=ph.unitcell.cell / qe.distance_to_A,
                scaled_positions=ph.unitcell.scaled_positions,
            ),
            supercell_matrix=ph.supercell_matrix,
            primitive_matrix=ph.primitive_matrix,
            calculator="qe",
        )
        assert ph.force_constants is not None
        ph_qe.force_constants = ph.force_constants * (vasp.factor / qe.factor) ** 2
        phonopys_qe.append(ph_qe)
    energies = internal_energies(np.array([ph.primitive.volume for ph in phonopys]))

    ref = run_qha(phonopys, TEMPERATURES, energies, mesh=MESH, pressure=5)
    result = run_qha(phonopys_qe, TEMPERATURES, energies, mesh=MESH, pressure=5)

    for name in ("equilibrium_volumes", "bulk_moduli", "gibbs_free_energies"):
        np.testing.assert_allclose(getattr(result, name), getattr(ref, name), rtol=1e-5)
    assert result.lattice is not None and ref.lattice is not None
    np.testing.assert_allclose(
        result.lattice.lattice_parameters, ref.lattice.lattice_parameters, rtol=1e-5
    )


def test_run_qha_electronic_free_energies(nacl_qha_phonopys: list[Phonopy]) -> None:
    """Free energies from the states give the same result as the states.

    The entropies and the heat capacities are numerical derivatives here and
    analytic with the states, so what depends on them agrees less closely.
    Those quantities are compared from 100 K. Below it C_V, by which the
    Gruneisen parameters are divided, is close to zero.

    """
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    states = _electronic_structures(volumes)
    temperatures = np.arange(0, 1001, 20.0)
    electronic = compute_electronic_thermal_properties_from_states(
        states, temperatures, primitive_volumes=None
    )
    fe_el = np.column_stack([p.free_energy for p in electronic])
    kwargs = {"internal_energies": internal_energies(volumes), "mesh": MESH}
    ref = run_qha(
        nacl_qha_phonopys, temperatures, electronic_structures=states, **kwargs
    )
    result = run_qha(
        nacl_qha_phonopys, temperatures, electronic_free_energies=fe_el, **kwargs
    )
    phonon_only = run_qha(nacl_qha_phonopys, temperatures, **kwargs)

    np.testing.assert_allclose(
        result.equilibrium_volumes, ref.equilibrium_volumes, rtol=0, atol=1e-10
    )
    warm = ref.temperatures >= 100
    for values, ref_values, phonon_values in (
        (result.entropies, ref.entropies, phonon_only.entropies),
        (
            result.gruneisen_parameters,
            ref.gruneisen_parameters,
            phonon_only.gruneisen_parameters,
        ),
        (
            result.heat_capacity_P.heat_capacities,
            ref.heat_capacity_P.heat_capacities,
            phonon_only.heat_capacity_P.heat_capacities,
        ),
    ):
        electronic_part = np.abs(ref_values - phonon_values)[warm].max()
        error = np.abs(values - ref_values)[warm].max()
        assert error < 0.01 * electronic_part


def test_run_qha_electronic_free_energies_validation(
    nacl_qha_phonopys: list[Phonopy],
) -> None:
    """Wrong shapes, static energies in the table and two inputs are refused."""
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    el_static = internal_energies(volumes)
    fe_el = np.zeros((len(TEMPERATURES), len(volumes)))

    def run(electronic_free_energies, **kwargs):
        run_qha(
            nacl_qha_phonopys,
            TEMPERATURES,
            internal_energies=el_static,
            electronic_free_energies=electronic_free_energies,
            mesh=MESH,
            **kwargs,
        )

    with pytest.raises(ValueError, match="must have shape"):
        run(fe_el.T)
    with pytest.raises(ValueError, match="must be zero at 0 K"):
        run(fe_el + el_static)
    with pytest.raises(ValueError, match="one or the other"):
        run(fe_el, electronic_structures=_electronic_structures(volumes))


def test_entropy_heat_capacity_from_free_energies() -> None:
    """F = -g T^2 / 2 gives S = C_V = g T at every point of an uneven grid."""
    temperatures = np.array([0.0, 5.0, 20.0, 30.0, 70.0])
    coefficients = np.array([1e-6, 3e-6])
    expected = temperatures[:, None] * coefficients
    entropy, heat_capacity = compute_entropy_heat_capacity_from_free_energies(
        temperatures, -(temperatures[:, None] ** 2) * coefficients / 2
    )
    np.testing.assert_allclose(entropy, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(heat_capacity, expected, rtol=0, atol=1e-15)


def test_run_qha_electronic_structures_validation(
    nacl_qha_phonopys: list[Phonopy],
) -> None:
    """Inconsistent electronic inputs raise ValueError."""
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    el_static = internal_energies(volumes)
    states = _electronic_structures(volumes)
    el2d = np.zeros((len(TEMPERATURES), len(volumes)))

    with pytest.raises(ValueError):
        run_qha(nacl_qha_phonopys, TEMPERATURES, internal_energies=el2d)
    with pytest.raises(ValueError):
        run_qha(
            nacl_qha_phonopys,
            TEMPERATURES,
            internal_energies=el2d,
            electronic_structures=states,
        )
    with pytest.raises(ValueError):
        run_qha(
            nacl_qha_phonopys,
            TEMPERATURES,
            internal_energies=el_static,
            electronic_structures=states[:-1],
        )
    # Volumes carried by ElectronicStates must match the unit cells.
    with pytest.raises(ValueError):
        run_qha(
            nacl_qha_phonopys,
            TEMPERATURES,
            internal_energies=el_static,
            electronic_structures=states[::-1],
        )
    # internal_energies=None requires electronic_structures with energies.
    with pytest.raises(ValueError):
        run_qha(nacl_qha_phonopys, TEMPERATURES)
    with pytest.raises(ValueError):
        run_qha(nacl_qha_phonopys, TEMPERATURES, electronic_structures=states)


def test_run_qha_internal_energies_from_states(
    nacl_qha_phonopys: list[Phonopy],
) -> None:
    """internal_energies=None takes the energies from electronic_structures."""
    volumes = np.array([ph.primitive.volume for ph in nacl_qha_phonopys])
    el_static = internal_energies(volumes)
    states = [
        dataclasses.replace(electronic_states, internal_energy=energy)
        for electronic_states, energy in zip(
            _electronic_structures(volumes), el_static, strict=True
        )
    ]

    result = run_qha(
        nacl_qha_phonopys, TEMPERATURES, electronic_structures=states, mesh=MESH
    )
    ref = run_qha(
        nacl_qha_phonopys,
        TEMPERATURES,
        internal_energies=el_static,
        electronic_structures=states,
        mesh=MESH,
    )

    np.testing.assert_allclose(
        result.equilibrium_volumes, ref.equilibrium_volumes, rtol=0, atol=0
    )
    np.testing.assert_allclose(
        result.gibbs_free_energies, ref.gibbs_free_energies, rtol=0, atol=0
    )


def test_result_immutability(qha_result_nacl: QHAResult) -> None:
    """QHAResult and its arrays are read-only."""
    result = qha_result_nacl

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.eos_name = "murnaghan"  # type: ignore[misc]
    assert not result.equilibrium_volumes.flags.writeable
    with pytest.raises(ValueError):
        result.equilibrium_volumes[0] = 0.0
    assert result.lattice is not None
    assert not result.lattice.lattice_parameters.flags.writeable
