# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the anisotropic QHA free-energy surface fit."""

from __future__ import annotations

import dataclasses
import pathlib
from math import comb

import numpy as np
import pytest
from numpy.typing import NDArray
from qha_utils import MESH, in_bohr, internal_energies, scaled_phonopy

from phonopy import Phonopy, run_qha
from phonopy.qha.anisotropic import FreeEnergySurfaceFit, run_anisotropic_qha
from phonopy.qha.calc import (
    generate_total_degree_exponents,
    polynomial_design_matrix,
)
from phonopy.qha.lattice import LatticeGrid

TEMPERATURES = np.arange(0.0, 1001.0, 200.0)


def _grid(centers: list[float], half_widths: list[float], n: int) -> NDArray[np.double]:
    """Build a regular tensor-product grid of points around centers."""
    axes = [
        np.linspace(c - h, c + h, n) for c, h in zip(centers, half_widths, strict=True)
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


@pytest.mark.parametrize(
    ("ndim", "degree"),
    [(1, 3), (2, 2), (2, 4), (3, 2), (3, 3)],
)
def test_exponent_count(ndim: int, degree: int) -> None:
    """The number of total-degree monomials is C(ndim + degree, degree)."""
    exponents = generate_total_degree_exponents(ndim, degree)
    assert exponents.shape == (comb(ndim + degree, degree), ndim)
    assert (exponents.sum(axis=1) <= degree).all()
    # First row is the constant term.
    np.testing.assert_array_equal(exponents[0], np.zeros(ndim, dtype="int64"))


def test_design_matrix_values() -> None:
    """Design matrix columns reproduce the intended monomials."""
    exponents = generate_total_degree_exponents(2, 2)  # 1, x, y, x^2, xy, y^2
    points = np.array([[2.0, 3.0], [1.0, 5.0]])
    design = polynomial_design_matrix(points, exponents)
    for row, (x, y) in zip(design, points, strict=True):
        expected = np.array([x**e0 * y**e1 for e0, e1 in exponents])
        np.testing.assert_allclose(row, expected)


def _quadratic_2d(points: NDArray[np.double]) -> NDArray[np.double]:
    """F(a, c) = 1 + 2 (a - 3)^2 + 3 (c - 5)^2 + 0.5 (a - 3)(c - 5)."""
    da = points[:, 0] - 3.0
    dc = points[:, 1] - 5.0
    return 1.0 + 2.0 * da**2 + 3.0 * dc**2 + 0.5 * da * dc


def test_fit_round_trip_2d() -> None:
    """A degree-2 fit reproduces an exact quadratic surface."""
    points = _grid([3.0, 5.0], [0.2, 0.3], 5)
    values = _quadratic_2d(points)
    fit = FreeEnergySurfaceFit(points, values, degree=2)

    probe = _grid([3.0, 5.0], [0.15, 0.15], 4)
    np.testing.assert_allclose(fit.evaluate(probe), _quadratic_2d(probe), atol=1e-10)


def test_minimum_2d() -> None:
    """The fitted minimum of the coupled quadratic is at (3, 5)."""
    points = _grid([3.0, 5.0], [0.2, 0.3], 5)
    values = _quadratic_2d(points)
    fit = FreeEnergySurfaceFit(points, values, degree=2)

    x_min = fit.minimize()
    np.testing.assert_allclose(x_min, [3.0, 5.0], atol=1e-6)


def test_gradient_matches_finite_difference() -> None:
    """Analytic gradient agrees with a central finite difference."""
    points = _grid([3.0, 5.0], [0.2, 0.3], 6)
    values = _quadratic_2d(points) + 0.1 * (points[:, 0] - 3.0) ** 3
    fit = FreeEnergySurfaceFit(points, values, degree=3)

    x = np.array([[3.05, 4.95]])
    analytic = fit.gradient(x)[0]
    eps = 1e-6
    numeric = np.empty(2)
    for j in range(2):
        step = np.zeros((1, 2))
        step[0, j] = eps
        numeric[j] = (fit.evaluate(x + step)[0] - fit.evaluate(x - step)[0]) / (2 * eps)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_minimum_1d_and_3d() -> None:
    """Minima are recovered for cubic (1D) and orthorhombic (3D) DOF."""
    pts_1d = np.linspace(3.8, 4.2, 7)[:, None]
    fit_1d = FreeEnergySurfaceFit(pts_1d, 5.0 * (pts_1d[:, 0] - 4.0) ** 2, degree=2)
    np.testing.assert_allclose(fit_1d.minimize(), [4.0], atol=1e-6)

    pts_3d = _grid([3.0, 4.0, 5.0], [0.2, 0.2, 0.2], 4)
    da = pts_3d[:, 0] - 3.0
    db = pts_3d[:, 1] - 4.0
    dc = pts_3d[:, 2] - 5.0
    values = 2.0 * da**2 + 3.0 * db**2 + 4.0 * dc**2 + 0.3 * da * db - 0.2 * db * dc
    fit_3d = FreeEnergySurfaceFit(pts_3d, values, degree=2)
    np.testing.assert_allclose(fit_3d.minimize(), [3.0, 4.0, 5.0], atol=1e-6)


def test_extrapolation_warning() -> None:
    """A minimum outside the sampled box warns."""
    # Minimum at a = 5 lies above the sampled range [3.8, 4.2].
    pts = np.linspace(3.8, 4.2, 7)[:, None]
    values = (pts[:, 0] - 5.0) ** 2
    fit = FreeEnergySurfaceFit(pts, values, degree=2)
    with pytest.warns(UserWarning):
        fit.minimize()
    assert fit.minimum_extrapolated is True


def test_fit_diagnostics() -> None:
    """The fit exposes RMS residual, rank, and minimize state."""
    points = _grid([3.0, 5.0], [0.2, 0.3], 5)
    values = _quadratic_2d(points)
    fit = FreeEnergySurfaceFit(points, values, degree=2)

    assert fit.n_terms == 6
    assert fit.rank == 6
    assert not fit.is_rank_deficient
    assert fit.rms_residual == pytest.approx(0.0, abs=1e-10)

    # Convergence flags are unset until minimize runs.
    assert fit.minimize_converged is None
    assert fit.minimum_extrapolated is None
    fit.minimize()
    assert fit.minimize_converged
    assert fit.minimum_extrapolated is False


def test_fit_rank_deficient() -> None:
    """Collinear sample points give a rank-deficient design matrix."""
    t = np.linspace(-1.0, 1.0, 8)
    points = np.stack([3.0 + 0.1 * t, 5.0 + 0.2 * t], axis=1)  # points on a line
    values = t**2
    fit = FreeEnergySurfaceFit(points, values, degree=2)
    assert fit.is_rank_deficient
    assert fit.rank < fit.n_terms


def test_too_few_points() -> None:
    """Fewer sample points than polynomial terms raise RuntimeError."""
    points = _grid([3.0, 5.0], [0.2, 0.3], 2)  # 4 points
    values = _quadratic_2d(points)
    with pytest.raises(RuntimeError):
        FreeEnergySurfaceFit(points, values, degree=3)  # needs 10 terms


def test_invalid_shapes() -> None:
    """Malformed inputs raise ValueError."""
    points = _grid([3.0, 5.0], [0.2, 0.3], 4)
    values = _quadratic_2d(points)
    with pytest.raises(ValueError):
        FreeEnergySurfaceFit(points, values[:-1])
    with pytest.raises(ValueError):
        FreeEnergySurfaceFit(points[:, 0], values)  # 1D points array


# --- End-to-end driver over Phonopy instances ------------------------------


def _tetragonal_phonopys(ph_nacl: Phonopy) -> list[Phonopy]:
    """Build a 3x3 (a, c) grid of tetragonal cells from cubic NaCl."""
    phonopys = []
    for sa in (0.98, 1.00, 1.02):
        for sc in (0.98, 1.00, 1.02):
            phonopys.append(scaled_phonopy(ph_nacl, np.array([sa, sa, sc])))
    return phonopys


def _tetragonal_internal_energies(phonopys: list[Phonopy]) -> NDArray[np.double]:
    """Return a stiff 2D parabola U(a, c) with its minimum inside the grid."""
    lengths = np.array([np.linalg.norm(ph.unitcell.cell, axis=1) for ph in phonopys])
    a = lengths[:, 0]
    c = lengths[:, 2]
    a0 = a.mean() * 0.998
    c0 = c.mean() * 1.004
    return 3.0 * (a - a0) ** 2 + 2.0 * (c - c0) ** 2 - 40.0


def test_run_anisotropic_tetragonal(ph_nacl: Phonopy) -> None:
    """End-to-end anisotropic QHA over a 2D (a, c) tetragonal grid."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)

    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        mesh=MESH,
        polynomial_degree=2,
    )

    n = len(TEMPERATURES) - 1
    assert result.temperatures.shape == (n,)
    assert result.equilibrium_lattice_parameters.shape == (n, 3)
    np.testing.assert_array_equal(result.lattice_grid.free_axis_indices, [0, 2])

    elp = result.equilibrium_lattice_parameters
    # b is tied to a for a tetragonal cell.
    np.testing.assert_allclose(elp[:, 0], elp[:, 1], rtol=1e-12)

    # The equilibrium stays inside the sampled grid (no extrapolation).
    low = result.lattice_grid.lattice_lengths.min(axis=0)
    high = result.lattice_grid.lattice_lengths.max(axis=0)
    assert (elp >= low - 1e-9).all() and (elp <= high + 1e-9).all()

    # Fit diagnostics: full rank, finite residuals, no extrapolation.
    assert result.surface_fit_rms.shape == (n,)
    assert (result.surface_fit_rms >= 0.0).all()
    assert result.minimum_extrapolated.shape == (n,)
    assert not result.minimum_extrapolated.any()
    assert result.polynomial_n_terms == 6  # C(2 + 2, 2)
    assert result.surface_fit_rank == result.polynomial_n_terms

    # Volume consistency: k * a * b * c == equilibrium volume.
    volumes = np.array([ph.primitive.volume for ph in phonopys])
    lengths = np.array([np.linalg.norm(ph.unitcell.cell, axis=1) for ph in phonopys])
    k = (volumes / lengths.prod(axis=1)).mean()
    np.testing.assert_allclose(
        k * elp.prod(axis=1), result.equilibrium_volumes, rtol=1e-12
    )

    # Axial expansions sum to the volumetric beta (exact in the continuum).
    alpha_sum = result.axial_thermal_expansions.sum(axis=1)
    np.testing.assert_allclose(alpha_sum[0], 0.0, atol=1e-30)
    np.testing.assert_allclose(alpha_sum[1:], result.thermal_expansion[1:], rtol=1e-2)


def test_run_anisotropic_cubic_one_dof(ph_nacl: Phonopy) -> None:
    """A cubic series collapses to one DOF with a = b = c at equilibrium."""
    phonopys = [
        scaled_phonopy(ph_nacl, np.array([s, s, s])) for s in np.linspace(0.98, 1.03, 6)
    ]
    volumes = np.array([ph.primitive.volume for ph in phonopys])

    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=internal_energies(volumes),
        mesh=MESH,
        polynomial_degree=2,
    )

    np.testing.assert_array_equal(result.lattice_grid.free_axis_indices, [0])
    elp = result.equilibrium_lattice_parameters
    np.testing.assert_allclose(elp[:, 0], elp[:, 1], rtol=1e-12)
    np.testing.assert_allclose(elp[:, 0], elp[:, 2], rtol=1e-12)

    alpha = result.axial_thermal_expansions
    np.testing.assert_allclose(
        3.0 * alpha[1:, 0], result.thermal_expansion[1:], rtol=1e-2
    )


def test_run_anisotropic_cubic_matches_run_qha(ph_nacl: Phonopy) -> None:
    """A cubic crystal has one shape, so both QHA methods give one result."""
    phonopys = [
        scaled_phonopy(ph_nacl, np.array([s, s, s])) for s in np.linspace(0.98, 1.03, 6)
    ]
    energies = internal_energies(np.array([ph.primitive.volume for ph in phonopys]))

    result = run_anisotropic_qha(
        phonopys, TEMPERATURES, energies, mesh=MESH, polynomial_degree=4
    )
    ref = run_qha(phonopys, TEMPERATURES, energies, mesh=MESH)

    np.testing.assert_allclose(
        result.equilibrium_volumes, ref.equilibrium_volumes, rtol=1e-4
    )
    np.testing.assert_allclose(
        result.thermal_expansion, ref.thermal_expansion, rtol=1e-2
    )


def test_run_anisotropic_converts_the_length_unit(ph_nacl: Phonopy) -> None:
    """Cells in bohr give the same result as the same cells in angstrom.

    The electronic states are on the unit cell in angstrom and carry the
    static energies, so their scaling to the primitive cell is covered too.

    """
    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    states = [
        dataclasses.replace(
            _dummy_states(ph.unitcell, scale=1.0 + 0.05 * i),
            internal_energy=energy * len(ph.unitcell) / len(ph.primitive),
        )
        for i, (ph, energy) in enumerate(zip(phonopys, energies, strict=True))
    ]

    ref, result = (
        run_anisotropic_qha(
            cells,
            TEMPERATURES,
            electronic_structures=states,
            mesh=MESH,
            pressure=2,
            polynomial_degree=2,
        )
        for cells in (phonopys, [in_bohr(ph) for ph in phonopys])
    )
    for name in (
        "equilibrium_lattice_parameters",
        "equilibrium_volumes",
        "gibbs_free_energies",
    ):
        np.testing.assert_allclose(getattr(result, name), getattr(ref, name), rtol=1e-5)


@pytest.mark.parametrize("options", [{}, {"symmetrize_tetrahedra": False}])
def test_run_anisotropic_passes_symmetrize_tetrahedra(
    ph_nacl: Phonopy, monkeypatch: pytest.MonkeyPatch, options: dict[str, bool]
) -> None:
    """symmetrize_tetrahedra arrives at the integration and is on by default."""
    import phonopy.qha.anisotropic as anisotropic_module

    seen = []
    original = anisotropic_module.compute_electronic_thermal_properties_from_states

    def spy(*args, **kwargs):
        seen.append(kwargs["symmetrize_tetrahedra"])
        return original(*args, **kwargs)

    monkeypatch.setattr(
        anisotropic_module, "compute_electronic_thermal_properties_from_states", spy
    )
    phonopys = _tetragonal_phonopys(ph_nacl)
    run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=_tetragonal_internal_energies(phonopys),
        electronic_structures=[_dummy_states(ph.unitcell) for ph in phonopys],
        mesh=MESH,
        polynomial_degree=2,
        **options,
    )
    assert seen == [options.get("symmetrize_tetrahedra", True)]


def test_run_anisotropic_requires_force_constants(ph_nacl: Phonopy) -> None:
    """A Phonopy without force constants raises RuntimeError."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    bare = Phonopy(
        phonopys[0].unitcell,
        supercell_matrix=phonopys[0].supercell_matrix,
        primitive_matrix=phonopys[0].primitive_matrix,
        log_level=0,
    )
    phonopys[0] = bare
    with pytest.raises(RuntimeError):
        run_anisotropic_qha(
            phonopys,
            TEMPERATURES,
            internal_energies=np.zeros(len(phonopys)),
            mesh=MESH,
            polynomial_degree=2,
        )


def test_run_anisotropic_precomputed_free_energies(ph_nacl: Phonopy) -> None:
    """Supplying the phonon free energies reproduces the mesh-sampled run.

    This is the entry point for temperature-dependent force constants (SSCHA,
    TDEP), where one force-constant set per grid point cannot represent the
    phonons. Feeding back exactly what the internal sampling would have
    produced must therefore change nothing.

    """
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.thermal import compute_thermal_properties

    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    reference = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        mesh=MESH,
        polynomial_degree=2,
    )

    # run_anisotropic_qha excludes the acoustic modes at Gamma by default.
    fe_phonon, _, _ = compute_thermal_properties(
        phonopys, TEMPERATURES, MESH, exclude_gamma_acoustic=True
    )
    fe_phonon_ev = fe_phonon / get_physical_units().EvTokJmol
    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        phonon_free_energies=fe_phonon_ev,
        polynomial_degree=2,
        # phonon_free_energies switches the smoothing on by default, and the
        # reference above is unsmoothed.
        lattice_smoothing="none",
    )

    for name in (
        "equilibrium_lattice_parameters",
        "equilibrium_volumes",
        "axial_thermal_expansions",
        "thermal_expansion",
        "helmholtz_lattice",
        "surface_fit_rms",
    ):
        np.testing.assert_allclose(
            getattr(result, name), getattr(reference, name), rtol=1e-12, atol=0.0
        )

    # The mesh is recorded only where it was sampled.
    assert reference.mesh == MESH
    assert result.mesh is None


def test_run_anisotropic_precomputed_needs_no_force_constants(
    ph_nacl: Phonopy,
) -> None:
    """Without mesh sampling the Phonopy instances only supply cells."""
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.thermal import compute_thermal_properties

    with_fc = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(with_fc)
    fe_phonon, _, _ = compute_thermal_properties(with_fc, TEMPERATURES, MESH)
    fe_phonon_ev = fe_phonon / get_physical_units().EvTokJmol

    bare = [
        Phonopy(
            ph.unitcell,
            supercell_matrix=ph.supercell_matrix,
            primitive_matrix=ph.primitive_matrix,
            log_level=0,
        )
        for ph in with_fc
    ]
    assert all(ph.force_constants is None for ph in bare)

    result = run_anisotropic_qha(
        bare,
        TEMPERATURES,
        internal_energies=energies,
        phonon_free_energies=fe_phonon_ev,
        polynomial_degree=2,
    )
    # phonon_free_energies switches the smoothing on, whose analytic slope
    # keeps every temperature.
    assert result.equilibrium_lattice_parameters.shape == (len(TEMPERATURES), 3)


def _electronic_free_energies(n_temperatures: int, n_points: int) -> NDArray[np.double]:
    """Return a smooth F_el(T) - F_el(0) per grid point, anchored at T = 0."""
    ramp = np.linspace(0.0, 1.0, n_temperatures)[:, None] ** 2
    per_point = np.linspace(1.0, 1.4, n_points)[None, :]
    return -0.01 * ramp * per_point


def test_run_anisotropic_electronic_free_energies(ph_nacl: Phonopy) -> None:
    """Test that a given F_el enters exactly as an additive free energy.

    The electronic term has no effect of its own beyond adding to F, so
    supplying it must equal folding it into the phonon free energies.

    """
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.thermal import compute_thermal_properties

    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    fe_el = _electronic_free_energies(len(TEMPERATURES), len(phonopys))

    fe_phonon, _, _ = compute_thermal_properties(phonopys, TEMPERATURES, MESH)
    fe_phonon_ev = fe_phonon / get_physical_units().EvTokJmol
    # Without lattice_smoothing="none" the Einstein fit would sit between the
    # two runs, and it turns their roundoff difference into a larger one.
    reference = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        phonon_free_energies=fe_phonon_ev + fe_el,
        polynomial_degree=2,
        lattice_smoothing="none",
    )
    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        electronic_free_energies=fe_el,
        phonon_free_energies=fe_phonon_ev,
        polynomial_degree=2,
        lattice_smoothing="none",
    )

    assert result.with_electronic
    assert not reference.with_electronic
    # The two differ only in the order the three terms are summed, so they
    # agree to roundoff rather than exactly.
    for name in (
        "equilibrium_lattice_parameters",
        "axial_thermal_expansions",
        "helmholtz_lattice",
    ):
        np.testing.assert_allclose(
            getattr(result, name), getattr(reference, name), rtol=1e-9, atol=1e-16
        )


def _dummy_states(cell, scale: float = 1.0):
    """Return synthetic electronic states recorded on the given cell.

    ``volume`` is what records the cell: ElectronicStates takes ``cell`` only
    together with kpoints and mesh, which these states do not have.

    """
    from phonopy.electron.states import ElectronicStates

    rng = np.random.default_rng(0)
    eigenvalues = np.sort(rng.normal(size=(1, 4, 6)), axis=-1)
    return ElectronicStates(
        eigenvalues=eigenvalues * scale,
        weights=np.ones(4),
        n_electrons=6.0,
        volume=cell.volume,
    )


def test_primitive_cell_fractions_of_a_centred_lattice(ph_nacl: Phonopy) -> None:
    """The fraction is read off the cell the states record, not assumed.

    NaCl is face-centred: 8 atoms in the unit cell, 2 in the primitive cell.
    States computed on the unit cell are scaled by 1/4; states computed on
    the primitive cell are already normalized and are left alone.

    """
    from phonopy.electron.states import ElectronicStates
    from phonopy.qha.thermal import primitive_cell_fractions

    phonopys = _tetragonal_phonopys(ph_nacl)
    volumes = [ph.primitive.volume for ph in phonopys]

    on_unitcell = [_dummy_states(ph.unitcell) for ph in phonopys]
    np.testing.assert_allclose(
        primitive_cell_fractions(on_unitcell, volumes), np.full(len(phonopys), 0.25)
    )

    on_primitive = [_dummy_states(ph.primitive) for ph in phonopys]
    np.testing.assert_allclose(
        primitive_cell_fractions(on_primitive, volumes), np.ones(len(phonopys))
    )

    # States that record no cell of their own are taken as already normalized.
    no_cell = [
        ElectronicStates(
            eigenvalues=np.zeros((1, 1, 1)), weights=np.ones(1), n_electrons=1.0
        )
    ] * len(phonopys)
    np.testing.assert_allclose(
        primitive_cell_fractions(no_cell, volumes), np.ones(len(phonopys))
    )


def test_electronic_states_are_scaled_to_the_primitive_cell(ph_nacl: Phonopy) -> None:
    """F_el from the states is put on the primitive-cell normalization.

    The states describe the unit cell the calculator ran on, while the phonon
    free energy is per primitive cell. NaCl is face-centred, so the two differ
    by a factor of four. Handing the same term over ready-made, already
    scaled, has to give the same answer.

    """
    from phonopy.qha.thermal import compute_electronic_thermal_properties_from_states

    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)

    # The bands vary from grid point to grid point, so F_el varies over the
    # lattice and its normalization reaches the minimized surface. The states
    # are recorded on the unit cell, which is what the calculator runs on.
    states = [
        _dummy_states(ph.unitcell, scale=1.0 + 0.05 * i)
        for i, ph in enumerate(phonopys)
    ]
    fe_raw = np.column_stack(
        [
            p.free_energy
            for p in compute_electronic_thermal_properties_from_states(
                states, TEMPERATURES, primitive_volumes=None
            )
        ]
    )

    from_states = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        electronic_structures=states,
        mesh=MESH,
        polynomial_degree=2,
    )
    ready_made = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        electronic_free_energies=fe_raw * 0.25,
        mesh=MESH,
        polynomial_degree=2,
    )
    np.testing.assert_allclose(
        from_states.equilibrium_lattice_parameters,
        ready_made.equilibrium_lattice_parameters,
    )
    # The unscaled term is a different answer, so the factor is doing work.
    unscaled = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        electronic_free_energies=fe_raw,
        mesh=MESH,
        polynomial_degree=2,
    )
    assert not np.allclose(
        from_states.equilibrium_lattice_parameters,
        unscaled.equilibrium_lattice_parameters,
    )


def test_run_anisotropic_electronic_free_energies_shape_checked(
    ph_nacl: Phonopy,
) -> None:
    """A F_el array of the wrong shape is rejected, not broadcast."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    wrong = np.zeros((len(TEMPERATURES), len(phonopys) - 1))
    with pytest.raises(ValueError, match="electronic_free_energies must have shape"):
        run_anisotropic_qha(
            phonopys,
            TEMPERATURES,
            internal_energies=energies,
            electronic_free_energies=wrong,
            mesh=MESH,
            polynomial_degree=2,
        )


def test_run_anisotropic_electronic_term_given_twice(ph_nacl: Phonopy) -> None:
    """Test that the two ways of giving the electronic term are exclusive."""
    from phonopy.electron.states import ElectronicStates

    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    states = [
        ElectronicStates(
            eigenvalues=np.zeros((1, 1, 1)), weights=np.ones(1), n_electrons=1.0
        )
    ] * len(phonopys)
    with pytest.raises(ValueError, match="give one or the other"):
        run_anisotropic_qha(
            phonopys,
            TEMPERATURES,
            internal_energies=energies,
            electronic_structures=states,
            electronic_free_energies=_electronic_free_energies(
                len(TEMPERATURES), len(phonopys)
            ),
            mesh=MESH,
            polynomial_degree=2,
        )


def test_run_anisotropic_precomputed_shape_checked(ph_nacl: Phonopy) -> None:
    """A free-energy array of the wrong shape is rejected, not broadcast."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    wrong = np.zeros((len(TEMPERATURES), len(phonopys) - 1))
    with pytest.raises(ValueError, match="phonon_free_energies must have shape"):
        run_anisotropic_qha(
            phonopys,
            TEMPERATURES,
            internal_energies=energies,
            phonon_free_energies=wrong,
            polynomial_degree=2,
        )


def test_thermal_properties_gamma_center_matches_length(ph_nacl: Phonopy) -> None:
    """Divisions given as numbers need is_gamma_center to match a length.

    phonopy enforces a Gamma-centred mesh for a mesh given as a length but
    not for explicit numbers of divisions, which fall back to Monkhorst-Pack
    and sit half a division away. An anisotropic QHA that pins the divisions
    so that every lattice grid point is sampled identically has to ask for
    the Gamma-centred grid as well, or it changes the sampling while trying
    to hold it fixed.

    """
    from phonopy.phonon.grid import length2mesh
    from phonopy.qha.thermal import compute_thermal_properties

    phonopys = [scaled_phonopy(ph_nacl, np.array([1.0, 1.0, 1.0]))]
    length = 20.0
    divisions = length2mesh(length, phonopys[0].primitive.cell)
    # Monkhorst-Pack shifts only along axes with an even number of
    # divisions, so an odd mesh would make the inequality below vacuous.
    assert all(int(n) % 2 == 0 for n in divisions)

    by_length, _, _ = compute_thermal_properties(phonopys, TEMPERATURES, length)
    centred, _, _ = compute_thermal_properties(
        phonopys, TEMPERATURES, divisions, is_gamma_center=True
    )
    shifted, _, _ = compute_thermal_properties(phonopys, TEMPERATURES, divisions)

    np.testing.assert_allclose(centred, by_length, rtol=1e-12, atol=0.0)
    # The default is phonopy's own, and it samples a different set of q.
    assert not np.allclose(shifted, by_length, rtol=1e-8, atol=0.0)


def test_run_anisotropic_qha_passes_gamma_center(ph_nacl: Phonopy) -> None:
    """The flag reaches the sampling inside run_anisotropic_qha."""
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.thermal import compute_thermal_properties

    # An even mesh, so that the Monkhorst-Pack shift exists to be avoided.
    even_mesh = [10, 10, 10]
    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        mesh=even_mesh,
        polynomial_degree=2,
        is_gamma_center=True,
    )

    fe_phonon, _, _ = compute_thermal_properties(
        phonopys,
        TEMPERATURES,
        even_mesh,
        is_gamma_center=True,
        exclude_gamma_acoustic=True,
    )
    reference = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        phonon_free_energies=fe_phonon / get_physical_units().EvTokJmol,
        polynomial_degree=2,
        # The mesh path above smooths nothing, and only smoothing decides
        # whether the highest temperature is returned.
        lattice_smoothing="none",
    )
    np.testing.assert_allclose(
        result.helmholtz_lattice, reference.helmholtz_lattice, rtol=1e-12, atol=0.0
    )
    # And it is not simply the default path under another name.
    shifted, _, _ = compute_thermal_properties(phonopys, TEMPERATURES, even_mesh)
    assert not np.allclose(fe_phonon, shifted, rtol=1e-8, atol=0.0)


def _noisy_lattice(temperatures: NDArray[np.double]) -> NDArray[np.double]:
    """Return a lattice parameter that contracts, then expands, plus noise.

    The Einstein fit is meant for exactly this shape, and the noise is what a
    sampled free energy leaves in a per-temperature minimization.

    """
    from phonopy.qha.lattice_smoothing import _einstein_term

    clean = (
        3.2
        - 0.004 * _einstein_term(temperatures, 90.0) / 90.0
        + 0.010 * _einstein_term(temperatures, 320.0) / 320.0
    )
    rng = np.random.default_rng(1)
    noisy = clean + rng.normal(scale=2e-5, size=len(temperatures))
    return np.column_stack([clean, clean, noisy])


def test_smoothing_removes_the_scatter_of_a_sampled_free_energy() -> None:
    """Test that smoothing turns a noisy lattice parameter into a smooth one."""
    from phonopy.qha.lattice_smoothing import fit_lattice_parameter

    temperatures = np.arange(0.0, 401.0, 10.0)
    lattice = _noisy_lattice(temperatures)
    fit = fit_lattice_parameter(temperatures, lattice[:, 2])
    smoothed = fit.evaluate(temperatures)

    # The noisy series comes back close to the clean one it was made from.
    assert np.abs(smoothed - lattice[:, 0]).max() < 1e-4
    # The expansion vanishes at 0 K, which is what the Einstein form imposes.
    assert fit.slope(temperatures)[0] == pytest.approx(0.0, abs=1e-12)
    # A clean series is reproduced by the form it was built from.
    clean = fit_lattice_parameter(temperatures, lattice[:, 0])
    np.testing.assert_allclose(clean.evaluate(temperatures), lattice[:, 0])


def test_run_anisotropic_rejects_an_unknown_smoothing(ph_nacl: Phonopy) -> None:
    """Test that a smoothing method that is not offered is refused, not ignored."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    with pytest.raises(ValueError, match="lattice_smoothing must be one of"):
        run_anisotropic_qha(
            phonopys,
            TEMPERATURES,
            internal_energies=_tetragonal_internal_energies(phonopys),
            mesh=MESH,
            polynomial_degree=2,
            lattice_smoothing="spline",
        )


def test_run_anisotropic_smoothing_uses_the_analytic_slope(ph_nacl: Phonopy) -> None:
    """Test that smoothing changes the expansions and keeps beta consistent.

    With a smoothed lattice the expansions are the analytic slope of the
    fitted model rather than central differences of it, and beta is their
    sum, since the volume is the product of the three lengths.

    """
    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    kwargs = dict(
        internal_energies=energies, mesh=MESH, polynomial_degree=2, temperatures=None
    )
    del kwargs["temperatures"]

    raw = run_anisotropic_qha(phonopys, TEMPERATURES, **kwargs)
    smoothed = run_anisotropic_qha(
        phonopys, TEMPERATURES, lattice_smoothing="einstein", **kwargs
    )

    assert raw.lattice_smoothing == "none"
    assert smoothed.lattice_smoothing == "einstein"
    # The central differences leave the highest temperature without a value,
    # while the analytic slope has one there.
    assert raw.temperatures.shape == (len(TEMPERATURES) - 1,)
    assert smoothed.temperatures.shape == (len(TEMPERATURES),)
    assert smoothed.axial_thermal_expansions.shape == (len(TEMPERATURES), 3)
    np.testing.assert_allclose(
        smoothed.thermal_expansion,
        smoothed.axial_thermal_expansions.sum(axis=1),
        rtol=1e-12,
    )
    # The raw expansions carry the leading zero of the central differences;
    # the smoothed ones come from a model whose slope vanishes at 0 K.
    assert raw.axial_thermal_expansions[0].max() == 0.0
    assert smoothed.axial_thermal_expansions[0] == pytest.approx(0.0, abs=1e-12)

    # The smoothed run keeps the minima it was fitted to, which are the raw
    # run's own over the temperatures the raw run returns.
    # An unsmoothed run's lattice parameters are the minima themselves.
    np.testing.assert_array_equal(
        raw.unsmoothed_lattice_parameters, raw.equilibrium_lattice_parameters
    )
    assert smoothed.unsmoothed_lattice_parameters.shape == (len(TEMPERATURES), 3)
    np.testing.assert_allclose(
        smoothed.unsmoothed_lattice_parameters[: len(raw.temperatures)],
        raw.equilibrium_lattice_parameters,
        rtol=1e-12,
    )
    # The fit follows the minima closely here, so how far it sits from them is
    # no test of anything; what is tested is that they are two arrays.
    assert not np.array_equal(
        smoothed.unsmoothed_lattice_parameters,
        smoothed.equilibrium_lattice_parameters,
    )


def test_lattice_fit_evaluates_between_the_fitted_temperatures() -> None:
    """Test that the fit interpolates, and that its slope is that curve's."""
    from phonopy.qha.lattice_smoothing import fit_lattice_parameter

    temperatures = np.arange(0.0, 401.0, 10.0)
    lattice = _noisy_lattice(temperatures)
    fit = fit_lattice_parameter(temperatures, lattice[:, 2])

    # Between the fitted temperatures it follows the curve the noisy series
    # was made from.
    midpoints = temperatures[:-1] + 5.0
    clean = _noisy_lattice(midpoints)[:, 0]
    assert np.abs(fit.evaluate(midpoints) - clean).max() < 1e-4

    # The analytic slope is the slope of the curve evaluate draws, which is
    # the only thing tying the two methods together.
    h = 1e-3
    numerical = (fit.evaluate(midpoints + h) - fit.evaluate(midpoints - h)) / (2 * h)
    np.testing.assert_allclose(fit.slope(midpoints), numerical, rtol=1e-6, atol=1e-12)

    # One temperature is a sequence of length one; a scalar is refused, so
    # that what comes back has the shape of what went in.
    np.testing.assert_allclose(fit.evaluate([155.0]), fit.evaluate(np.array([155.0])))
    with pytest.raises(ValueError, match="must be a 1D array"):
        fit.evaluate(155.0)  # type: ignore[arg-type]


def test_lattice_fit_refuses_to_extrapolate() -> None:
    """Test that a temperature outside the fitted range is refused.

    A term whose Einstein temperature is far above the fitted range costs the
    residual nothing and turns on beyond it, so the model is an interpolation
    and evaluating it outside is an error rather than a number.

    """
    from phonopy.qha.lattice_smoothing import fit_lattice_parameter

    temperatures = np.arange(0.0, 401.0, 10.0)
    fit = fit_lattice_parameter(temperatures, _noisy_lattice(temperatures)[:, 2])

    # The ends of the fitted range are inside it.
    np.testing.assert_allclose(
        fit.evaluate([400.0])[0], fit.evaluate(temperatures)[-1], rtol=1e-12
    )
    with pytest.raises(ValueError, match="does not extrapolate"):
        fit.evaluate([500.0])
    with pytest.raises(ValueError, match="does not extrapolate"):
        fit.slope(np.array([-10.0, 100.0]))


def test_lattice_smoothing_follows_the_lattice_dof() -> None:
    """Test that the fits are assigned by the free lattice DOF of the cells.

    a and b of a tetragonal cell are one free DOF, so they are fitted once
    and both read that fit.

    """
    from phonopy.qha.anisotropic import _fit_lattice_smoothing

    lengths = np.array([[3.0 + d, 3.0 + d, 5.0 - d] for d in (-0.02, 0.0, 0.02)])
    grid = LatticeGrid(np.array([np.diag(row) for row in lengths]), np.eye(3))
    temperatures = np.arange(0.0, 401.0, 10.0)
    series = _noisy_lattice(temperatures)
    lattice = np.column_stack([series[:, 2], series[:, 2], series[:, 0] + 2.0])

    fit = _fit_lattice_smoothing("einstein", grid, temperatures, lattice, 2)

    # One fit for the one free DOF a and b share, and one for c.
    assert len(fit.free_axis_fits) == 2

    probe = np.array([15.0, 155.0])
    spread = grid.spread(fit.equilibrium_free_axis_lengths(probe))
    np.testing.assert_array_equal(spread[:, 1], spread[:, 0])
    assert not np.allclose(spread[:, 2], spread[:, 0])

    # The method the fits were made with is carried, not inferred later.
    assert fit.method == "einstein"


def test_smoothing_terms_reach_the_output_header(
    ph_nacl: Phonopy, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that the run's smoothing settings are written with its numbers.

    How many Einstein terms a(T) was fitted with changes the numbers in the
    file, so the file says which run it is. The result reads the count off
    the fits themselves, and the header off the result.

    The header is what is tested, not the fit, so the fit is replaced by one
    that returns a fixed curve with as many terms as it is asked for. A real
    three-term fit of these few points is fragile: it was seen to pass on
    macOS and fail on Windows with every converged fit rejected.

    """
    import phonopy.qha.anisotropic
    from phonopy.qha import anisotropic_output
    from phonopy.qha.lattice_smoothing import EinsteinFit

    def fixed_fit(
        temperatures: NDArray[np.double], values: NDArray[np.double], n_terms: int = 2
    ) -> EinsteinFit:
        temps = np.asarray(temperatures, dtype="double")
        return EinsteinFit(
            y0=float(values[0]),
            amplitudes=(1e-3,) * n_terms,
            thetas=tuple(100.0 * (i + 1) for i in range(n_terms)),
            temperature_range=(float(temps.min()), float(temps.max())),
            rms=0.0,
            n_converged=1,
            n_accepted=1,
        )

    monkeypatch.setattr(phonopy.qha.anisotropic, "fit_lattice_parameter", fixed_fit)
    phonopys = _tetragonal_phonopys(ph_nacl)
    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=_tetragonal_internal_energies(phonopys),
        mesh=MESH,
        polynomial_degree=2,
        lattice_smoothing="einstein",
        smoothing_terms=3,
    )

    assert result.lattice_smoothing_fit is not None
    assert result.lattice_smoothing_fit.n_terms == 3

    filename = tmp_path / "lattice_parameters-temperature.dat"
    anisotropic_output.write_lattice_parameters_temperature(result, filename)
    header = filename.read_text().splitlines()[0]

    assert "smooth_lattice=einstein" in header
    assert "smooth_terms=3" in header


def test_lattice_smoothing_reports_each_fit(capsys: pytest.CaptureFixture) -> None:
    """Test that a verbose fit prints what each Einstein fit came out as.

    The residual and the number of accepted starting guesses are recorded
    nowhere else, so without this line a fit chosen from one guess out of
    twelve looks like one chosen from all twelve.

    """
    from phonopy.qha.anisotropic import _fit_lattice_smoothing

    lengths = np.array([[3.0 + d, 3.0 + d, 5.0 - d] for d in (-0.02, 0.0, 0.02)])
    grid = LatticeGrid(np.array([np.diag(row) for row in lengths]), np.eye(3))
    temperatures = np.arange(0.0, 401.0, 10.0)
    series = _noisy_lattice(temperatures)
    lattice = np.column_stack([series[:, 2], series[:, 2], series[:, 0] + 2.0])

    _fit_lattice_smoothing("einstein", grid, temperatures, lattice, 2, verbose=True)

    lines = [
        line for line in capsys.readouterr().out.splitlines() if "Einstein fit" in line
    ]
    assert len(lines) == 2  # one per free DOF, not one per length
    assert lines[0].startswith("Einstein fit of a:")
    assert lines[1].startswith("Einstein fit of c:")
    assert "accepted" in lines[0]


def test_lattice_smoothing_refuses_a_method_it_does_not_fit() -> None:
    """Test that a named method that is not fitted raises, not falls back.

    A method added to SMOOTHING_METHODS but not to the fitting must stop
    here, rather than being answered with an Einstein fit under its name.

    """
    from phonopy.qha.anisotropic import _fit_lattice_smoothing

    temperatures = np.arange(0.0, 401.0, 10.0)
    lattice = _noisy_lattice(temperatures)
    lengths = np.array([[3.0 + d, 4.0 + d, 5.0 - d] for d in (-0.02, 0.0, 0.02)])
    grid = LatticeGrid(np.array([np.diag(row) for row in lengths]), np.eye(3))
    with pytest.raises(ValueError, match="is not implemented"):
        _fit_lattice_smoothing(
            "spline",  # type: ignore[arg-type]
            grid,
            temperatures,
            lattice,
            2,
        )


def test_result_evaluates_the_lattice_between_its_temperatures(
    ph_nacl: Phonopy,
) -> None:
    """Test that a smoothed result carries its model and evaluates it."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=_tetragonal_internal_energies(phonopys),
        mesh=MESH,
        polynomial_degree=2,
        lattice_smoothing="einstein",
    )

    # On its own temperatures the model gives back what the result holds.
    t = result.temperatures
    np.testing.assert_allclose(
        result.lattice_parameters_at(t),
        result.equilibrium_lattice_parameters,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result.axial_thermal_expansions_at(t),
        result.axial_thermal_expansions,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result.thermal_expansion_at(t), result.thermal_expansion, rtol=1e-12
    )
    np.testing.assert_allclose(
        result.equilibrium_volumes_at(t), result.equilibrium_volumes, rtol=1e-12
    )

    # Between them the expansions stay the logarithmic derivative of the
    # lengths the same model gives.
    mid = t[:-1] + np.diff(t) / 2
    h = 1e-2
    numerical = (
        result.lattice_parameters_at(mid + h) - result.lattice_parameters_at(mid - h)
    ) / (2 * h)
    np.testing.assert_allclose(
        result.axial_thermal_expansions_at(mid),
        numerical / result.lattice_parameters_at(mid),
        rtol=1e-6,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="does not extrapolate"):
        result.lattice_parameters_at([t[-1] + 100.0])


def test_result_without_smoothing_carries_no_model(ph_nacl: Phonopy) -> None:
    """Test that an unsmoothed result says it has no model rather than making one."""
    phonopys = _tetragonal_phonopys(ph_nacl)
    result = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=_tetragonal_internal_energies(phonopys),
        mesh=MESH,
        polynomial_degree=2,
        lattice_smoothing="none",
    )

    assert result.lattice_smoothing_fit is None
    with pytest.raises(ValueError, match="were not smoothed"):
        result.lattice_parameters_at([100.0])
    with pytest.raises(ValueError, match="were not smoothed"):
        result.axial_thermal_expansions_at([100.0])


def test_internal_energy_folded_into_the_free_energies(ph_nacl: Phonopy) -> None:
    """U in the free energies with U = 0 is the same surface as U beside them.

    An MLP evaluates the undisplaced supercell, so its free energy can be put
    on its own energy scale instead of the calculator's static energy. The
    driver only sums the terms, and this is what says so.

    """
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.thermal import compute_thermal_properties

    phonopys = _tetragonal_phonopys(ph_nacl)
    energies = _tetragonal_internal_energies(phonopys)
    fe_phonon, _, _ = compute_thermal_properties(phonopys, TEMPERATURES, MESH)
    fe_phonon_ev = fe_phonon / get_physical_units().EvTokJmol

    beside = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=energies,
        phonon_free_energies=fe_phonon_ev,
        polynomial_degree=2,
    )
    folded = run_anisotropic_qha(
        phonopys,
        TEMPERATURES,
        internal_energies=np.zeros(len(phonopys)),
        phonon_free_energies=fe_phonon_ev + np.array(energies)[None, :],
        polynomial_degree=2,
    )

    for name in (
        "equilibrium_lattice_parameters",
        "equilibrium_volumes",
        "axial_thermal_expansions",
        "thermal_expansion",
        "helmholtz_lattice",
        "gibbs_free_energies",
    ):
        np.testing.assert_allclose(
            getattr(folded, name), getattr(beside, name), rtol=1e-12, atol=0.0
        )
