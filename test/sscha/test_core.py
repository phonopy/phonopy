# SPDX-License-Identifier: BSD-3-Clause
"""Tests for MLP SSCHA."""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from phonopy import Phonopy
from phonopy.harmonic.force_constants import compact_fc_to_full_fc
from phonopy.interface.mlp import PhonopyMLP
from phonopy.physical_units import get_physical_units
from phonopy.sscha.core import MLPSSCHA
from phonopy.structure.atoms import PhonopyAtoms

cwd = pathlib.Path(__file__).parent


class HarmonicPotential(PhonopyMLP):
    """Harmonic potential of given force constants in place of an MLP.

    The SSCHA solution of a harmonic potential is known: its own force
    constants and their harmonic free energy, whatever displacements are
    sampled. Tests with it need neither a tolerance for the sampling noise
    nor pypolymlp.

    """

    def __init__(
        self, supercell: PhonopyAtoms, force_constants: NDArray[np.double]
    ) -> None:
        super().__init__()
        self._supercell = supercell
        self._force_constants = force_constants

    def evaluate(
        self, supercells_with_displacements: Sequence[PhonopyAtoms | None]
    ) -> tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]]:
        """Return energies, forces, and zero stresses.

        The energy without displacements is set to a non-zero value because
        SSCHA has to subtract it.

        """
        energies = []
        forces = []
        for supercell in supercells_with_displacements:
            assert supercell is not None
            diff = supercell.scaled_positions - self._supercell.scaled_positions
            u = (diff - np.rint(diff)) @ self._supercell.cell
            f = -np.einsum("ijab,jb->ia", self._force_constants, u)
            energies.append(-3.0 - (f * u).sum() / 2)
            forces.append(f)
        return np.array(energies), np.array(forces), np.zeros((len(forces), 6))


@pytest.fixture(scope="module")
def ph_harmonic(ph_nacl_rd_symfc: Phonopy) -> Phonopy:
    """Return NaCl with full force constants, those of the harmonic potential.

    They were fitted by symfc, so that symfc can represent them exactly.

    """
    ph = ph_nacl_rd_symfc.replicate(log_level=0)
    fc = ph_nacl_rd_symfc.force_constants
    assert fc is not None
    ph.force_constants = compact_fc_to_full_fc(ph.primitive, fc)
    return ph


@pytest.mark.parametrize("scale", [None, 0.8])
def test_MLPSSCHA_solves_a_harmonic_potential(
    ph_harmonic: Phonopy, scale: float | None
) -> None:
    """The force constants and the free energy must be the exact ones.

    The run starts without force constants or from those of the potential
    scaled by 0.8. From the latter, the first iteration samples with wrong
    force constants and has a finite anharmonic part, and its refit corrects
    them for the second.

    """
    temperature = 500.0
    mesh = 20.0
    potential_fc = ph_harmonic.force_constants
    assert potential_fc is not None
    ph = ph_harmonic.replicate()
    if scale is not None:
        ph.force_constants = potential_fc * scale

    sscha = MLPSSCHA(
        ph,
        HarmonicPotential(ph.supercell, potential_fc),
        number_of_snapshots=2,
        max_iterations=2,
        temperature=temperature,
        random_seed=42,
        mesh=mesh,
    )
    for iteration in sscha:
        if iteration == 1 and scale is not None:
            u = sscha.phonopy.displacements
            assert isinstance(u, np.ndarray)
            harmonic_energies = np.einsum("ijab,mia,mjb->m", potential_fc, u, u) / 2
            n_cell = len(ph.supercell) / len(ph.primitive)
            anharmonic = (1 - scale) * harmonic_energies.mean() / n_cell
            assert anharmonic > 1e-3
            assert sscha.history[0].anharmonic == pytest.approx(anharmonic, rel=1e-8)

    np.testing.assert_allclose(sscha.force_constants, potential_fc, atol=1e-10)

    ph_ref = ph_harmonic.replicate()
    ph_ref.force_constants = potential_fc
    ph_ref.run_mesh(mesh)
    ph_ref.run_thermal_properties(
        temperatures=[temperature], exclude_gamma_acoustic=True
    )
    assert ph_ref.thermal_properties is not None
    free_energy = ph_ref.thermal_properties.free_energy
    assert free_energy is not None
    result = sscha.history[-1]
    assert result.iteration == 2
    assert result.anharmonic == pytest.approx(0, abs=1e-10)
    assert result.free_energy == pytest.approx(
        free_energy[0] / get_physical_units().EvTokJmol, rel=1e-8
    )


def test_MLPSSCHA_samples_at_the_given_temperature(ph_harmonic: Phonopy) -> None:
    """The temperature must reach the sampling.

    test_MLPSSCHA_solves_a_harmonic_potential cannot tell, because its
    solution does not depend on the displacements. That the displacements
    follow the canonical ensemble at the temperature they are asked for is
    tested in test_random_displacements.py.

    """
    fc = ph_harmonic.force_constants
    assert fc is not None

    def generate(temperature: float, random_seed: int | None) -> NDArray[np.double]:
        ph = ph_harmonic.replicate()
        ph.force_constants = fc
        ph.generate_displacements(
            number_of_snapshots=2, temperature=temperature, random_seed=random_seed
        )
        assert isinstance(ph.displacements, np.ndarray)
        return ph.displacements

    sscha = MLPSSCHA(
        ph_harmonic,
        HarmonicPotential(ph_harmonic.supercell, fc),
        number_of_snapshots=2,
        temperature=500,
        random_seed=42,
    )
    sscha.sample_supercells()
    seed = sscha._sampling_seed()
    displacements = sscha.phonopy.displacements
    np.testing.assert_allclose(displacements, generate(500, seed), atol=1e-10)
    # 300 K is the default of MLPSSCHA.
    assert not np.allclose(displacements, generate(300, seed), atol=1e-3)


@pytest.fixture(scope="module")
def mlp_kcl() -> PhonopyMLP:
    """Return PhonopyMLP instance for KCl."""
    pytest.importorskip("pypolymlp")
    return PhonopyMLP().load(cwd / ".." / "polymlp_KCL-120.yaml")


@pytest.fixture(scope="module")
def sscha_result(ph_kcl: Phonopy, mlp_kcl: PhonopyMLP) -> MLPSSCHA:
    """Return MLPSSCHA instance after 3 iterations with fixed random seed."""
    sscha = MLPSSCHA(
        ph_kcl,
        mlp_kcl,
        number_of_snapshots=10,
        max_iterations=3,
        temperature=300,
        random_seed=42,
        log_level=1,
    )
    sscha.run()
    return sscha


def test_MLPSSCHA(ph_kcl: Phonopy, mlp_kcl: PhonopyMLP) -> None:
    """Test MLPSSCHA class."""
    sscha = MLPSSCHA(
        ph_kcl,
        mlp_kcl,
        number_of_snapshots=2,
        max_iterations=2,
        temperature=300,
        log_level=2,
    )
    sscha.run()

    sscha = MLPSSCHA(
        ph_kcl,
        mlp_kcl,
        number_of_snapshots=2,
        max_iterations=2,
        temperature=300,
        log_level=1,
    )
    count = 0
    for i, _ in enumerate(sscha):
        count = i
    assert count == 2


def test_MLPSSCHA_force_constants_shape(sscha_result: MLPSSCHA) -> None:
    """Force constants shape should be (n_atoms, n_atoms, 3, 3)."""
    fc = sscha_result.force_constants
    n_atoms = len(sscha_result.phonopy.supercell)
    assert fc.shape == (n_atoms, n_atoms, 3, 3)


def test_MLPSSCHA_force_constants_symmetry(sscha_result: MLPSSCHA) -> None:
    """Force constants should satisfy fc[i,j,a,b] == fc[j,i,b,a]."""
    fc = sscha_result.force_constants
    np.testing.assert_allclose(fc, fc.transpose(1, 0, 3, 2), atol=1e-10)


def test_MLPSSCHA_force_constants_diagonal_block(sscha_result: MLPSSCHA) -> None:
    """Self-interaction block fc[i,i] should be isotropic and positive."""
    fc = sscha_result.force_constants
    # KCl has cubic symmetry: diagonal block is proportional to identity
    np.testing.assert_allclose(fc[0, 0, 0, 0], fc[0, 0, 1, 1], rtol=1e-6)
    np.testing.assert_allclose(fc[0, 0, 0, 0], fc[0, 0, 2, 2], rtol=1e-6)
    np.testing.assert_allclose(fc[0, 0, 0, 1], 0.0, atol=1e-10)
    # Self-interaction eigenvalue must be positive (stable structure)
    assert fc[0, 0, 0, 0] > 0


def test_MLPSSCHA_force_constants_values(sscha_result: MLPSSCHA) -> None:
    """Force constants should come out at the magnitude expected for KCl.

    This is a rough check that the MLP is used properly. The exact one is
    test_MLPSSCHA_solves_a_harmonic_potential.

    Over 30 random seeds with the 10 supercells per iteration used here, the
    value was 2.12 with a standard deviation of 0.03. The tolerance covers
    that, and leaves out 1.90, the value after the initialization step, so
    that the iterations are known to have changed the force constants.

    """
    fc = sscha_result.force_constants
    np.testing.assert_allclose(fc[0, 0], np.eye(3) * 2.12, atol=0.15)


def test_MLPSSCHA_free_energy(sscha_result: MLPSSCHA) -> None:
    """Free energy should come out at the magnitude expected for KCl.

    This is a rough check as test_MLPSSCHA_force_constants_values is. Over the
    same random seeds, the value was -0.0981 with a standard deviation of
    0.0007.

    """
    sscha_result.calculate_free_energy()
    assert isinstance(sscha_result.free_energy, float)
    assert sscha_result.free_energy == pytest.approx(-0.0981, abs=5e-3)
    # The error is a standard error of the mean over the sampled supercells,
    # so its value depends on the random numbers.
    assert np.isfinite(sscha_result.free_energy_error)
    assert sscha_result.free_energy_error > 0


def test_MLPSSCHA_history_skips_initialization(sscha_result: MLPSSCHA) -> None:
    """Every iteration records a free energy, the initialization step none.

    The displacements of the initialization step are drawn at a fixed distance
    rather than from a canonical ensemble, so no free energy belongs to it.
    The count is the same whether or not force constants were provided: with
    them the iterations start at 1, without them iteration 0 runs first and
    contributes nothing.

    """
    assert [result.iteration for result in sscha_result.history] == [1, 2, 3]
    for result in sscha_result.history:
        assert result.free_energy == pytest.approx(result.harmonic + result.anharmonic)
        assert np.isfinite(result.free_energy_error)


def test_MLPSSCHA_free_energy_of_sampled_force_constants(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP, sscha_result: MLPSSCHA
) -> None:
    """The free energy of an iteration belongs to the force constants sampled.

    Its harmonic part must therefore be that of the force constants the
    iteration started from, not of the ones it fits from the sample. Only then
    do the two parts of the free energy come from the same force constants.

    """
    mesh = 20.0
    fc = sscha_result.force_constants
    ph = ph_kcl.replicate()
    ph.force_constants = fc
    sscha = MLPSSCHA(
        ph,
        mlp_kcl,
        number_of_snapshots=10,
        temperature=300,
        random_seed=42,
        mesh=mesh,
    )
    assert next(iter(sscha)) == 1
    (result,) = sscha.history

    ph_ref = ph_kcl.replicate()
    ph_ref.force_constants = fc
    ph_ref.run_mesh(mesh=mesh)
    # MLPSSCHA excludes the acoustic modes at Gamma from F_harm by default.
    ph_ref.run_thermal_properties(temperatures=[300], exclude_gamma_acoustic=True)
    thermal_properties = ph_ref.thermal_properties
    assert thermal_properties is not None
    harmonic_free_energy = thermal_properties.free_energy
    assert harmonic_free_energy is not None
    harmonic = harmonic_free_energy[0] / get_physical_units().EvTokJmol
    assert result.harmonic == pytest.approx(harmonic, rel=1e-10)

    # The iteration did refit the force constants, so the check above is not
    # satisfied trivially by the two sets being the same.
    assert not np.allclose(sscha.force_constants, fc, atol=1e-6)


def test_MLPSSCHA_mesh_is_used_for_the_harmonic_part(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP, sscha_result: MLPSSCHA
) -> None:
    """The mesh given at instantiation reaches the free energy calculation."""
    ph = ph_kcl.replicate()
    ph.force_constants = sscha_result.force_constants
    sscha = MLPSSCHA(
        ph, mlp_kcl, number_of_snapshots=2, temperature=300, mesh=[3, 3, 3]
    )
    assert sscha.mesh == [3, 3, 3]
    sscha.sample_supercells()
    sscha.calculate_free_energy()
    assert sscha.phonopy.mesh_numbers is not None
    np.testing.assert_array_equal(sscha.phonopy.mesh_numbers, [3, 3, 3])


def test_MLPSSCHA_iterations_do_not_share_random_numbers(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP, sscha_result: MLPSSCHA
) -> None:
    """Every iteration must draw its own random numbers.

    One seed reused by all of them would make the iterations draw the same
    numbers, so their free energies would no longer be independent samples of
    the same quantity and averaging them would gain less than 1/sqrt(K).

    """
    fc = sscha_result.force_constants

    def sample(iteration: int) -> np.ndarray:
        ph = ph_kcl.replicate()
        ph.force_constants = fc
        sscha = MLPSSCHA(
            ph, mlp_kcl, number_of_snapshots=5, temperature=300, random_seed=42
        )
        # The iteration the sampling belongs to; set here because sampling the
        # same force constants twice is what makes the comparison meaningful.
        sscha._iter_counter = iteration
        sscha.sample_supercells()
        displacements = sscha.phonopy.displacements
        assert isinstance(displacements, np.ndarray)
        return displacements.copy()

    first, second = sample(1), sample(2)
    assert not np.allclose(first, second)
    # The same seed and the same iteration still reproduce the same sampling.
    np.testing.assert_allclose(first, sample(1), atol=1e-14)


def test_MLPSSCHA_free_energy_before_sampling(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP
) -> None:
    """Asking for a free energy that was never calculated is an error."""
    sscha = MLPSSCHA(ph_kcl.replicate(), mlp_kcl, number_of_snapshots=2)
    with pytest.raises(RuntimeError):
        _ = sscha.free_energy


def test_MLPSSCHA_sample_supercells(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP, sscha_result: MLPSSCHA
) -> None:
    """Force constants must survive the sampling to give the free energy.

    Mutating the displacement dataset clears the force constants of the
    Phonopy instance. In the iteration they are computed again just after the
    sampling, but the free energy of given force constants can be evaluated
    only if the sampling keeps them.

    """
    ph = ph_kcl.replicate()
    ph.force_constants = sscha_result.force_constants
    sscha = MLPSSCHA(
        ph, mlp_kcl, number_of_snapshots=10, temperature=300, random_seed=42
    )
    sscha.sample_supercells()

    assert sscha.phonopy.force_constants is not None
    np.testing.assert_allclose(
        sscha.phonopy.force_constants, sscha_result.force_constants, atol=1e-10
    )

    sscha.calculate_free_energy()
    assert np.isfinite(sscha.free_energy)


def test_MLPSSCHA_harmonic_potential_energies_match_the_direct_contraction(
    sscha_result: MLPSSCHA,
) -> None:
    """The matrix product must reproduce the sum it replaces.

    The harmonic potential energy of supercell m is

        (1/2) sum_{i j k l} Phi[i, j, k, l] u[m, i, k] u[m, j, l],

    which reads directly as a three-operand einsum. It is evaluated as a
    matrix product over a flattened (atom, Cartesian) index instead, because
    einsum without ``optimize`` contracts three operands in a serial loop of
    its own: on a 128-atom supercell with 2,500 snapshots that was 1.21 s on
    one core against 0.002 s threaded, once per SSCHA iteration. This pins the
    two against each other so the rewrite cannot drift from its definition.

    """
    d = sscha_result.phonopy.displacements
    assert isinstance(d, np.ndarray)
    direct = np.einsum("ijkl,mik,mjl->m", sscha_result.force_constants, d, d) / 2
    np.testing.assert_allclose(
        sscha_result._harmonic_potential_energies, direct, rtol=1e-12, atol=1e-12
    )


def test_MLPSSCHA_passes_the_fc_calculator_and_its_options(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both must reach produce_force_constants on every iteration.

    The calculator was accepted, stored and exposed as a property while the
    iteration called symfc by name regardless. The options are what carry
    ``use_mkl = True`` to symfc, whose sparse products are otherwise scipy's
    and single-threaded.

    """
    ph = ph_kcl.replicate()
    sscha = MLPSSCHA(
        ph,
        mlp_kcl,
        number_of_snapshots=2,
        max_iterations=2,
        temperature=300,
        fc_calculator="symfc",
        fc_calculator_options="use_mkl = False",
    )
    assert sscha.fc_calculator == "symfc"
    assert sscha.fc_calculator_options == "use_mkl = False"

    seen = []
    original = type(sscha.phonopy).produce_force_constants

    def record(self, *args, **kwargs):
        seen.append((kwargs.get("fc_calculator"), kwargs.get("fc_calculator_options")))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(sscha.phonopy), "produce_force_constants", record)
    sscha.run()

    assert seen, "produce_force_constants was never called"
    for calculator, options in seen:
        assert calculator == "symfc"
        assert options == "use_mkl = False"


def test_MLPSSCHA_compact_force_constants(
    ph_kcl: Phonopy, mlp_kcl: PhonopyMLP, sscha_result: MLPSSCHA
) -> None:
    """Compact force constants must be expanded to the full form.

    The harmonic potential energy is computed with the full force constants.

    """
    fc = sscha_result.force_constants
    ph = ph_kcl.replicate()
    p2s_map = ph.primitive.p2s_map
    ph.force_constants = fc[p2s_map]
    compact_fc = ph.force_constants
    assert compact_fc is not None
    assert compact_fc.shape[0] != compact_fc.shape[1]

    sscha = MLPSSCHA(ph, mlp_kcl, number_of_snapshots=2, temperature=300)
    n_atoms = len(sscha.phonopy.supercell)
    full_fc = sscha.phonopy.force_constants
    assert full_fc is not None
    assert full_fc.shape == (n_atoms, n_atoms, 3, 3)
    np.testing.assert_allclose(full_fc[p2s_map], fc[p2s_map], atol=1e-10)
