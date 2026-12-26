# SPDX-License-Identifier: BSD-3-Clause
"""Tests for symmetry-adapted phonon modes."""

from __future__ import annotations

import itertools
import pathlib

import numpy as np
import pytest

import phonopy
from phonopy import Phonopy
from phonopy.harmonic.dynamical_matrix import (
    diagonalize_dynamical_matrices,
    get_dynamical_matrices_at_qpoints,
    get_phonons_at_qpoints,
)
from phonopy.interface.vasp import read_vasp
from phonopy.phonon.symmetry_adapted_modes import (
    QPOINT_TOLERANCE,
    RANDOM_SEED,
    SymmetryAdaptedModes,
    _align,
    _get_characters,
    _get_little_group_of_nac_q_direction,
    _get_little_groups_of_qpoints,
    _get_num_unitary,
    _get_random_hermitian_matrix,
    _get_space_group_data,
    _get_symmetrized_lattice,
    _get_symmetrized_positions,
    _is_irreducible,
    diagonalize_dynamical_matrices_by_symmetry,
    get_little_group_operations,
    get_phonons_at_qpoints_by_symmetry,
    get_symmetry_adapted_unavailable_reason,
)
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import apply_site_mixture

data_dir = pathlib.Path(__file__).parent

# (space-group type, supercell, primitive matrix, q-points)
CASES = [
    ("P2", [3, 2, 2], np.eye(3), [[0, 0, 0], [0, 0, 0.5]]),
    ("Pc", [2, 2, 2], np.eye(3), [[0, 0, 0], [0, 0.5, 0]]),
    (
        "P222_1",
        [2, 2, 1],
        np.eye(3),
        [[0, 0, 0], [0, 0, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0.5]],
    ),
    (
        "Amm2",
        [3, 2, 2],
        [[1, 0, 0], [0, 0.5, -0.5], [0, 0.5, 0.5]],
        [[0, 0, 0], [0, 0, -0.5], [0.5, 0, -0.5], [0.5, 0.25, -0.25]],
    ),
    ("P4_1", [2, 2, 1], np.eye(3), [[0, 0, 0], [0, 0, 0.5]]),
    ("P-3m1", [3, 3, 2], np.eye(3), [[0, 0, 0], [1 / 3, 1 / 3, 0], [0, 0, 0.5]]),
    ("P6_222", [2, 2, 2], np.eye(3), [[0, 0, 0], [1 / 3, 1 / 3, 0.5]]),
    ("Pa-3", [2, 2, 2], np.eye(3), [[0, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0.5]]),
    ("P4_332", [1, 1, 1], np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0]]),
    ("P-43m", [2, 2, 2], np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5], [0.1, 0.1, 0.1]]),
]


def _get_phonon(spgtype, dim, pmat) -> Phonopy:
    cell = read_vasp(data_dir / f"POSCAR_{spgtype}")
    return phonopy.load(
        unitcell=cell,
        supercell_matrix=np.diag(dim),
        primitive_matrix=pmat,
        force_sets_filename=data_dir / f"FORCE_SETS_{spgtype}",
        symmetrize_fc=True,
    )


@pytest.fixture(scope="module", params=CASES, ids=[c[0] for c in CASES])
def case(request):
    """Return (phonon, q-points)."""
    spgtype, dim, pmat, qpoints = request.param
    return _get_phonon(spgtype, dim, pmat), qpoints


def _get_modes(phonon: Phonopy, q) -> SymmetryAdaptedModes:
    assert phonon.dynamical_matrix is not None
    return SymmetryAdaptedModes(phonon.dynamical_matrix, q, phonon.primitive_symmetry)


def test_operations_leave_dynamical_matrix_invariant(case):
    """Test the phase convention of the operations."""
    phonon, qpoints = case
    for q in qpoints:
        modes = _get_modes(phonon, q)
        dm = modes._dynamical_matrix
        scale = np.abs(dm).max()
        for op in modes.operations:
            np.testing.assert_allclose(
                op.transform_matrix(dm), dm, atol=1e-6 * scale, err_msg=f"q={q}"
            )


def test_operations_do_not_mix_colocated_species():
    """Operations must send an atom onto an atom of the same species.

    Ge and Sn share the cation sites of the rock-salt structure, where the
    positions alone do not tell them apart. The conventional unit cell is
    doubled along a, because the mix-up was found only in cells of more than
    16 atoms.

    """
    cations = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    sites = np.concatenate([cations, cations + 0.5])
    sites = np.concatenate([sites, sites + [1, 0, 0]]) / [2, 1, 1]
    is_cation = np.tile(np.repeat([True, False], 4), 2)
    unitcell = apply_site_mixture(
        PhonopyAtoms(
            cell=np.diag([11.2, 5.6, 5.6]),
            scaled_positions=np.concatenate(
                [sites[is_cation], sites[is_cation], sites[~is_cation]]
            ),
            symbols=["Ge"] * 8 + ["Sn"] * 8 + ["O"] * 8,
        ),
        [0.7] * 8 + [0.3] * 8 + [1.0] * 8,
    )
    phonon = Phonopy(
        unitcell,
        supercell_matrix=np.eye(3, dtype=int),
        primitive_matrix="P",
        site_mixture_scheme="split",
    )
    species = phonon.primitive.species_ids
    operations = get_little_group_operations(
        [0, 0, 0], phonon.primitive, phonon.primitive_symmetry
    )
    assert len(species) == 24
    for op in operations:
        np.testing.assert_array_equal(species[op.permutation], species)


def test_operations_rotate_complex_displacements(case):
    """Test T(S) against the rotation of a displacement field in real space.

    A complex displacement field u(j', n) = e_j' exp(2 pi i q . (x_j' + n)),
    i.e., a plane wave with wave vector q modulated by e over the atoms, is
    built from a random vector e over lattice vectors n.  The operation
    sends the displacement of atom j' in cell n to the image
    R (x_j' + n) + t as R_cart u.  For S Theta the field is complex
    conjugated first, which gives the same form with -q.  The rotated field
    must equal the field of the same form with q built from T e (or
    T conj(e)).  Unlike T D T^dagger, this comparison is sensitive to the
    overall phase exp(-i Rq . tau) of T.

    """
    phonon, qpoints = case
    primitive = phonon.primitive
    symmetry = phonon.primitive_symmetry
    rotations = symmetry.symmetry_operations["rotations"]
    translations = symmetry.symmetry_operations["translations"]
    lattice = _get_symmetrized_lattice(primitive.cell, rotations)
    positions = _get_symmetrized_positions(
        primitive.scaled_positions,
        lattice,
        rotations,
        translations,
        symmetry.tolerance,
        primitive.permutation_types,
    )
    num_atom = len(positions)
    rng = np.random.default_rng(0)
    e = rng.standard_normal((3 * num_atom, 1)) + 1j * rng.standard_normal(
        (3 * num_atom, 1)
    )
    cells = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype="double")
    for q in qpoints:
        q = np.array(q, dtype="double")
        for op in get_little_group_operations(q, primitive, symmetry):
            sign = -1 if op.is_antiunitary else 1
            e_src = (e.conj() if op.is_antiunitary else e).reshape(num_atom, 3)
            te = op.transform_vectors(e).reshape(num_atom, 3)
            # x[j', n]: positions of atom j' in cell n, shape (num_atom, 27, 3)
            x = positions[:, None, :] + cells[None, :, :]
            u = e_src[:, None, :] * np.exp(2j * np.pi * sign * (x @ q))[:, :, None]
            u_rot = u @ op.rotation_cartesian.T
            images = x @ op.rotation.T + op.translation
            x_dst = positions[op.permutation][:, None, :]
            shifts = images - x_dst
            np.testing.assert_allclose(shifts, np.rint(shifts), atol=1e-8)
            expected = (
                te[op.permutation][:, None, :]
                * np.exp(2j * np.pi * ((x_dst + np.rint(shifts)) @ q))[:, :, None]
            )
            np.testing.assert_allclose(
                u_rot, expected, atol=1e-10, err_msg=f"q={q}, rot={op.rotation}"
            )


def test_frequencies_and_eigenvectors(case):
    """Test frequencies against direct diagonalization and eigen equation."""
    phonon, qpoints = case
    for q in qpoints:
        modes = _get_modes(phonon, q)
        dm = modes._dynamical_matrix
        scale = np.abs(dm).max()
        eigvals = np.linalg.eigvalsh(dm)
        freqs = modes.frequencies / modes._factor
        vals = np.sign(freqs) * freqs**2
        np.testing.assert_allclose(vals, eigvals, atol=1e-6 * scale, err_msg=f"q={q}")
        vecs = modes.eigenvectors
        np.testing.assert_allclose(vecs.conj().T @ vecs, np.eye(len(vecs)), atol=1e-10)
        np.testing.assert_allclose(dm @ vecs, vecs * vals, atol=1e-6 * scale)


def test_sets_are_irreducible(case):
    """Test sum of |chi|^2 over the unitary operations.

    It is the order for an irreducible representation, and 2 or 4 times the
    order for a set made degenerate by time reversal.

    """
    phonon, qpoints = case
    for q in qpoints:
        modes = _get_modes(phonon, q)
        order = modes.characters.shape[1]
        for chars in modes.characters:
            ratio = np.vdot(chars, chars).real / order
            assert int(np.rint(ratio)) in (1, 2, 4)
            assert abs(ratio - np.rint(ratio)) < 1e-6


def _is_irreducible_at(
    modes: SymmetryAdaptedModes, subspaces: list[np.ndarray]
) -> bool:
    """Return _is_irreducible for subspaces under the operations of modes."""
    operations = modes.operations
    num_unitary = _get_num_unitary(operations)
    characters = _get_characters(operations, num_unitary, subspaces)
    return _is_irreducible(operations, num_unitary, subspaces, characters)


def test_is_irreducible_rejects_reducible_subspace(case):
    """Test the whole space of the bands, which is reducible, is rejected."""
    phonon, qpoints = case
    for q in qpoints:
        modes = _get_modes(phonon, q)
        whole = [np.eye(len(modes.frequencies), dtype="cdouble")]
        assert not _is_irreducible_at(modes, whole)


def test_is_irreducible_rejects_non_invariant_subspace(case):
    """Test one column of a degenerate set, which is not invariant, is rejected."""
    phonon, qpoints = case
    num_tested = 0
    for q in qpoints:
        modes = _get_modes(phonon, q)
        for band_set in modes.degenerate_sets:
            if len(band_set) > 1:
                column = [modes.eigenvectors[:, band_set[:1]]]
                assert not _is_irreducible_at(modes, column)
                num_tested += 1
    if num_tested == 0:
        pytest.skip("No degenerate set of two or more bands.")


def _identity_for_seeds(seeds):
    """Return _get_random_hermitian_matrix giving the identity for seeds.

    X of the identity is the identity, whose only eigenspace is the whole
    space of the bands, so the subspace is reducible.

    """

    def get_matrix(num_band, seed=RANDOM_SEED):
        if seed in seeds:
            return np.eye(num_band, dtype="cdouble")
        return _get_random_hermitian_matrix(num_band, seed)

    return get_matrix


def _frequencies_and_dims_of_sets(modes: SymmetryAdaptedModes):
    """Return (frequency rounded to 1e-4 THz, dimension) of each set, sorted.

    The order of sets of the same frequency to round-off, such as the
    acoustic sets at Gamma, depends on the matrix Y.

    """
    return sorted(
        (round(float(modes.frequencies[band_set[0]]), 4), len(band_set))
        for band_set in modes.degenerate_sets
    )


def test_reducible_subspace_is_retried_with_another_seed(case, monkeypatch):
    """Test a reducible subspace with the first Y is fixed by the next Y."""
    phonon, qpoints = case
    expected = _get_modes(phonon, qpoints[0])
    monkeypatch.setattr(
        "phonopy.phonon.symmetry_adapted_modes._get_random_hermitian_matrix",
        _identity_for_seeds({RANDOM_SEED}),
    )
    modes = _get_modes(phonon, qpoints[0])
    assert _frequencies_and_dims_of_sets(modes) == _frequencies_and_dims_of_sets(
        expected
    )
    # Frequencies of the acoustic modes at Gamma, square roots of eigenvalues
    # of the order of round-off, differ by about 1e-7 between the matrices Y.
    np.testing.assert_allclose(modes.frequencies, expected.frequencies, atol=1e-5)


def test_reducible_subspace_with_every_seed_raises(case, monkeypatch):
    """Test RuntimeError when the subspace is reducible with every Y."""
    phonon, qpoints = case
    monkeypatch.setattr(
        "phonopy.phonon.symmetry_adapted_modes._get_random_hermitian_matrix",
        _identity_for_seeds(set(range(RANDOM_SEED, RANDOM_SEED + 100))),
    )
    with pytest.raises(RuntimeError, match="Irreducible subspaces were not found"):
        _get_modes(phonon, qpoints[0])


def test_characters_match_irreps_at_gamma(case):
    """Test characters against IrReps where both give the same sets.

    IrReps splits the acoustic modes at Gamma when their frequencies differ
    by more than its tolerance, which gives non-integer characters.  Such
    sets are excluded by requiring the sum of |chi|^2 to be a multiple of
    the order.

    """
    phonon, _ = case
    phonon.run_irreps([0, 0, 0])
    irreps = phonon.irreps
    assert irreps is not None
    modes = _get_modes(phonon, [0, 0, 0])
    order = modes.characters.shape[1]
    assert len(irreps.characters[0]) == order
    irreps_sets = {}
    for bands, chars in zip(irreps.band_indices, irreps.characters, strict=True):
        ratio = np.vdot(chars, chars).real / order
        if abs(ratio - np.rint(ratio)) < 1e-6:
            irreps_sets[tuple(bands)] = chars
    num_compared = 0
    for bands, chars in zip(modes.degenerate_sets, modes.characters, strict=True):
        if tuple(bands) in irreps_sets:
            np.testing.assert_allclose(chars, irreps_sets[tuple(bands)], atol=1e-5)
            num_compared += 1
    assert num_compared > 0


def test_sets_of_same_type_are_aligned(case):
    """Test sets of the same type transform by the same matrices.

    The matrices of all operations, antiunitary ones included, are compared.

    """
    phonon, qpoints = case
    for q in qpoints:
        modes = _get_modes(phonon, q)
        gammas = []
        for bands in modes.degenerate_sets:
            e = modes.eigenvectors[:, bands]
            gamma = [e.conj().T @ op.transform_vectors(e) for op in modes.operations]
            gammas.append(np.array(gamma))
        num_compared = 0
        for i, j in itertools.combinations(range(len(gammas)), 2):
            if gammas[i].shape != gammas[j].shape:
                continue
            if np.abs(modes.characters[i] - modes.characters[j]).max() > 1e-5:
                continue
            np.testing.assert_allclose(
                gammas[i], gammas[j], atol=1e-8, err_msg=f"q={q}"
            )
            num_compared += 1
        assert num_compared > 0


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("phase", [0.0, 1.0, np.pi / 2])
def test_align_finds_rotation_of_any_phase(dim, phase):
    """Test _align on sets related by a known rotation Q.

    The unitary operations g form D3 (order 6) with its trivial (dim=1) or
    real two-dimensional (dim=2) irreducible representation Gamma_0(g).  The
    antiunitary operations are g Theta with S* the identity, so that
    Gamma_0(g Theta) = Gamma_0(g).  The other set has
    Gamma_c(g) = Q Gamma_0(g) Q^dagger and
    Gamma_c(g Theta) = Q Gamma_0(g Theta) Q^T with Q = exp(i phase) O for a
    real orthogonal O.  With phase = pi/2, Q is purely imaginary, and J is
    zero for every real R.

    """
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    if dim == 1:
        rot, mirror, ortho = np.eye(1), np.eye(1), np.eye(1)
    else:
        rot = np.array([[c, -s], [s, c]])
        mirror = np.diag([1.0, -1.0])
        ortho = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    unitary = [
        np.linalg.matrix_power(rot, k) @ np.linalg.matrix_power(mirror, m)
        for k in range(3)
        for m in range(2)
    ]
    gammas_ref = np.array(unitary + unitary, dtype="cdouble")
    rotation = np.exp(1j * phase) * ortho
    gammas_vecs = np.array(
        [rotation @ g @ rotation.conj().T for g in unitary]
        + [rotation @ g @ rotation.T for g in unitary],
        dtype="cdouble",
    )
    num_unitary = len(unitary)
    q = _align(np.eye(dim, dtype="cdouble"), gammas_vecs, gammas_ref, num_unitary)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(dim), atol=1e-12)
    for i, (gamma_vecs, gamma_ref) in enumerate(
        zip(gammas_vecs, gammas_ref, strict=True)
    ):
        q_op = q if i < num_unitary else q.conj()
        np.testing.assert_allclose(
            gamma_vecs @ q_op, q @ gamma_ref, atol=1e-12, err_msg=f"operation {i}"
        )


def test_result_is_reproducible(case):
    """Test two runs give identical results."""
    phonon, qpoints = case
    for q in qpoints:
        m1 = _get_modes(phonon, q)
        m2 = _get_modes(phonon, q)
        np.testing.assert_array_equal(m1.frequencies, m2.frequencies)
        np.testing.assert_array_equal(m1.eigenvectors, m2.eigenvectors)
        assert m1.degenerate_sets == m2.degenerate_sets


def _get_dynamical_matrices(phonon: Phonopy, qpoints) -> np.ndarray:
    assert phonon.dynamical_matrix is not None
    return get_dynamical_matrices_at_qpoints(
        phonon.dynamical_matrix, np.array(qpoints, dtype="double")
    )


def _get_sets_of_ids(ids_at_q: np.ndarray) -> list[list[int]]:
    """Return the bands of each set of degenerate ids, sets in order of ids."""
    return [np.flatnonzero(ids_at_q == root).tolist() for root in np.unique(ids_at_q)]


# General points on zone faces, whose unitary little group can have only the
# identity and whose antiunitary operation can pair all bands, e.g.,
# (0.2, 0.3, 0.5) of P222_1
_EXTRA_QPOINTS = [[0.2, 0.3, 0.5], [0.5, 0.3, 0.37], [0.2, 0.5, 0.37], [0.2, 0.3, 0.37]]


def _assert_sets_are_consecutive(ids_at_q: np.ndarray, sets: list[list[int]]):
    assert [band for band_set in sets for band in band_set] == list(
        range(len(ids_at_q))
    )
    assert all(ids_at_q[band_set[0]] == band_set[0] for band_set in sets)


@pytest.mark.parametrize("lang", ["Python", "Rust"])
def test_diagonalize_dynamical_matrices_by_symmetry(case, lang):
    """Test diagonalize_dynamical_matrices_by_symmetry against SymmetryAdaptedModes.

    The sets have the dimensions of those of SymmetryAdaptedModes, and each
    set lies in the span of the sets of SymmetryAdaptedModes of one type
    (equal characters), so that bands of different irreps stay apart also
    for the acoustic modes at Gamma.  A set is not compared with one set of
    SymmetryAdaptedModes, because the round-off differs between lang and
    SymmetryAdaptedModes: it decides the order of sets whose eigenvalues
    agree to round-off, and how sets of the same type with such eigenvalues
    are mixed, e.g., the two acoustic sets of irrep B at Gamma of P2.  The
    eigenvectors are those of D_sym, so they agree with the eigenvectors of
    the dynamical matrix to round-off of the force constants.

    """
    phonon, qpoints = case
    qpoints = list(qpoints) + _EXTRA_QPOINTS
    dms = _get_dynamical_matrices(phonon, qpoints)
    eigvals, eigvecs, ids = diagonalize_dynamical_matrices_by_symmetry(
        dms, qpoints, phonon.primitive, phonon.primitive_symmetry, lang=lang
    )
    ref_eigvals, _ = diagonalize_dynamical_matrices(dms)
    np.testing.assert_allclose(eigvals, ref_eigvals, atol=1e-8)
    for q, dm, vals, vecs, ids_at_q in zip(
        qpoints, dms, eigvals, eigvecs, ids, strict=True
    ):
        np.testing.assert_allclose(dm @ vecs, vecs * vals, atol=1e-7)
        sets = _get_sets_of_ids(ids_at_q)
        _assert_sets_are_consecutive(ids_at_q, sets)
        modes = _get_modes(phonon, q)
        assert sorted(len(s) for s in sets) == sorted(
            len(s) for s in modes.degenerate_sets
        ), f"q={q}"
        overlaps = np.abs(modes.eigenvectors.conj().T @ vecs) ** 2
        for band_set in sets:
            weights = np.array(
                [
                    overlaps[np.ix_(expected_set, band_set)].sum()
                    for expected_set in modes.degenerate_sets
                ]
            )
            inside = np.flatnonzero(weights > 1e-8)
            assert weights[inside].sum() == pytest.approx(len(band_set), abs=1e-8)
            chars = modes.characters[inside]
            assert np.abs(chars - chars[0]).max() < 1e-5, f"q={q}"


def _get_groups_of_equal_eigenvalues(vals: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) of the groups of bands of equal eigenvalue.

    Neighbouring eigenvalues closer than 1e-10 * max(max|vals|, 1) are in
    one group.

    """
    tolerance = 1e-10 * max(np.abs(vals).max(), 1.0)
    bounds = [0] + [i for i in range(1, len(vals)) if vals[i] - vals[i - 1] > tolerance]
    bounds.append(len(vals))
    return list(itertools.pairwise(bounds))


def _get_projectors_of_equal_eigenvalues(
    vals: np.ndarray, vecs: np.ndarray
) -> list[np.ndarray]:
    """Return the projectors onto groups of bands of equal eigenvalue."""
    return [
        vecs[:, start:end] @ vecs[:, start:end].conj().T
        for start, end in _get_groups_of_equal_eigenvalues(vals)
    ]


def _assert_ids_agree_up_to_ties(
    ids_at_q: np.ndarray, expected_ids_at_q: np.ndarray, vals: np.ndarray
):
    """Assert that two degenerate ids at a q-point agree up to ties.

    A set starts at the first band of each group of equal eigenvalue in
    both, and the dimensions of the sets in a group agree.  The order of
    the sets in a group depends on round-off, e.g., the 1-dim and 2-dim
    acoustic sets at Gamma of P4_1 with time reversal.  Where a group has
    one set, this is the equality of the ids.

    """
    for start, end in _get_groups_of_equal_eigenvalues(vals):
        assert ids_at_q[start] == start
        assert expected_ids_at_q[start] == start
        dims = np.unique(ids_at_q[start:end], return_counts=True)[1]
        expected_dims = np.unique(expected_ids_at_q[start:end], return_counts=True)[1]
        assert sorted(dims) == sorted(expected_dims)


@pytest.mark.parametrize("with_time_reversal", [True, False])
def test_diagonalize_dynamical_matrices_by_symmetry_rust_and_python(
    case, with_time_reversal
):
    """Test the phonors path against the Python path.

    The eigenvalues agree to round-off.  The basis inside a set and the
    order of sets whose eigenvalues agree to round-off depend on round-off,
    so the ids are compared up to that order, and the eigenvectors through
    the projectors onto the groups of bands of equal eigenvalue.

    """
    phonon, qpoints = case
    qpoints = list(qpoints) + _EXTRA_QPOINTS
    dms = _get_dynamical_matrices(phonon, qpoints)
    args = (dms, qpoints, phonon.primitive, phonon.primitive_symmetry)
    vals_py, vecs_py, ids_py = diagonalize_dynamical_matrices_by_symmetry(
        *args, with_time_reversal=with_time_reversal, lang="Python"
    )
    vals_rs, vecs_rs, ids_rs = diagonalize_dynamical_matrices_by_symmetry(
        *args, with_time_reversal=with_time_reversal, lang="Rust"
    )
    np.testing.assert_allclose(vals_rs, vals_py, atol=1e-12)
    for q, v_py, e_py, e_rs, i_py, i_rs in zip(
        qpoints, vals_py, vecs_py, vecs_rs, ids_py, ids_rs, strict=True
    ):
        _assert_ids_agree_up_to_ties(i_rs, i_py, v_py)
        for p_py, p_rs in zip(
            _get_projectors_of_equal_eigenvalues(v_py, e_py),
            _get_projectors_of_equal_eigenvalues(v_py, e_rs),
            strict=True,
        ):
            np.testing.assert_allclose(p_rs, p_py, atol=1e-8, err_msg=f"q={q}")


def test_rust_path_retries_reducible_subspaces(case, monkeypatch):
    """Test the phonors path reruns the q-points with reducible subspaces.

    With the identity as Y for RANDOM_SEED, every subspace at every
    q-point whose little group is not trivial is reducible, so phonors is
    called again with RANDOM_SEED + 1.  The order of sets of the same
    eigenvalue to round-off, such as the acoustic sets at Gamma, depends on
    Y, so the dimensions of the sets are compared in sorted order.

    """
    phonon, qpoints = case
    dms = _get_dynamical_matrices(phonon, qpoints)
    args = (dms, qpoints, phonon.primitive, phonon.primitive_symmetry)
    expected_vals, _, expected_ids = diagonalize_dynamical_matrices_by_symmetry(
        *args, lang="Rust"
    )
    seeds = []
    get_matrix = _identity_for_seeds({RANDOM_SEED})

    def get_matrix_recording_seeds(num_band, seed=RANDOM_SEED):
        seeds.append(seed)
        return get_matrix(num_band, seed)

    monkeypatch.setattr(
        "phonopy.phonon.symmetry_adapted_modes._get_random_hermitian_matrix",
        get_matrix_recording_seeds,
    )
    vals, _, ids = diagonalize_dynamical_matrices_by_symmetry(*args, lang="Rust")
    assert seeds == [RANDOM_SEED, RANDOM_SEED + 1]
    np.testing.assert_allclose(vals, expected_vals, atol=1e-10)
    for ids_at_q, expected_ids_at_q in zip(ids, expected_ids, strict=True):
        assert sorted(len(s) for s in _get_sets_of_ids(ids_at_q)) == sorted(
            len(s) for s in _get_sets_of_ids(expected_ids_at_q)
        )


def test_rust_path_with_every_seed_reducible_raises(case, monkeypatch):
    """Test RuntimeError on the phonors path when every Y gives reducible ones."""
    phonon, qpoints = case
    dms = _get_dynamical_matrices(phonon, qpoints)
    monkeypatch.setattr(
        "phonopy.phonon.symmetry_adapted_modes._get_random_hermitian_matrix",
        _identity_for_seeds(set(range(RANDOM_SEED, RANDOM_SEED + 100))),
    )
    with pytest.raises(RuntimeError, match="Irreducible subspaces were not found"):
        diagonalize_dynamical_matrices_by_symmetry(
            dms, qpoints, phonon.primitive, phonon.primitive_symmetry, lang="Rust"
        )


_NAC_Q_DIRECTIONS = [[1, 0, 0], [0, 0, 1], [1, 1, 0], [1, 2, 3]]


@pytest.fixture(params=["ph_nacl", "ph_nacl_wang", "ph_sno2"])
def ph_nac(request) -> Phonopy:
    """Return Phonopy instances with NAC by Gonze-Lee and Wang."""
    return request.getfixturevalue(request.param)


def _get_dynamical_matrices_with_nac(
    phonon: Phonopy, qpoints, nac_q_direction
) -> np.ndarray:
    assert phonon.dynamical_matrix is not None
    return get_dynamical_matrices_at_qpoints(
        phonon.dynamical_matrix,
        np.array(qpoints, dtype="double"),
        nac_q_direction=np.array(nac_q_direction, dtype="double"),
    )


@pytest.mark.parametrize("nac_q_direction", _NAC_Q_DIRECTIONS)
def test_little_group_of_nac_q_direction(ph_nac, nac_q_direction):
    """Test the little group of the q-point direction at Gamma with NAC.

    S belongs to it when d R^-1 = d, and S Theta when d R^-1 = -d, and its
    operations leave the dynamical matrix with the NAC term along d
    invariant.

    """
    data = _get_space_group_data(ph_nac.primitive, ph_nac.primitive_symmetry)
    direction = np.array(nac_q_direction, dtype="double")
    is_unitary, is_antiunitary = _get_little_group_of_nac_q_direction(
        direction, data.inverse_rotations, True
    )
    rotated = direction @ data.inverse_rotations
    np.testing.assert_array_equal(
        is_unitary, np.isclose(rotated, direction, rtol=0, atol=1e-8).all(axis=1)
    )
    np.testing.assert_array_equal(
        is_antiunitary, np.isclose(rotated, -direction, rtol=0, atol=1e-8).all(axis=1)
    )
    assert not is_unitary.all()
    operations = get_little_group_operations(
        [0, 0, 0], ph_nac.primitive, ph_nac.primitive_symmetry
    )
    assert len(operations) == 2 * len(data.rotations)
    members = np.concatenate([is_unitary, is_antiunitary])
    dm = _get_dynamical_matrices_with_nac(ph_nac, [[0, 0, 0]], nac_q_direction)[0]
    scale = np.abs(dm).max()
    deviations = np.array(
        [np.abs(op.transform_matrix(dm) - dm).max() / scale for op in operations]
    )
    assert (deviations[members] < 1e-8).all()


@pytest.mark.parametrize("lang", ["Python", "Rust"])
@pytest.mark.parametrize("nac_q_direction", _NAC_Q_DIRECTIONS)
def test_diagonalize_dynamical_matrices_by_symmetry_with_nac_q_direction(
    ph_nac, nac_q_direction, lang
):
    """Test diagonalize_dynamical_matrices_by_symmetry with nac_q_direction.

    At Gamma, the eigenvalues are those of the dynamical matrix with the NAC
    term along the direction, which the operations outside the little group
    of the direction would average over directions, and the eigenvalues of
    each set agree.
    At the other q-point, the ids are those without nac_q_direction.

    """
    qpoints = [[0, 0, 0], [0, 0, 0.5]]
    dms = _get_dynamical_matrices_with_nac(ph_nac, qpoints, nac_q_direction)
    args = (dms, qpoints, ph_nac.primitive, ph_nac.primitive_symmetry)
    vals, vecs, ids = diagonalize_dynamical_matrices_by_symmetry(
        *args, nac_q_direction=nac_q_direction, lang=lang
    )
    scale = np.abs(vals).max()
    np.testing.assert_allclose(vals, np.linalg.eigvalsh(dms), atol=1e-8 * scale)
    for dm, vals_at_q, vecs_at_q, ids_at_q in zip(dms, vals, vecs, ids, strict=True):
        np.testing.assert_allclose(
            dm @ vecs_at_q, vecs_at_q * vals_at_q, atol=1e-7 * scale
        )
        sets = _get_sets_of_ids(ids_at_q)
        _assert_sets_are_consecutive(ids_at_q, sets)
        for band_set in sets:
            assert np.ptp(vals_at_q[band_set]) < 1e-8 * scale
    _, _, ids_without_direction = diagonalize_dynamical_matrices_by_symmetry(
        *args, lang=lang
    )
    np.testing.assert_array_equal(ids[1], ids_without_direction[1])


@pytest.mark.parametrize("with_time_reversal", [True, False])
def test_get_little_groups_of_qpoints_rust_and_python(case, with_time_reversal):
    """Test phonors.get_little_groups_of_qpoints against the NumPy path.

    The q-points are those of the case, the extra ones, a 6x6x6 grid, and
    the grid moved in each component by 0.5 and 2 times QPOINT_TOLERANCE
    with random signs, away from the tolerance itself where round-off could
    decide.

    """
    phonon, qpoints = case
    grid = np.array(list(itertools.product(range(6), repeat=3)), dtype="double") / 6
    rng = np.random.default_rng(0)
    signs = rng.choice([-1.0, 1.0], size=(2,) + grid.shape)
    all_qpoints = np.vstack(
        [
            qpoints,
            _EXTRA_QPOINTS,
            grid,
            grid + 0.5 * QPOINT_TOLERANCE * signs[0],
            grid + 2 * QPOINT_TOLERANCE * signs[1],
        ]
    )
    data = _get_space_group_data(phonon.primitive, phonon.primitive_symmetry)
    args = (all_qpoints, data.inverse_rotations, with_time_reversal)
    is_unitary_py, is_antiunitary_py = _get_little_groups_of_qpoints(
        *args, lang="Python"
    )
    is_unitary_rs, is_antiunitary_rs = _get_little_groups_of_qpoints(*args, lang="Rust")
    assert is_unitary_py.sum(axis=1).max() > 1
    assert (~is_unitary_py).any()
    np.testing.assert_array_equal(is_unitary_rs, is_unitary_py)
    np.testing.assert_array_equal(is_antiunitary_rs, is_antiunitary_py)


@pytest.mark.parametrize("nac_q_direction", [None, [1.0, 0.0, 0.0]])
def test_get_phonons_at_qpoints_by_symmetry(ph_nacl: Phonopy, nac_q_direction):
    """Test get_phonons_at_qpoints_by_symmetry.

    The frequencies agree with get_phonons_at_qpoints, and the eigenvectors
    and ids are those of diagonalize_dynamical_matrices_by_symmetry.

    """
    qpoints = np.array(
        [[0, 0, 0], [0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [0.2, 0.3, 0.0]], dtype="double"
    )
    direction = None if nac_q_direction is None else np.array(nac_q_direction)
    dm = ph_nacl.dynamical_matrix
    factor = ph_nacl.unit_conversion_factor
    freqs, vecs, ids = get_phonons_at_qpoints_by_symmetry(
        dm, qpoints, factor, ph_nacl.primitive_symmetry, nac_q_direction=direction
    )
    freqs_ref, _ = get_phonons_at_qpoints(
        dm, qpoints, factor, nac_q_direction=direction, with_eigenvectors=False
    )
    np.testing.assert_allclose(freqs, freqs_ref, atol=1e-6)
    dms = get_dynamical_matrices_at_qpoints(dm, qpoints, nac_q_direction=direction)
    _, vecs_ref, ids_ref = diagonalize_dynamical_matrices_by_symmetry(
        dms,
        qpoints,
        ph_nacl.primitive,
        ph_nacl.primitive_symmetry,
        nac_q_direction=direction,
    )
    np.testing.assert_array_equal(ids, ids_ref)
    np.testing.assert_array_equal(vecs, vecs_ref)


@pytest.mark.parametrize("lang", ["Python", "Rust"])
def test_diagonalize_dynamical_matrices_by_symmetry_nac_q_direction_at_G(
    ph_nacl: Phonopy, lang
):
    """Test that q = G is treated as Gamma with nac_q_direction.

    With the direction, D at q = G has the NAC term along it, so that the LO
    mode is split from the TO modes as at Gamma.  Only the optical modes are
    compared, with a loose tolerance: at q = G, D is not exactly symmetric
    (the acoustic modes are off by up to about 5e-2 THz and the TO modes
    by up to about 2e-4 THz), while the LO-TO splitting is about 2.8 THz.

    """
    ph = ph_nacl
    qpoints = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1], [0, -1, 1]], dtype="double")
    direction = [1, 0, 0]
    dms = get_dynamical_matrices_at_qpoints(
        ph.dynamical_matrix, qpoints, nac_q_direction=direction
    )
    vals, _, ids = diagonalize_dynamical_matrices_by_symmetry(
        dms,
        qpoints,
        ph.primitive,
        ph.primitive_symmetry,
        nac_q_direction=direction,
        lang=lang,
    )
    vals_ref = np.linalg.eigvalsh(dms)
    factor = ph.unit_conversion_factor
    np.testing.assert_allclose(
        np.sqrt(vals[:, 3:]) * factor, np.sqrt(vals_ref[:, 3:]) * factor, atol=1e-3
    )
    np.testing.assert_array_equal(ids[:, 3:], [[3, 3, 5]] * len(qpoints))


def test_get_symmetry_adapted_unavailable_reason(
    ph_nacl: Phonopy, ph_nacl_wang: Phonopy
):
    """Test the reasons that the symmetry-adapted diagonalization is not used."""
    assert (
        get_symmetry_adapted_unavailable_reason(
            ph_nacl.dynamical_matrix, ph_nacl.primitive_symmetry
        )
        is None
    )
    assert (
        get_symmetry_adapted_unavailable_reason(
            ph_nacl_wang.dynamical_matrix, ph_nacl_wang.primitive_symmetry
        )
        == "nac_wang"
    )
    ph = phonopy.load(
        data_dir.parent / "phonopy_disp_NaCl.yaml",
        force_sets_filename=data_dir.parent / "FORCE_SETS_NaCl",
        primitive_matrix="P",
        is_nac=False,
        is_compact_fc=False,
        log_level=0,
    )
    assert (
        get_symmetry_adapted_unavailable_reason(
            ph.dynamical_matrix, ph.primitive_symmetry
        )
        == "not_primitive"
    )
