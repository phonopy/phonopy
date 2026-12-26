# SPDX-License-Identifier: BSD-3-Clause
"""Tests of routines in cells.py."""

import os
import warnings
from collections.abc import Callable

import numpy as np
import pytest
import spglib
import yaml
from numpy.typing import NDArray

from phonopy import Phonopy
from phonopy.interface.phonopy_yaml import read_cell_yaml
from phonopy.structure.atoms import PhonopyAtoms, parse_cell_dict
from phonopy.structure.cells import (
    Primitive,
    ShortestPairs,
    TrimmedCell,
    apply_site_mixture,
    build_mixture_cell,
    compute_all_sg_permutations,
    compute_permutation_for_rotation,
    dense_to_sparse_svecs,
    generate_standardized_cells,
    get_angles,
    get_atom_order,
    get_cell_matrix_from_lattice,
    get_cell_parameters,
    get_primitive,
    get_primitive_matrix,
    get_standardized_cell,
    get_supercell,
    guess_primitive_matrix,
    isclose,
    sparse_to_dense_svecs,
)

data_dir = os.path.dirname(os.path.abspath(__file__))
primitive_matrix_nacl = [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]

multi_nacl_ref = [
    1,
    1,
    2,
    1,
    2,
    1,
    4,
    1,
    2,
    1,
    4,
    1,
    4,
    1,
    8,
    1,
    1,
    1,
    2,
    1,
    1,
    2,
    2,
    2,
    1,
    2,
    2,
    2,
    1,
    4,
    2,
    4,
    1,
    1,
    1,
    2,
    2,
    1,
    2,
    2,
    1,
    2,
    1,
    4,
    2,
    2,
    2,
    4,
    1,
    1,
    1,
    2,
    1,
    2,
    1,
    4,
    2,
    1,
    2,
    2,
    2,
    2,
    2,
    4,
    1,
    1,
    1,
    2,
    1,
    2,
    1,
    4,
    1,
    2,
    1,
    4,
    1,
    4,
    1,
    8,
    1,
    1,
    1,
    2,
    2,
    1,
    2,
    2,
    2,
    1,
    2,
    2,
    4,
    1,
    4,
    2,
    1,
    1,
    2,
    1,
    1,
    2,
    2,
    2,
    2,
    1,
    4,
    1,
    2,
    2,
    4,
    2,
    1,
    1,
    2,
    1,
    2,
    1,
    4,
    1,
    1,
    2,
    2,
    2,
    2,
    2,
    4,
    2,
]
svecs_nacl_ref10 = [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]
svecs_nacl_ref30 = [
    [-0.5, -0.5, 0.0],
    [-0.5, 0.5, 0.0],
    [0.5, -0.5, 0.0],
    [0.5, 0.5, 0.0],
]


def test_compute_permutation_sno2(ph_sno2: Phonopy):
    """Test of compute_permutation by SnO2."""
    _test_compute_permutation(ph_sno2)


def test_compute_permutation_tio2(ph_tio2: Phonopy):
    """Test of compute_permutation by TiO2."""
    _test_compute_permutation(ph_tio2)


def test_compute_permutation_nacl(ph_nacl: Phonopy):
    """Test of compute_permutation by NaCl."""
    _test_compute_permutation(ph_nacl)


def _test_compute_permutation(ph: Phonopy):
    symmetry = ph.primitive_symmetry
    ppos = ph.primitive.scaled_positions
    plat = ph.primitive.cell.T
    symprec = symmetry.tolerance
    rots = symmetry.symmetry_operations["rotations"]
    trans = symmetry.symmetry_operations["translations"]
    perms = compute_all_sg_permutations(ppos, rots, trans, plat, symprec, None)
    for i, (r, t) in enumerate(zip(rots, trans, strict=True)):
        ppos_rot = np.dot(ppos, r.T) + t
        perm = compute_permutation_for_rotation(ppos, ppos_rot, plat, symprec, None)
        np.testing.assert_array_equal(perms[i], perm)
        diff = ppos[perm] - ppos_rot
        diff -= np.rint(diff)
        assert ((np.dot(diff, plat) ** 2).sum(axis=1) < symprec).all()


def _get_supercell_operations(ph: Phonopy, positions: NDArray | None = None) -> dict:
    """Return the arguments of compute_all_sg_permutations for the supercell."""
    operations = ph.symmetry.symmetry_operations
    return {
        "positions": ph.supercell.scaled_positions if positions is None else positions,
        "rotations": operations["rotations"],
        "translations": operations["translations"],
        "lattice": ph.supercell.cell.T,
        "symprec": ph.symmetry.tolerance,
        "types": ph.supercell.numbers,
    }


def _match_each_operation(
    positions: NDArray,
    rotations: NDArray,
    translations: NDArray,
    lattice: NDArray,
    symprec: float,
    types: NDArray,
) -> NDArray:
    """Return permutations by matching atoms for each operation."""
    perms = []
    for r, t in zip(rotations, translations, strict=True):
        perms.append(
            compute_permutation_for_rotation(
                positions, positions @ r.T + t, lattice, symprec, types
            )
        )
    return np.array(perms)


def _get_distorted_positions(ph: Phonopy, distance: float) -> NDArray:
    """Return positions with every atom displaced in a random direction."""
    directions = np.random.default_rng(0).normal(size=(len(ph.supercell), 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    shifts = distance * directions @ np.linalg.inv(ph.supercell.cell)
    return ph.supercell.scaled_positions + shifts


@pytest.mark.parametrize("ph_name", ["ph_nacl", "ph_sno2", "ph_tipn3"])
def test_compute_all_sg_permutations_supercell(
    ph_name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """Permutations must be those of matching each operation, by fewer matchings."""
    operations = _get_supercell_operations(request.getfixturevalue(ph_name))
    reference = _match_each_operation(**operations)

    n_matchings = 0

    def count(*args, **kwargs):
        nonlocal n_matchings
        n_matchings += 1
        return compute_permutation_for_rotation(*args, **kwargs)

    monkeypatch.setattr(
        "phonopy.structure.cells.compute_permutation_for_rotation", count
    )
    np.testing.assert_array_equal(compute_all_sg_permutations(**operations), reference)
    assert 0 < n_matchings < len(reference) / 2


def test_compute_all_sg_permutations_colocated_atoms(ph_nacl: Phonopy):
    """Atoms of different types at the same positions must not be mixed.

    Every atom of NaCl is doubled by an atom of another type at its position.

    """
    n_atom = len(ph_nacl.supercell)
    numbers = ph_nacl.supercell.numbers
    types = np.concatenate([numbers, numbers + 100])
    operations = _get_supercell_operations(
        ph_nacl, positions=np.tile(ph_nacl.supercell.scaled_positions, (2, 1))
    )
    operations["types"] = types
    perms = compute_all_sg_permutations(**operations)
    np.testing.assert_array_equal(types[perms], np.tile(types, (len(perms), 1)))
    np.testing.assert_array_equal(perms[:, :n_atom] + n_atom, perms[:, n_atom:])
    np.testing.assert_array_equal(perms, _match_each_operation(**operations))


@pytest.mark.parametrize("distance_per_symprec, warned", [(0.4, False), (0.9, True)])
def test_compute_all_sg_permutations_distorted_supercell(
    ph_nacl: Phonopy, distance_per_symprec: float, warned: bool
):
    """Distortion must be treated as in matching each operation.

    With the larger distortion, some atoms are not within symprec. Matching
    then warns, and composing the permutation must not hide it.

    """
    distance = distance_per_symprec * ph_nacl.symmetry.tolerance
    operations = _get_supercell_operations(
        ph_nacl, positions=_get_distorted_positions(ph_nacl, distance)
    )
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        reference = _match_each_operation(**operations)
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        perms = compute_all_sg_permutations(**operations)
    np.testing.assert_array_equal(perms, reference)
    np.testing.assert_array_equal(perms, ph_nacl.symmetry.atomic_permutations)
    assert bool(expected) is warned
    assert [str(w.message) for w in found] == [str(w.message) for w in expected]


def test_compute_all_sg_permutations_not_symmetry_operation(ph_nacl: Phonopy):
    """An operation that does not map the crystal onto itself must be refused.

    The translation of the last operation is wrong by less than the rounding
    of the pure translations, but by more than symprec in distance.

    """
    operations = _get_supercell_operations(ph_nacl)
    translations = operations["translations"].copy()
    translations[-1, 0] += 4e-6
    operations["translations"] = translations
    with pytest.raises(ValueError):
        compute_all_sg_permutations(**operations)


@pytest.mark.parametrize("nosnf", [True, False])
def test_get_supercell_convcell_sio2(
    convcell_sio2: PhonopyAtoms, nosnf, helper_methods
):
    """Test of get_supercell with/without SNF by SiO2."""
    _test_get_supercell_convcell_sio2(convcell_sio2, helper_methods, is_old_style=nosnf)


@pytest.mark.parametrize("nosnf", [True, False])
def test_get_supercell_primcell_si(
    primcell_si: PhonopyAtoms, nosnf, helper_methods: Callable
):
    """Test of get_supercell with/without SNF by Si."""
    _test_get_supercell_primcell_si(primcell_si, helper_methods, is_old_style=nosnf)


def test_get_supercell_nacl_snf(
    nacl_unitcell_order1: PhonopyAtoms, helper_methods: Callable
):
    """Test of get_supercell using SNF by NaCl."""
    cell = nacl_unitcell_order1
    smat = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    scell = get_supercell(cell, smat, is_old_style=True)
    scell_snf = get_supercell(cell, smat, is_old_style=False)
    helper_methods.compare_cells(scell, scell_snf)


@pytest.mark.parametrize("is_ncl", [False, True])
def test_get_supercell_Cr_with_magmoms(
    convcell_cr: PhonopyAtoms, is_ncl: bool, helper_methods: Callable
):
    """Test of get_supercell using SNF by Cr with magnetic moments."""
    if is_ncl:
        convcell_cr.magnetic_moments = [[0, 0, 1], [0, 0, -1]]
        ref_magmoms = [[0, 0, 1]] * 4 + [[0, 0, -1]] * 4
    else:
        convcell_cr.magnetic_moments = [1, -1]
        ref_magmoms = [1.0] * 4 + [-1.0] * 4

    smat = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    scell = get_supercell(convcell_cr, smat, is_old_style=True)

    np.testing.assert_allclose(
        scell.magnetic_moments,
        ref_magmoms,
        atol=1e-8,
    )
    scell_snf = get_supercell(convcell_cr, smat, is_old_style=False)
    helper_methods.compare_cells(scell, scell_snf)
    convcell_cr.magnetic_moments = None


def _test_get_supercell_convcell_sio2(
    convcell_sio2: PhonopyAtoms, helper_methods, is_old_style=True
):
    smat = np.diag([1, 2, 3])
    fname = "SiO2-123.yaml"
    scell = get_supercell(convcell_sio2, smat, is_old_style=is_old_style)
    cell_ref = read_cell_yaml(os.path.join(data_dir, fname))
    if is_old_style is True:
        helper_methods.compare_cells_with_order(scell, cell_ref)
    else:
        helper_methods.compare_cells(scell, cell_ref)


def _test_get_supercell_primcell_si(
    primcell_si: PhonopyAtoms, helper_methods, is_old_style=True
):
    smat = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
    fname = "Si-conv.yaml"
    scell = get_supercell(primcell_si, smat, is_old_style=is_old_style)
    cell_ref = read_cell_yaml(os.path.join(data_dir, fname))
    if is_old_style is True:
        helper_methods.compare_cells_with_order(scell, cell_ref)
    else:
        helper_methods.compare_cells(scell, cell_ref)


def test_get_primitive_convcell_nacl(
    nacl_unitcell_order1: PhonopyAtoms, primcell_nacl: PhonopyAtoms, helper_methods
):
    """Test get_primitive by NaCl."""
    pcell = get_primitive(nacl_unitcell_order1, primitive_matrix=primitive_matrix_nacl)
    helper_methods.compare_cells_with_order(pcell, primcell_nacl)


def test_get_primitive_convcell_nacl_with_cetring_symbol(
    nacl_unitcell_order1: PhonopyAtoms, primcell_nacl: PhonopyAtoms, helper_methods
):
    """Test get_primitive by NaCl."""
    pcell = get_primitive(nacl_unitcell_order1, primitive_matrix="F")
    helper_methods.compare_cells_with_order(pcell, primcell_nacl)


@pytest.mark.parametrize("is_ncl", [False, True])
def test_get_primitive_convcell_Cr_with_magmoms(
    convcell_cr: PhonopyAtoms, is_ncl: bool, helper_methods: Callable
):
    """Test get_primitive by Cr with magmoms."""
    if is_ncl:
        convcell_cr.magnetic_moments = [[0, 0, 1], [0, 0, -1]]
    else:
        convcell_cr.magnetic_moments = [1, -1]
    smat = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    scell = get_supercell(convcell_cr, smat, is_old_style=True)
    pmat = np.linalg.inv(smat)
    pcell = get_primitive(scell, primitive_matrix=pmat)
    helper_methods.compare_cells(convcell_cr, pcell)
    convcell_cr.magnetic_moments = None


def test_guess_primitive_matrix_Cr_type_iv(convcell_cr: PhonopyAtoms):
    """AFM bcc Cr is Type-IV; XSG primitive matrix is returned with warning."""
    convcell_cr.magnetic_moments = [1, -1]
    try:
        with pytest.warns(UserWarning, match="magnetic"):
            pmat = guess_primitive_matrix(convcell_cr)
    finally:
        convcell_cr.magnetic_moments = None
    # By XSG as Pm-3m, the magnetic ordering is preserved.
    np.testing.assert_allclose(abs(np.linalg.det(pmat)), 1.0, atol=1e-8)


def test_guess_primitive_matrix_Cr_fm_no_warning(convcell_cr: PhonopyAtoms):
    """FM bcc Cr is not Type-IV; no warning is emitted."""
    convcell_cr.magnetic_moments = [1, 1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pmat = guess_primitive_matrix(convcell_cr)
    finally:
        convcell_cr.magnetic_moments = None
    np.testing.assert_allclose(abs(np.linalg.det(pmat)), 0.5, atol=1e-8)


_bcc_primitive_matrix = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])


def _get_bcc_pair(**kwargs) -> PhonopyAtoms:
    """Return a cubic cell with two Cs atoms at the bcc sites."""
    return PhonopyAtoms(
        symbols=["Cs", "Cs"],
        cell=np.eye(3) * 4.0,
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
        **kwargs,
    )


def _get_bcc_primitive(unitcell: PhonopyAtoms) -> Primitive:
    """Return the bcc primitive cell of the 2x2x2 supercell of unitcell."""
    smat = np.diag([2, 2, 2])
    supercell = get_supercell(unitcell, smat)
    return get_primitive(supercell, np.linalg.inv(smat) @ _bcc_primitive_matrix)


@pytest.mark.parametrize(
    "magnetic_moments",
    [
        [1.0, -1.0],
        [1.0, 1.0],
        [1.0, -1.0 + 1e-6],
        [[0, 0, 1.0], [0, 0, -1.0]],
    ],
)
def test_get_primitive_magnetic_moments_kept_by_translations(magnetic_moments):
    """The bcc lattice vectors keep or reverse all magnetic moments.

    For [1, -1], the lattice vector (1/2, 1/2, 1/2) of the cubic cell reverses
    every magnetic moment.  This is time reversal, so the primitive cell is
    accepted.  The third case differs from it by less than symprec.

    """
    primitive = _get_bcc_primitive(_get_bcc_pair(magnetic_moments=magnetic_moments))
    assert len(primitive) == 1


def _get_ferrimagnetic_bcc() -> tuple[PhonopyAtoms, NDArray, NDArray]:
    return (
        _get_bcc_pair(magnetic_moments=[1.0, -2.0]),
        np.diag([2, 2, 2]),
        np.diag([0.5, 0.5, 0.5]) @ _bcc_primitive_matrix,
    )


def _get_noncollinear_ferrimagnetic_bcc() -> tuple[PhonopyAtoms, NDArray, NDArray]:
    return (
        _get_bcc_pair(magnetic_moments=[[0, 0, 1.0], [0, 1.0, 0]]),
        np.diag([2, 2, 2]),
        np.diag([0.5, 0.5, 0.5]) @ _bcc_primitive_matrix,
    )


def _get_mixed_sign_bcc() -> tuple[PhonopyAtoms, NDArray, NDArray]:
    """Return a cell where (1/2, 1/2, 1/2) reverses Fe and keeps Co moments."""
    unitcell = PhonopyAtoms(
        symbols=["Fe", "Fe", "Co", "Co"],
        cell=np.eye(3) * 4.0,
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0.5]],
        magnetic_moments=[2.0, -2.0, 1.0, 1.0],
    )
    return (
        unitcell,
        np.diag([2, 2, 2]),
        np.diag([0.5, 0.5, 0.5]) @ _bcc_primitive_matrix,
    )


def _get_three_cells() -> tuple[PhonopyAtoms, NDArray, NDArray]:
    """Return magnetic moments (m, -m, -m) along three primitive cells.

    Each atom has the opposite magnetic moment of the first atom, but the
    lattice vector from the second to the third atom keeps the moment.

    """
    unitcell = PhonopyAtoms(
        symbols=["Fe"] * 3,
        cell=np.diag([3.0, 3.0, 9.0]),
        scaled_positions=[[0, 0, 0], [0, 0, 1 / 3], [0, 0, 2 / 3]],
        magnetic_moments=[1.0, -1.0, -1.0],
    )
    return unitcell, np.eye(3, dtype="int64"), np.diag([1, 1, 1 / 3])


@pytest.mark.parametrize(
    "get_cells",
    [
        _get_ferrimagnetic_bcc,
        _get_noncollinear_ferrimagnetic_bcc,
        _get_mixed_sign_bcc,
        _get_three_cells,
    ],
)
def test_get_primitive_magnetic_moments_broken_by_translation(get_cells):
    """A lattice vector of the primitive cell breaks the magnetic moments."""
    unitcell, smat, pmat = get_cells()
    supercell = get_supercell(unitcell, smat)
    with pytest.raises(ValueError, match="does not fit the magnetic moments"):
        get_primitive(supercell, pmat)


def test_get_primitive_merges_different_masses():
    """Atoms with different masses are merged into one atom of the primitive cell.

    Force constants do not depend on the masses, so the lattice vectors of the
    primitive cell are translations of the force constants also when the masses
    break them.  Band unfolding relies on this: Phonopy of a supercell with
    mass disorder and primitive_matrix="auto" gives the force constants, and
    Unfolding uses the masses of the supercell.

    """
    primitive = _get_bcc_primitive(_get_bcc_pair(masses=[100.0, 200.0]))
    assert len(primitive) == 1


def test_phonopy_primitive_matrix_breaks_magnetic_moments():
    """Phonopy raises RuntimeError caused by the ValueError of Primitive."""
    with pytest.raises(RuntimeError, match="PRIMITIVE_AXES") as excinfo:
        Phonopy(
            _get_bcc_pair(magnetic_moments=[1.0, -2.0]),
            supercell_matrix=np.diag([2, 2, 2]),
            primitive_matrix=_bcc_primitive_matrix,
        )
    assert isinstance(excinfo.value.__cause__, ValueError)


@pytest.mark.parametrize("store_dense_svecs", [True, False])
def test_get_primitive_convcell_nacl_svecs(
    nacl_unitcell_order1: PhonopyAtoms, store_dense_svecs
):
    """Test shortest vectors by NaCl."""
    pcell = get_primitive(
        nacl_unitcell_order1,
        primitive_matrix=primitive_matrix_nacl,
        store_dense_svecs=store_dense_svecs,
    )
    svecs, multi = pcell.get_smallest_vectors()
    if store_dense_svecs:
        assert svecs.shape == (54, 3)
        assert multi.shape == (8, 2, 2)
        assert np.sum(multi[:, :, 0]) == 54
        assert np.sum(multi[-1:, -1, :]) == 54
    else:
        assert svecs.shape == (8, 2, 27, 3)
        assert multi.shape == (8, 2)


def test_TrimmedCell(nacl_unitcell_order1: PhonopyAtoms, helper_methods: Callable):
    """Test TrimmedCell by NaCl."""
    pmat = [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
    smat2 = np.eye(3, dtype="int64") * 2
    pmat2 = np.dot(np.linalg.inv(smat2), pmat)
    smat3 = np.eye(3, dtype="int64") * 3
    pmat3 = np.dot(np.linalg.inv(smat3), pmat)

    cell = nacl_unitcell_order1
    scell2 = get_supercell(cell, smat2)
    scell3 = get_supercell(cell, smat3)
    n = len(scell3) // 2
    # swap first and last half of atomic order
    indices = [i + n for i in range(n)] + list(range(n))
    scell3_swap = PhonopyAtoms(
        cell=scell3.cell,
        scaled_positions=scell3.scaled_positions[indices],
        symbols=[scell3.symbols[i] for i in indices],
    )
    tcell2 = TrimmedCell(pmat2, scell2)
    tcell3 = TrimmedCell(
        pmat3, scell3_swap, positions_to_reorder=tcell2.scaled_positions
    )
    helper_methods.compare_cells_with_order(tcell2, tcell3)


def test_ShortestPairs_sparse_nacl(ph_nacl: Phonopy, helper_methods: Callable):
    """Test ShortestPairs (parse) by NaCl."""
    scell = ph_nacl.supercell
    pcell = ph_nacl.primitive
    pos = scell.scaled_positions
    spairs = ShortestPairs(scell.cell, pos, pos[pcell.p2s_map], store_dense_svecs=False)
    svecs = spairs.shortest_vectors
    multi = spairs.multiplicities
    np.testing.assert_array_equal(multi.ravel(), multi_nacl_ref)
    pos_from_svecs = svecs[:, 0, 0, :] + pos[0]
    np.testing.assert_allclose(svecs_nacl_ref10, svecs[1, 0, :2], atol=1e-8)
    np.testing.assert_allclose(svecs_nacl_ref30, svecs[3, 0, :4], atol=1e-8)
    helper_methods.compare_positions_with_order(pos_from_svecs, pos, scell.cell)


def test_ShortestPairs_dense_nacl(ph_nacl: Phonopy, helper_methods: Callable):
    """Test ShortestPairs (dense) by NaCl."""
    scell = ph_nacl.supercell
    pcell = ph_nacl.primitive
    pos = scell.scaled_positions
    spairs = ShortestPairs(scell.cell, pos, pos[pcell.p2s_map], store_dense_svecs=True)
    svecs = spairs.shortest_vectors
    multi = spairs.multiplicities
    assert multi[-1, -1, :].sum() == multi[:, :, 0].sum()
    np.testing.assert_array_equal(multi[:, :, 0].ravel(), multi_nacl_ref)
    np.testing.assert_allclose(
        svecs_nacl_ref10, svecs[multi[1, 0, 1] : multi[1, 0, :].sum()], atol=1e-8
    )
    np.testing.assert_allclose(
        svecs_nacl_ref30, svecs[multi[3, 0, 1] : multi[3, 0, :].sum()], atol=1e-8
    )
    pos_from_svecs = svecs[multi[:, 0, 1], :] + pos[0]
    helper_methods.compare_positions_with_order(pos_from_svecs, pos, scell.cell)


def test_sparse_to_dense_and_dense_to_sparse_nacl(ph_nacl: Phonopy):
    """Test for sparse_to_dense_svecs and dense_to_sparse_svecs by NaCl."""
    _test_sparse_to_dense_and_dense_to_sparse(ph_nacl.supercell, ph_nacl.primitive)


def test_sparse_to_dense_and_dense_to_sparse_tipn3(ph_tipn3: Phonopy):
    """Test for sparse_to_dense_svecs and dense_to_sparse_svecs by TiPN3."""
    _test_sparse_to_dense_and_dense_to_sparse(ph_tipn3.supercell, ph_tipn3.primitive)


def test_sparse_to_dense_and_dense_to_sparse_al2o3(convcell_al2o3: PhonopyAtoms):
    """Test for sparse_to_dense_svecs and dense_to_sparse_svecs by Al2O3."""
    smat = np.diag([3, 3, 2])
    scell = get_supercell(convcell_al2o3, smat)

    pmat = np.diag([1.0 / 3, 1.0 / 3, 1.0 / 2]) @ get_primitive_matrix("R")
    pcell = get_primitive(scell, primitive_matrix=pmat)
    _test_sparse_to_dense_and_dense_to_sparse(scell, pcell)

    pmat = np.diag([1.0 / 3, 1.0 / 3, 1.0 / 2])
    pcell = get_primitive(scell, primitive_matrix=pmat)
    _test_sparse_to_dense_and_dense_to_sparse(scell, pcell)


def _test_sparse_to_dense_and_dense_to_sparse(scell: PhonopyAtoms, pcell: Primitive):
    pos = scell.scaled_positions

    spairs = ShortestPairs(scell.cell, pos, pos[pcell.p2s_map], store_dense_svecs=False)
    svecs = spairs.shortest_vectors
    multi = spairs.multiplicities

    spairs = ShortestPairs(scell.cell, pos, pos[pcell.p2s_map], store_dense_svecs=True)
    dsvecs = spairs.shortest_vectors
    dmulti = spairs.multiplicities

    _dsvecs, _dmulti = sparse_to_dense_svecs(svecs, multi)

    np.testing.assert_array_equal(dmulti, _dmulti)
    np.testing.assert_allclose(dsvecs, _dsvecs, rtol=0, atol=1e-8)

    _ssvecs, _smulti = dense_to_sparse_svecs(dsvecs, dmulti)

    np.testing.assert_array_equal(multi, _smulti)
    np.testing.assert_allclose(svecs, _ssvecs, rtol=0, atol=1e-8)


def test_isclose(ph_nacl: Phonopy):
    """Test of isclose wit same order of atoms.."""
    scell = ph_nacl.supercell
    pcell = ph_nacl.primitive
    assert isclose(pcell, pcell)
    assert isclose(scell, scell)
    assert not isclose(scell, pcell)


# REMOVE-AT-V5
def test_isclose_with_arbitrary_order(
    nacl_unitcell_order1: PhonopyAtoms, nacl_unitcell_order2: PhonopyAtoms
):
    """Test order-insensitive comparison and the deprecated isclose flag."""
    cell1 = nacl_unitcell_order1
    cell2 = nacl_unitcell_order2
    assert not isclose(cell1, cell2)
    order = get_atom_order(cell1, cell2)
    np.testing.assert_array_equal(order, [0, 4, 1, 5, 2, 6, 3, 7])
    # The with_arbitrary_order flag is deprecated in favor of get_atom_order.
    with pytest.warns(DeprecationWarning):
        _isclose = isclose(cell1, cell2, with_arbitrary_order=True)
    assert _isclose is True


def test_get_cell_matrix_from_lattice(primcell_nacl: PhonopyAtoms):
    """Test for test_get_cell_matrix_from_lattice."""
    pcell = primcell_nacl
    lattice = get_cell_matrix_from_lattice(pcell.cell)
    np.testing.assert_allclose(
        get_angles(lattice, is_radian=False),
        get_angles(pcell.cell, is_radian=False),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        get_angles(lattice, is_radian=True),
        get_angles(pcell.cell, is_radian=True),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        get_cell_parameters(lattice), get_cell_parameters(pcell.cell), atol=1e-8
    )
    np.testing.assert_allclose(
        [
            [4.02365076, 0.0, 0.0],
            [2.01182538, 3.48458377, 0.0],
            [2.01182538, 1.16152792, 3.28529709],
        ],
        lattice,
        atol=1e-7,
    )


def test_get_supercell_with_Xn_symbol(ph_nacl: Phonopy):
    """Test of get_supercell with Xn symbol."""
    symbols = ph_nacl.unitcell.symbols
    symbols[-1] = "Cl1"
    masses = ph_nacl.unitcell.masses
    masses[-1] = 70.0
    cell = PhonopyAtoms(
        cell=ph_nacl.unitcell.cell,
        scaled_positions=ph_nacl.unitcell.scaled_positions,
        symbols=symbols,
        masses=masses,
    )
    scell = get_supercell(cell, np.diag([2, 2, 2]))
    assert scell.symbols[-8:] == ["Cl1"] * 8
    np.testing.assert_allclose(scell.masses[-8:], [70.0] * 8)


def test_get_primitive_with_Xn_symbol(ph_nacl: Phonopy):
    """Test of get_primitive with Xn symbol.

    Symbols with index breaks symmetry to make primitive cell.

    Can not make primitive cell like:
    ["Na", "Na", "Na", "Na", "Cl", "Cl", "Cl", "Cl1"] -> ["Na", "Cl"]

    """
    symbols = ph_nacl.unitcell.symbols
    symbols[-1] = "Cl1"
    masses = ph_nacl.unitcell.masses
    masses[-1] = 70.0
    cell = PhonopyAtoms(
        cell=ph_nacl.unitcell.cell,
        scaled_positions=ph_nacl.unitcell.scaled_positions,
        symbols=symbols,
        masses=masses,
    )
    with pytest.raises(RuntimeError) as e:
        get_primitive(cell, primitive_matrix="F")
    assert str(e.value).split("\n")[0] == "Cell trimming failed."


def test_guess_primitive_matrix_distinguish_symbol_index():
    """Auto primitive matrix can respect suffixed-symbol species on demand.

    By default the suffix is a calculator label: spglib sees plain Cu,
    the guessed matrix reduces to one atom, and the species-aware
    primitive construction refuses it. With
    distinguish_symbol_index=True the guessed matrix preserves the
    Cu1/Cu2 grouping (CuAu-I like ordering: 2-atom primitive cell).

    """
    a = 3.6
    cell = PhonopyAtoms(
        symbols=["Cu1", "Cu1", "Cu2", "Cu2"],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        cell=np.eye(3) * a,
    )

    pmat_default = guess_primitive_matrix(cell)
    with pytest.raises(RuntimeError) as e:
        get_primitive(cell, pmat_default)
    assert str(e.value).split("\n")[0] == "Cell trimming failed."

    pmat = guess_primitive_matrix(cell, distinguish_symbol_index=True)
    primitive = get_primitive(cell, pmat)
    assert len(primitive) == 2
    assert primitive.symbols == ["Cu1", "Cu2"]

    ph = Phonopy(
        cell,
        supercell_matrix=np.eye(3, dtype=int),
        primitive_matrix="auto",
        distinguish_symbol_index=True,
    )
    assert len(ph.primitive) == 2
    assert ph.symmetry.dataset.number == 123  # P4/mmm


def test_build_mixture_cell_GeSn():
    """Two overlapping Ge/Sn pairs collapse into two GeSn mixture sites."""
    a = 2.82173
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
        ],
        symbols=["Ge", "Ge", "Sn", "Sn"],
    )
    mixed_cell = build_mixture_cell(cell, [0.5, 0.5, 0.5, 0.5])

    assert len(mixed_cell) == 2
    assert mixed_cell.has_mixtures
    assert mixed_cell.symbols == ["GeSn", "GeSn"]
    np.testing.assert_allclose(
        mixed_cell.scaled_positions, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    )
    np.testing.assert_allclose(mixed_cell.species_ids, [0, 0])
    expected_mass = 0.5 * 72.64 + 0.5 * 118.71
    np.testing.assert_allclose(mixed_cell.masses, [expected_mass, expected_mass])


def test_build_mixture_cell_distinct_mixtures_get_suffixes():
    """When two distinct mixtures share a composite label, suffixes are added."""
    a = 4.0
    cell = PhonopyAtoms(
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ],
        symbols=["Ge", "Sn", "Ge", "Sn"],
    )
    mixed_cell = build_mixture_cell(cell, [0.5, 0.5, 0.25, 0.75])

    assert mixed_cell.has_mixtures
    assert mixed_cell.symbols == ["GeSn1", "GeSn2"]


def test_build_mixture_cell_unique_composite_no_suffix():
    """A single GeSn mixture in the cell stays unsuffixed."""
    a = 4.0
    cell = PhonopyAtoms(
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
        ],
        symbols=["Ge", "Sn", "Si"],
    )
    mixed_cell = build_mixture_cell(cell, [0.5, 0.5, 1.0])

    assert mixed_cell.symbols == ["GeSn", "Si"]


def test_build_mixture_cell_weight_sum_error():
    """Group weights must sum to 1.0."""
    a = 4.0
    cell = PhonopyAtoms(
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        symbols=["Ge", "Sn"],
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        build_mixture_cell(cell, [0.4, 0.4])


def test_build_mixture_cell_isolated_atom_weight_must_be_one():
    """A non-overlapping atom must carry weight 1.0."""
    a = 4.0
    cell = PhonopyAtoms(
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        symbols=["Ge", "Sn"],
    )
    with pytest.raises(ValueError, match="must be 1.0"):
        build_mixture_cell(cell, [1.0, 0.5])


def test_build_mixture_cell_length_mismatch():
    """Weights length must match natoms."""
    a = 4.0
    cell = PhonopyAtoms(
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        scaled_positions=[[0.0, 0.0, 0.0]],
        symbols=["Si"],
    )
    with pytest.raises(ValueError, match="must match number of atoms"):
        build_mixture_cell(cell, [1.0, 0.0])


def test_build_mixture_cell_rejects_already_mixed_cell():
    """Re-applying build_mixture_cell on a mixed cell raises."""
    a = 4.0
    cell = PhonopyAtoms(
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        symbols=["Ge", "Sn"],
    )
    mixed_cell = build_mixture_cell(cell, [0.5, 0.5])
    with pytest.raises(ValueError, match="already contains"):
        build_mixture_cell(mixed_cell, [1.0])


def test_merged_supercell_through_phonopy(ph_nacl: Phonopy):
    """A weighted unit cell is merged by Phonopy into a supercell with mixtures.

    A unit cell of merged mixed-species sites itself is not accepted.

    """
    a = 2.82173
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
        ],
        symbols=["Ge", "Ge", "Sn", "Sn"],
    )
    weighted = apply_site_mixture(cell, [0.5, 0.5, 0.5, 0.5])
    ph = Phonopy(weighted, supercell_matrix=np.diag([2, 2, 2]))
    assert ph.supercell.has_mixtures
    assert ph.primitive.has_mixtures
    assert len(ph.supercell) == 16
    with pytest.raises(ValueError, match="merged mixed-species sites"):
        Phonopy(build_mixture_cell(cell, [0.5, 0.5, 0.5, 0.5]))


def test_GeSn_mixture_force_constants_e2e():
    """End-to-end: GeSn 50/50 supercell with forces on unmerged atoms builds FC.

    Construct the canonical GeSn 50/50 zincblende cell with weighted atoms,
    generate displacements through Phonopy with the merge scheme, plug in
    synthetic forces of shape (num_supercells, n_unmerged, 3) (the shape that
    VASP would emit on the unmerged SPOSCAR), and confirm
    produce_force_constants runs end-to-end. The resulting FC has per-site
    shape, demonstrating the FC-time reduction of raw forces.

    """
    a = 2.82173
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
        ],
        symbols=["Ge", "Ge", "Sn", "Sn"],
    )
    weighted = apply_site_mixture(cell, [0.5, 0.5, 0.5, 0.5])
    ph = Phonopy(weighted, supercell_matrix=np.diag([2, 2, 2]))
    ph.generate_displacements(distance=0.01)
    n_sites = len(ph.supercell)
    assert ph.unmerged_supercell is not None
    n_expanded = len(ph.unmerged_supercell)
    assert n_expanded == 2 * n_sites

    rng = np.random.default_rng(seed=42)
    dataset = ph.dataset
    assert dataset is not None
    for entry in dataset["first_atoms"]:
        forces = rng.standard_normal((n_expanded, 3)) * 1e-3
        forces -= forces.mean(axis=0)  # zero net force
        entry["forces"] = forces

    ph.dataset = dataset
    ph.produce_force_constants()

    fc = ph.force_constants
    assert fc is not None
    assert fc.shape == (n_sites, n_sites, 3, 3)
    assert ph.dataset["first_atoms"][0]["forces"].shape == (n_expanded, 3)


def _weighted_rocksalt_cell() -> PhonopyAtoms:
    """Return an FCC cell: mixed Ge/Sn cation at origin, Te anion at body-center."""
    a = 3.0
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        symbols=["Ge", "Sn", "Te"],
    )
    return apply_site_mixture(cell, weights=[0.5, 0.5, 1.0])


def test_get_standardized_cell_weighted_preserves_symbols_and_weights():
    """Standardizing a weighted cell keeps real symbols and concentration weights."""
    vca = _weighted_rocksalt_cell()
    assert vca.has_weighted_species

    dataset = spglib.get_symmetry_dataset(vca.totuple(), symprec=1e-5)
    std = get_standardized_cell(vca, dataset)

    # Symbols are the real species (Ge/Sn/Te), not dummy/H/He from a
    # species-id-as-atomic-number misread.
    assert set(std.symbols) == {"Ge", "Sn", "Te"}
    # Weights survive the standardization multiplicity.
    weight_by_symbol = dict(zip(std.symbols, std.mixture_weights, strict=True))
    assert weight_by_symbol["Ge"] == 0.5
    assert weight_by_symbol["Sn"] == 0.5
    assert weight_by_symbol["Te"] == 1.0


def test_generate_standardized_cells_weighted_primitive_preserves_weights():
    """The derived primitive cell also keeps the concentration weights."""
    vca = _weighted_rocksalt_cell()
    dataset = spglib.get_symmetry_dataset(vca.totuple(), symprec=1e-5)

    conventional, primitive, _ = generate_standardized_cells(vca, dataset)

    assert set(conventional.symbols) == {"Ge", "Sn", "Te"}
    assert primitive.symbols == ["Ge", "Sn", "Te"]
    np.testing.assert_allclose(primitive.mixture_weights, [0.5, 0.5, 1.0])


def test_get_standardized_cell_merge_mixture_pairs_survive():
    """Merge-style mixture pairs survive standardization."""
    a = 3.0
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        symbols=["Ge", "Sn", "Te"],
    )
    mixed = build_mixture_cell(cell, [0.5, 0.5, 1.0])
    assert mixed.has_mixtures

    dataset = spglib.get_symmetry_dataset(mixed.totuple(), symprec=1e-5)
    std = get_standardized_cell(mixed, dataset)

    assert std.has_mixtures
    assert set(std.symbols) == {"GeSn", "Te"}
    gesn_site = std.species_table[int(std.species_ids[0])]
    assert gesn_site.mixture == (("Ge", 0.5), ("Sn", 0.5))


def test_get_standardized_cell_ordinary_regression():
    """A non-mixture cell reconstructs from atomic numbers (unchanged path)."""
    a = 3.0
    nacl = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        symbols=["Na", "Cl"],
    )
    dataset = spglib.get_symmetry_dataset(nacl.totuple(), symprec=1e-5)
    std = get_standardized_cell(nacl, dataset)

    assert not std.has_mixtures
    assert not std.has_weighted_species
    # Conventional Fm-3m NaCl: 4 Na + 4 Cl.
    assert sorted(std.symbols) == ["Cl"] * 4 + ["Na"] * 4
    np.testing.assert_allclose(std.cell, dataset.std_lattice)


def test_get_standardized_cell_suffixed_symbols_raise():
    """Suffixed symbols sharing an atomic number are refused, not silently lost."""
    a = 3.0
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        symbols=["Cl", "Cl1"],
    )
    assert not cell.is_site_mixture
    dataset = spglib.get_symmetry_dataset(cell.totuple(), symprec=1e-5)

    with pytest.raises(ValueError, match="suffixed symbols"):
        get_standardized_cell(cell, dataset)


def test_get_standardized_cell_magnetic_moments_preserved():
    """The magnetic-moment path is unchanged for magnetic datasets."""
    fe = PhonopyAtoms(
        cell=np.eye(3) * 2.8,
        scaled_positions=[[0.0, 0.0, 0.0]],
        symbols=["Fe"],
        magnetic_moments=[1.0],
    )
    dataset = spglib.get_magnetic_symmetry_dataset(fe.totuple(), symprec=1e-5)
    std = get_standardized_cell(fe, dataset)

    assert std.symbols == ["Fe"]
    assert std.magnetic_moments is not None
    np.testing.assert_allclose(std.magnetic_moments, dataset.std_tensors)


def test_get_standardized_cell_weighted_yaml_roundtrip():
    """Standardized weighted cell round-trips weights through a yaml dict."""
    vca = _weighted_rocksalt_cell()
    dataset = spglib.get_symmetry_dataset(vca.totuple(), symprec=1e-5)
    std = get_standardized_cell(vca, dataset)

    restored = parse_cell_dict(yaml.safe_load(str(std)))
    assert restored is not None
    assert restored.has_weighted_species
    assert restored.symbols == std.symbols
    np.testing.assert_allclose(restored.mixture_weights, std.mixture_weights)
