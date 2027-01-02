# SPDX-License-Identifier: BSD-3-Clause
"""Tests for routines in force_constants.py."""

import numpy as np
import pytest

from phonopy import Phonopy
from phonopy.harmonic.force_constants import (
    compact_fc_to_full_fc,
    cutoff_force_constants,
    get_drift_force_constants,
    get_fc_index_maps,
    rearrange_force_constants_array,
    symmetrize_compact_force_constants,
    symmetrize_force_constants,
    symmetrize_force_constants_by_space_group,
)
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import get_primitive, isclose
from phonopy.structure.symmetry import Symmetry
from phonopy.utils import similarity_transformation


def test_fc(ph_nacl: Phonopy):
    """Test of force constants calculation with fcsym by NaCl."""
    fc_1_10_ref = [
        -0.037549,
        0.000000,
        0.000000,
        0.000000,
        0.002415,
        -0.001746,
        0.000000,
        -0.001746,
        0.002415,
    ]
    fc_1_10 = ph_nacl.force_constants[1, 10]
    # print("".join(["%f, " % v for v in fc_1_10.ravel()]))
    np.testing.assert_allclose(fc_1_10.ravel(), fc_1_10_ref, atol=1e-5)


def test_fc_nofcsym(ph_nacl_nofcsym: Phonopy):
    """Test of force constants calculation without fcsym by NaCl."""
    fc_1_10_nofcsym_ref = [
        -0.005051,
        0.000000,
        0.000000,
        0.000000,
        0.094457,
        0.000000,
        0.000000,
        0.000000,
        -0.020424,
    ]

    fc_1_10 = ph_nacl_nofcsym.force_constants[1, 10]
    # print("".join(["%f, " % v for v in fc_1_10.ravel()]))
    np.testing.assert_allclose(fc_1_10.ravel(), fc_1_10_nofcsym_ref, atol=1e-5)


def test_fc_compact_fcsym(ph_nacl_compact_fcsym: Phonopy):
    """Test of force constants calculation in compact format with fcsym by NaCl."""
    fc_1_10_compact_fcsym_ref = [
        -0.004481,
        0.000000,
        0.000000,
        0.000000,
        0.095230,
        0.000000,
        0.000000,
        0.000000,
        -0.019893,
    ]

    fc_1_10 = ph_nacl_compact_fcsym.force_constants[1, 10]
    # print("".join(["%f, " % v for v in fc_1_10.ravel()]))
    np.testing.assert_allclose(fc_1_10.ravel(), fc_1_10_compact_fcsym_ref, atol=1e-5)


def test_fc_compact_symfc(ph_nacl_rd_symfc: Phonopy):
    """Test of force constants calculation in compact format using symfc by NaCl."""
    fc_1_10_compact_symfc_ref = [
        -6.777705e-03,
        0,
        0,
        0,
        9.591639e-02,
        0,
        0,
        0,
        -2.087195e-02,
    ]
    fc_1_10 = ph_nacl_rd_symfc.force_constants[1, 10]
    # print("".join(["%f, " % v for v in fc_1_10.ravel()]))
    np.testing.assert_allclose(fc_1_10.ravel(), fc_1_10_compact_symfc_ref, atol=1e-5)


@pytest.mark.parametrize("is_compact", [False, True])
def test_fc_cutoff_radius(ph_nacl: Phonopy, ph_nacl_compact_fcsym: Phonopy, is_compact):
    """Test the deprecated method against cutoff_force_constants by NaCl."""
    # REMOVE-AT-V5: test_fc_cutoff_radius_svecs tests cutoff_force_constants.
    if is_compact:
        ph = ph_nacl_compact_fcsym
    else:
        ph = ph_nacl

    # Need restore fc because fc are overwritten.
    fc_orig = ph.force_constants.copy()
    with pytest.warns(DeprecationWarning, match="cutoff_force_constants"):
        ph.set_force_constants_zero_with_radius(4.0)
    fc_cutoff = ph.force_constants
    ph.force_constants = fc_orig

    fc_ref = fc_orig.copy()
    cutoff_force_constants(fc_ref, ph.supercell, ph.primitive, 4.0)
    np.testing.assert_array_equal(fc_cutoff, fc_ref)
    changed = np.abs(fc_orig - fc_cutoff) > 1e-8
    if is_compact:
        assert np.sum(changed) == 534
    else:
        assert np.sum(changed) == 17088


@pytest.mark.parametrize(
    "is_compact,store_dense_svecs",
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_fc_cutoff_radius_svecs(
    ph_nacl: Phonopy, ph_nacl_compact_fcsym: Phonopy, is_compact, store_dense_svecs
):
    """Test of cutoff radius with dense-svecs format by NaCl."""
    if is_compact:
        ph = ph_nacl_compact_fcsym
    else:
        ph = ph_nacl

    fc = ph.force_constants.copy()
    primitive_matrix = np.dot(np.linalg.inv(ph.supercell_matrix), ph.primitive_matrix)
    primitive = get_primitive(
        ph.supercell, primitive_matrix, store_dense_svecs=store_dense_svecs
    )

    cutoff_force_constants(fc, ph.supercell, primitive, 4.0)
    changed = np.abs(ph.force_constants - fc) > 1e-8

    if is_compact:
        assert np.sum(changed) == 534
    else:
        assert np.sum(changed) == 17088


def test_rearrange_force_constants_array(
    nacl_unitcell_order1: PhonopyAtoms,
    nacl_unitcell_order2: PhonopyAtoms,
    ph_nacl: Phonopy,
):
    """Test of rearrange_force_constants_array."""
    ph1 = ph_nacl
    assert isclose(nacl_unitcell_order1, ph1.unitcell)
    fc = ph1.force_constants
    assert fc.shape[0] == fc.shape[1]
    ph2 = Phonopy(
        nacl_unitcell_order2,
        supercell_matrix=[2, 2, 2],
        primitive_matrix="F",
    )
    re_fc, indices = rearrange_force_constants_array(fc, ph1.supercell, ph2.supercell)
    ph1.run_qpoints([[0.5, 0.5, 0.5]])
    assert ph1.qpoints is not None
    freq1 = ph1.qpoints.frequencies
    ph2.force_constants = re_fc
    ph2.run_qpoints([[0.5, 0.5, 0.5]])
    assert ph2.qpoints is not None
    freq2 = ph2.qpoints.frequencies
    np.testing.assert_allclose(fc[indices[3], indices[3]], re_fc[3, 3])
    np.testing.assert_allclose(freq1, freq2)


def test_symmetrize_force_constants_by_space_group(
    nacl_unitcell_order1: PhonopyAtoms,
):
    """Test symmetrize_force_constants_by_space_group against direct sum.

    The result is compared with the average of R Phi R^T over all
    operations, each operation computed on its own. The force constants
    are random numbers so that symmetrization changes them. In the
    conventional unit cell of NaCl, each rotation appears in four
    operations that differ in translation.

    """
    lattice = nacl_unitcell_order1.cell
    symmetry = Symmetry(nacl_unitcell_order1)
    num_atoms = len(nacl_unitcell_order1)
    rng = np.random.default_rng(seed=7)
    fc = rng.normal(size=(num_atoms, num_atoms, 3, 3))

    fc_ref = np.zeros_like(fc)
    rotations = symmetry.symmetry_operations["rotations"]
    for r, perm in zip(rotations, symmetry.atomic_permutations, strict=True):
        r_cart = similarity_transformation(lattice.T, r)
        fc_ref[np.ix_(perm, perm)] += r_cart @ fc @ r_cart.T
    fc_ref /= len(rotations)
    assert not np.allclose(fc_ref, fc, atol=1e-1)

    fc_sym = fc.copy()
    symmetrize_force_constants_by_space_group(fc_sym, lattice, symmetry)
    np.testing.assert_allclose(fc_sym, fc_ref, rtol=0, atol=1e-12)


def test_symmetrize_compact_force_constants_by_space_group(
    ph_nacl_compact_fcsym: Phonopy,
):
    """Test that compact and full force constants are symmetrized equally.

    Random numbers are added to the force constants so that symmetrization
    changes them.

    """
    ph = ph_nacl_compact_fcsym.replicate()
    primitive = ph.primitive
    rng = np.random.default_rng(seed=7)
    fc = ph_nacl_compact_fcsym.force_constants.copy()
    fc += rng.normal(scale=1e-2, size=fc.shape)

    full_fc = compact_fc_to_full_fc(primitive, fc)
    symmetrize_force_constants_by_space_group(full_fc, ph.supercell.cell, ph.symmetry)

    ph.force_constants = fc
    ph.symmetrize_force_constants_by_space_group(show_drift=False)
    assert ph.force_constants.shape == fc.shape
    assert not np.allclose(ph.force_constants, fc, rtol=0, atol=1e-3)
    np.testing.assert_allclose(
        compact_fc_to_full_fc(primitive, ph.force_constants),
        full_fc,
        rtol=0,
        atol=1e-12,
    )


def test_symmetrize_compact_force_constants_by_space_group_without_primitive(
    ph_nacl_compact_fcsym: Phonopy,
):
    """Test that compact force constants without primitive cell are an error."""
    ph = ph_nacl_compact_fcsym
    with pytest.raises(RuntimeError, match="Primitive cell is necessary"):
        symmetrize_force_constants_by_space_group(
            ph.force_constants.copy(), ph.supercell.cell, ph.symmetry
        )


@pytest.mark.parametrize("level", [1, 2])
def test_symmetrize_force_constants_with_compact_fc(
    ph_nacl_compact_fcsym: Phonopy, level: int
):
    """Test that compact force constants are passed to the compact routine.

    Random numbers are added to the force constants so that symmetrization
    changes them and the result depends on level.

    """
    primitive = ph_nacl_compact_fcsym.primitive
    rng = np.random.default_rng(seed=7)
    fc = ph_nacl_compact_fcsym.force_constants.copy()
    fc += rng.normal(scale=1e-2, size=fc.shape)

    fc_ref = fc.copy()
    symmetrize_compact_force_constants(fc_ref, primitive, level=level)
    assert not np.allclose(fc_ref, fc, rtol=0, atol=1e-3)

    symmetrize_force_constants(fc, level=level, primitive=primitive)
    np.testing.assert_array_equal(fc, fc_ref)


@pytest.mark.parametrize("dim", [2, 3])
def test_symmetrize_compact_force_constants_matches_full(dim: int):
    """Test that compact and full force constants are symmetrized equally.

    In the 2x1x1 supercell, the two atoms of the same element are half a lattice
    vector of the supercell apart. Their block of compact force constants is its
    own counterpart in the transpose. The 3x1x1 supercell has no such atoms.
    Random force constants are used, because this block is already symmetric in
    crystals of high symmetry such as NaCl.

    """
    cell = PhonopyAtoms(
        symbols=["Na", "Cl"],
        cell=[[3.9, 0.1, 0], [0.3, 4.1, 0.2], [0.1, 0.5, 4.4]],
        scaled_positions=[[0, 0, 0], [0.47, 0.52, 0.55]],
    )
    primitive = Phonopy(cell, [dim, 1, 1], primitive_matrix=np.eye(3)).primitive
    rng = np.random.default_rng(seed=7)
    fc = rng.normal(size=(len(cell), len(cell) * dim, 3, 3))
    full_fc = compact_fc_to_full_fc(primitive, fc)

    drift = get_drift_force_constants(fc, primitive=primitive)
    full_drift = get_drift_force_constants(full_fc)
    assert np.abs(full_drift[:2]).min() > 0.1
    np.testing.assert_allclose(drift[:2], full_drift[:2], rtol=0, atol=1e-12)

    symmetrize_compact_force_constants(fc, primitive)
    symmetrize_force_constants(full_fc)
    np.testing.assert_allclose(fc.sum(axis=1), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        compact_fc_to_full_fc(primitive, fc), full_fc, rtol=0, atol=1e-12
    )


def test_symmetrize_force_constants_with_compact_fc_without_primitive(
    ph_nacl_compact_fcsym: Phonopy,
):
    """Test that compact force constants without primitive cell are an error."""
    with pytest.raises(RuntimeError, match="Primitive cell is necessary"):
        symmetrize_force_constants(ph_nacl_compact_fcsym.force_constants.copy())


def test_force_constants_setter_stores_copy(ph_nacl: Phonopy):
    """Test that the setter stores a C-contiguous copy in double precision."""
    ph = ph_nacl.replicate()
    fc = np.array(ph_nacl.force_constants, dtype="float32", order="F")
    ph.force_constants = fc
    assert ph.force_constants.dtype == np.dtype("double")
    assert ph.force_constants.flags.c_contiguous
    np.testing.assert_array_equal(ph.force_constants, fc)

    fc = ph_nacl.force_constants.copy()
    ph.force_constants = fc
    assert not np.shares_memory(ph.force_constants, fc)


def test_get_fc_index_maps(ph_nacl_compact_fcsym: Phonopy):
    """Test that the maps read the same elements from full and compact fc."""
    primitive = ph_nacl_compact_fcsym.primitive
    compact_fc = ph_nacl_compact_fcsym.force_constants
    full_fc = compact_fc_to_full_fc(primitive, compact_fc)
    s2p_ref = np.array([primitive.p2p_map[i] for i in primitive.s2p_map])

    for fc in (full_fc, compact_fc):
        fc_p2s, fc_s2p = get_fc_index_maps(fc, primitive)
        np.testing.assert_array_equal(fc[fc_p2s], compact_fc)
        for j in range(len(primitive)):
            np.testing.assert_array_equal(fc_s2p == fc_p2s[j], s2p_ref == j)
