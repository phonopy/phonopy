# SPDX-License-Identifier: BSD-3-Clause
"""Tests for VelocityMatrix."""

import numpy as np
import pytest
from numpy.typing import NDArray

from phonopy import Phonopy
from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix
from phonopy.harmonic.dynamical_matrix import get_phonons_at_qpoints
from phonopy.phonon.degeneracy import degenerate_sets
from phonopy.phonon.grid import BZGrid
from phonopy.phonon.group_velocity import GroupVelocity
from phonopy.phonon.velocity_matrix import VelocityMatrix
from phonopy.physical_units import get_physical_units


def _rotate_degenerate_set(
    eigvecs: NDArray[np.cdouble], bands: list[int]
) -> tuple[NDArray[np.cdouble], NDArray[np.cdouble]]:
    """Return eigenvectors rotated in a set of degenerate bands.

    The set must have two bands.  The unitary matrix is block-diagonal, with
    a fixed 2x2 unitary block at the bands of the set.

    """
    block = np.array([[0.6, 0.8j], [0.8j, 0.6]], dtype="cdouble")
    unitary = np.eye(len(eigvecs), dtype="cdouble")
    unitary[np.ix_(bands, bands)] = block
    return eigvecs @ unitary, unitary


def test_velocity_matrices_with_given_eigenvectors(ph_si: Phonopy):
    """Test velocity matrices computed from eigenvectors given to run.

    With the eigenvectors of numpy.linalg.eigh, the velocity matrix agrees
    with the reference element by element.  With eigenvectors rotated by a
    unitary matrix U in a set of degenerate transverse bands on Gamma-L, it
    is U^H V U, which differs from V, as the test asserts.

    """
    assert ph_si.dynamical_matrix is not None
    q_point = [0.1, 0.1, 0.1]
    vm_ref, freqs = _get_reference_velocity_matrix(ph_si, q_point)
    dynmat = ph_si.dynamical_matrix
    dynmat.run(q_point)
    assert dynmat.dynamical_matrix is not None
    _, eigvecs = np.linalg.eigh(dynmat.dynamical_matrix)
    sets = degenerate_sets(freqs)
    bands = next(s for s in sets if len(s) == 2 and freqs[s[0]] > 1)
    rot_eigvecs, unitary = _rotate_degenerate_set(eigvecs, bands)

    velocity = VelocityMatrix(dynmat)
    velocity.run(
        [q_point, q_point],
        frequencies=np.array([freqs, freqs]),
        eigenvectors=np.array([eigvecs, rot_eigvecs]),
    )
    assert velocity.velocity_matrices is not None
    vm, vm_rot = velocity.velocity_matrices
    np.testing.assert_allclose(vm, vm_ref, rtol=0, atol=1e-8)
    expected = unitary.T.conj() @ vm_ref @ unitary
    assert not np.allclose(vm_rot, vm_ref, atol=1e-2)
    np.testing.assert_allclose(vm_rot, expected, rtol=0, atol=1e-8)


def test_velocity_matrices_without_lifting(ph_si: Phonopy):
    """Test that run does not rotate the eigenvectors of the eigensolver.

    The velocity matrix of run without eigenvectors agrees with that of the
    eigenvectors of the same eigensolver given to run.  On Gamma-L, the
    deprecated lifting along a direction changes it, as the test asserts.

    """
    assert ph_si.dynamical_matrix is not None
    q_points = np.array([[0.1, 0.1, 0.1]])
    velocity = VelocityMatrix(ph_si.dynamical_matrix)
    freqs, eigvecs = get_phonons_at_qpoints(
        ph_si.dynamical_matrix, q_points, get_physical_units().DefaultToTHz
    )
    velocity.run(q_points)
    assert velocity.velocity_matrices is not None
    vm = velocity.velocity_matrices.copy()
    velocity.run(q_points, frequencies=freqs, eigenvectors=eigvecs)
    np.testing.assert_allclose(velocity.velocity_matrices, vm, rtol=0, atol=1e-12)

    # REMOVE-AT-V5: degeneracy_lifting_direction is removed.
    with pytest.warns(DeprecationWarning, match="degeneracy_lifting_direction"):
        velocity.run(q_points, degeneracy_lifting_direction=[1, 0, 0])
    assert not np.allclose(velocity.velocity_matrices, vm, atol=1e-2)


def test_velocity_matrices_given_eigenvectors_errors(ph_si: Phonopy):
    """Test errors of frequencies and eigenvectors given to run."""
    assert ph_si.dynamical_matrix is not None
    velocity = VelocityMatrix(ph_si.dynamical_matrix)
    q_points = np.array([[0.1, 0.1, 0.1]])
    freqs, eigvecs = get_phonons_at_qpoints(
        ph_si.dynamical_matrix, q_points, get_physical_units().DefaultToTHz
    )
    with pytest.raises(ValueError, match="given together"):
        velocity.run(q_points, frequencies=freqs)
    with pytest.raises(ValueError, match="given together"):
        velocity.run(q_points, eigenvectors=eigvecs)
    with pytest.raises(ValueError, match="Shapes"):
        velocity.run(q_points, frequencies=freqs[0], eigenvectors=eigvecs[0])
    with pytest.raises(ValueError, match="Shapes"):
        velocity.run(
            [[0, 0, 0], [0.1, 0.1, 0.1]], frequencies=freqs, eigenvectors=eigvecs
        )


def test_velocity_matrices_degeneracy_lifting_direction(ph_si: Phonopy):
    """Test the deprecated degeneracy_lifting_direction of VelocityMatrix.run.

    The q-point is on Gamma-L, where transverse bands are doubly degenerate,
    so that velocity matrices depend on the lifting direction, as the test
    asserts. ``perturbation`` is a deprecated alias.

    REMOVE-AT-V5: this test is removed.

    """
    assert ph_si.dynamical_matrix is not None
    velocity = VelocityMatrix(ph_si.dynamical_matrix)
    q_points = [[0.1, 0.1, 0.1]]

    with pytest.warns(DeprecationWarning, match="degeneracy_lifting_direction"):
        velocity.run(q_points, degeneracy_lifting_direction=[1, 0, 0])
    vm_100 = velocity.velocity_matrices
    with pytest.warns(DeprecationWarning, match="degeneracy_lifting_direction"):
        velocity.run(q_points, degeneracy_lifting_direction=[0, 1, 0])
    vm_010 = velocity.velocity_matrices
    assert vm_100 is not None and vm_010 is not None
    assert not np.allclose(vm_100, vm_010, atol=1e-2)

    with pytest.warns(DeprecationWarning, match="perturbation"):
        velocity.run(q_points, perturbation=[1, 0, 0])
    np.testing.assert_array_equal(velocity.velocity_matrices, vm_100)

    with pytest.raises(ValueError, match="cannot be given together"):
        velocity.run(
            q_points, perturbation=[1, 0, 0], degeneracy_lifting_direction=[1, 0, 0]
        )


def test_group_velocities_agree_with_group_velocity(ph_si: Phonopy):
    """Test the deprecated group velocities of VelocityMatrix by Si.

    They agree with those of GroupVelocity when the degeneracy is lifted along
    the same direction, (1, 2, 3) in Cartesian coordinates, given in reduced
    coordinates of the reciprocal lattice.  The q-points on Gamma-L and at W
    have degenerate bands whose group velocities are changed by the
    projection, as the test asserts.

    REMOVE-AT-V5: this test is removed.

    """
    assert ph_si.dynamical_matrix is not None
    bz_grid = BZGrid(
        [9, 9, 9],
        lattice=ph_si.primitive.cell,
        symmetry_dataset=ph_si.primitive_symmetry.dataset,
    )
    with pytest.warns(DeprecationWarning, match="rotations_cartesian"):
        velocity = VelocityMatrix(
            ph_si.dynamical_matrix,
            rotations_cartesian=bz_grid.rotations_cartesian,
            reciprocal_operations=bz_grid.reciprocal_operations,
        )
    group_velocity = GroupVelocity(
        ph_si.dynamical_matrix, symmetry=ph_si.primitive_symmetry
    )
    q_points = [[0.1, 0, 0], [0.5, 0.25, 0.75], [0.1, 0.2, 0.3]]
    direction = ph_si.primitive.cell @ np.array([1, 2, 3], dtype="double")

    with pytest.warns(DeprecationWarning, match="degeneracy_lifting_direction"):
        velocity.run(q_points, degeneracy_lifting_direction=direction)
    group_velocity.run(q_points)

    assert velocity.velocity_matrices is not None
    with pytest.warns(DeprecationWarning, match="group_velocities"):
        gv = velocity.group_velocities
    assert gv is not None
    assert group_velocity.group_velocities is not None
    diagonal = np.einsum("qaii->qia", velocity.velocity_matrices).real
    for i in (0, 1):
        assert not np.allclose(diagonal[i], gv[i], atol=1e-2)
    np.testing.assert_allclose(gv, group_velocity.group_velocities, atol=1e-8)


# Block sums at the H point of Zr3N4, sum_a sum_{s in I, s' in J}
# |V^a_ss'|^2, where I and J run over the nine degenerate sets of bands.
block_sums_zr3n4_H = [
    [
        10873.2519,
        5022.3255,
        515.4673,
        2444.1033,
        1484.1782,
        164.5771,
        667.4625,
        2950.4921,
        207.7963,
    ],
    [5022.3255, 0, 0, 1339.5650, 0, 0, 1841.2783, 579.4365, 151.5381],
    [515.4673, 0, 0, 2711.7525, 0, 0, 676.6531, 249.7709, 198.4930],
    [
        2444.1033,
        1339.5650,
        2711.7525,
        3391.4226,
        610.6101,
        871.4365,
        259.4689,
        2161.7734,
        2648.9102,
    ],
    [1484.1782, 0, 0, 610.6101, 0, 0, 518.6723, 9726.4503, 2270.4073],
    [164.5771, 0, 0, 871.4365, 0, 0, 3215.5155, 3101.3027, 2973.7222],
    [
        667.4625,
        1841.2783,
        676.6531,
        259.4689,
        518.6723,
        3215.5155,
        1684.2382,
        4033.1165,
        8351.5520,
    ],
    [
        2950.4921,
        579.4365,
        249.7709,
        2161.7734,
        9726.4503,
        3101.3027,
        4033.1165,
        3366.1851,
        1226.5734,
    ],
    [
        207.7963,
        151.5381,
        198.4930,
        2648.9102,
        2270.4073,
        2973.7222,
        8351.5520,
        1226.5734,
        1084.7836,
    ],
]


def _get_velocity_matrix(ph: Phonopy) -> VelocityMatrix:
    assert ph.dynamical_matrix is not None
    return VelocityMatrix(ph.dynamical_matrix)


def _get_block_sums(
    velocity_matrix: NDArray[np.cdouble], freqs: NDArray[np.double]
) -> NDArray[np.cdouble]:
    """Return sums of V^a_ss' conj(V^b_ss') over pairs of degenerate sets.

    These sums do not depend on the choice of eigenvectors in degenerate
    sets of bands, hence not on the eigensolver. The products
    V^a_ss' conj(V^b_ss') of individual elements depend on it. The sums are
    independent of the choice only as far as the frequencies in each set
    agree, because each band is scaled by its own frequency.

    Returns
    -------
    ndarray
        shape=(num_sets, num_sets, 3, 3), dtype='cdouble'

    """
    products = np.einsum("aij,bij->ijab", velocity_matrix, velocity_matrix.conj())
    sets = degenerate_sets(freqs)
    return np.array(
        [
            [products[np.ix_(set_i, set_j)].sum(axis=(0, 1)) for set_j in sets]
            for set_i in sets
        ]
    )


def _get_reference_velocity_matrix(
    ph: Phonopy, q_point: list[float], cutoff_frequency: float = 1e-4
) -> tuple[NDArray[np.cdouble], NDArray[np.double]]:
    """Return velocity matrix and frequencies by numpy.linalg.eigh.

    Degeneracy is not lifted. The eigenvectors in degenerate sets of bands
    are those returned by the eigensolver.

    """
    factor = get_physical_units().DefaultToTHz
    dynmat = ph.dynamical_matrix
    assert dynmat is not None
    dynmat.run(q_point)
    assert dynmat.dynamical_matrix is not None
    eigvals, eigvecs = np.linalg.eigh(dynmat.dynamical_matrix)
    freqs = np.sqrt(np.abs(eigvals)) * np.sign(eigvals) * factor
    ddynmat = DerivativeOfDynamicalMatrix(dynmat)
    ddynmat.run(q_point)
    assert ddynmat.d_dynamical_matrix is not None
    scale = np.zeros_like(freqs)
    mask = freqs > cutoff_frequency
    scale[mask] = 1 / np.sqrt(2 * freqs[mask])
    scaled_eigvecs = eigvecs * scale
    vm = np.array(
        [
            scaled_eigvecs.T.conj() @ dD @ scaled_eigvecs
            for dD in ddynmat.d_dynamical_matrix
        ]
    )
    vm = (vm + vm.transpose(0, 2, 1).conj()) / 2
    return vm * factor**2, freqs


@pytest.mark.parametrize(
    "fixture_name,q_point,num_sets",
    [
        ("ph_si", [0.1, 0, 0], 4),
        ("ph_si", [0.5, 0.25, 0.75], 3),
        ("ph_si", [0.1, 0.2, 0.3], 6),
        ("ph_zr3n4", [0, 0, 0], 17),
        ("ph_zr3n4", [-0.5, -0.5, 0.5], 9),
        ("ph_zr3n4", [0, 0, -0.5], 21),
        ("ph_zr3n4", [0.25, 0.25, 0.25], 14),
        ("ph_zr3n4", [0.1, 0.2, 0.3], 42),
    ],
)
def test_velocity_matrices_block_sums(
    request: pytest.FixtureRequest,
    fixture_name: str,
    q_point: list[float],
    num_sets: int,
):
    """Test velocity matrices by sums over pairs of degenerate sets of bands.

    The sums are compared with those computed from eigenvectors of
    numpy.linalg.eigh without lifting degeneracy. Velocity matrices
    themselves and the products of their elements are not compared, because
    they depend on the eigensolver. In Zr3N4, the Gamma point, the H point
    [-0.5, -0.5, 0.5] and the P point [0.25, 0.25, 0.25] have degenerate sets
    in which the products of elements were observed to depend on the
    eigensolver.

    The tolerance is determined by the numerical splitting of frequencies in
    degenerate sets. With relative splittings of about 1e-8 at the P point,
    the sums of about 1e3 were observed to differ by 1e-6.

    """
    ph: Phonopy = request.getfixturevalue(fixture_name)
    velocity = _get_velocity_matrix(ph)
    # The second q-point checks that the results are stored in the order of
    # the q-points.
    velocity.run([q_point, [0.3, 0.1, 0.2]])
    assert velocity.velocity_matrices is not None
    num_band = len(ph.primitive) * 3
    assert velocity.velocity_matrices.shape == (2, 3, num_band, num_band)

    for i, q in enumerate([q_point, [0.3, 0.1, 0.2]]):
        vm_ref, freqs = _get_reference_velocity_matrix(ph, q)
        block_sums_ref = _get_block_sums(vm_ref, freqs)
        if i == 0:
            assert len(block_sums_ref) == num_sets
        block_sums = _get_block_sums(velocity.velocity_matrices[i], freqs)
        assert np.abs(block_sums_ref).max() > 1
        np.testing.assert_allclose(block_sums, block_sums_ref, rtol=0, atol=1e-4)


def test_velocity_matrices_block_sums_zr3n4_H(ph_zr3n4: Phonopy):
    """Test block sums of velocity matrices at the H point of Zr3N4.

    See _get_block_sums. The traces over the Cartesian directions are
    compared with the reference values.

    """
    q_point = [-0.5, -0.5, 0.5]
    ph_zr3n4.run_qpoints([q_point])
    assert ph_zr3n4.qpoints is not None
    freqs = ph_zr3n4.qpoints.frequencies[0]
    assert [len(s) for s in degenerate_sets(freqs)] == [6, 4, 2, 6, 4, 2, 6, 6, 6]

    velocity = _get_velocity_matrix(ph_zr3n4)
    velocity.run([q_point])
    assert velocity.velocity_matrices is not None
    block_sums = _get_block_sums(velocity.velocity_matrices[0], freqs)
    traces = np.einsum("ijaa->ij", block_sums)
    np.testing.assert_allclose(traces.imag, 0, atol=1e-8)
    np.testing.assert_allclose(traces.real, block_sums_zr3n4_H, rtol=0, atol=1e-3)


@pytest.mark.parametrize("q_length", [None, 1e-5])
def test_velocity_matrices_many_qpoints(ph_si: Phonopy, q_length: float | None):
    """Test that VelocityMatrix.run at many q-points agrees with one by one.

    Derivatives of dynamical matrices of all q-points are computed before
    the loop over q-points. The sums of V^a_ss' conj(V^b_ss') over pairs of
    degenerate sets are compared, because they depend neither on the phases
    of eigenvectors nor on their choice in degenerate sets, see
    _get_block_sums. They differ among the q-points, as the test asserts, so
    that results stored in a wrong order are detected. The first two
    q-points have degenerate bands.

    """
    assert ph_si.dynamical_matrix is not None
    velocity = VelocityMatrix(ph_si.dynamical_matrix, q_length=q_length)
    q_points = [[0.1, 0.1, 0.1], [0.5, 0.25, 0.75], [0.1, 0.2, 0.3]]
    freqs = [_get_reference_velocity_matrix(ph_si, q)[1] for q in q_points]
    velocity.run(q_points)
    assert velocity.velocity_matrices is not None
    assert velocity.velocity_matrices.shape == (3, 3, 6, 6)
    sums_at_once = [
        _get_block_sums(vm, f)
        for vm, f in zip(velocity.velocity_matrices, freqs, strict=True)
    ]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert sums_at_once[i].shape != sums_at_once[j].shape or not np.allclose(
            sums_at_once[i], sums_at_once[j], atol=1
        )

    for i, q_point in enumerate(q_points):
        velocity.run([q_point])
        assert velocity.velocity_matrices is not None
        sums = _get_block_sums(velocity.velocity_matrices[0], freqs[i])
        np.testing.assert_allclose(sums_at_once[i], sums, rtol=0, atol=1e-6)
