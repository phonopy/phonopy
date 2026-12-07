# SPDX-License-Identifier: BSD-3-Clause
"""Symmetry-adapted phonon modes at a q-point.

Degenerate sets are determined from the representation of the little group
of q including time reversal, not from closeness of frequencies.

The dynamical matrix is assumed to be in phonopy's convention whose phase
contains atomic positions (C-type).  Eigenvectors are returned in the same
convention.

The equations and symbols used in the docstrings of this module are given
in doc/symmetry-adapted-modes.md.  In short:

- x_j: position of atom j in crystallographic coordinates.
- q: q-point in crystallographic coordinates (row vector).
- S = {R|t}: space-group operation with integer rotation R and translation
  t in crystallographic coordinates.
- eta = +1 for a unitary operation S and -1 for an antiunitary operation
  S Theta, where Theta is complex conjugation.
- q' = eta q R^-1.  S belongs to the little group of q when q' - q = G is
  an integer vector.
- T(S): 3N x 3N representation matrix acting on C-type eigenvectors at q.

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    diagonalize_dynamical_matrices,
    get_dynamical_matrices_at_qpoints,
)
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import compute_permutation_for_rotation
from phonopy.structure.symmetry import Symmetry
from phonopy.utils import similarity_transformation

QPOINT_TOLERANCE = 1e-5
SUBSPACE_TOLERANCE = 1e-8
CHARACTER_TOLERANCE = 1e-5
RANDOM_SEED = 42
OVERLAP_TOLERANCE = 1e-2


@dataclass(frozen=True)
class LittleGroupOperation:
    """Representation matrix T(S) of one little-group operation at q.

    T(S) is the 3N x 3N matrix

        T[3j + a, 3j' + b] = R_cart[a, b] * phases[j'] * delta(j, permutation[j'])

    with T(S) = V(G) Gamma^{C, eta q}(S) in doc/symmetry-adapted-modes.md.  It acts
    on a C-type eigenvector e at q as

        e -> T e        (unitary, eta = +1)
        e -> T conj(e)  (antiunitary, eta = -1)

    and the result is again an eigenvector at q with the same frequency.  The
    dense matrix is not built; the operation is kept as a permutation of
    atoms, one phase per atom and a 3 x 3 rotation.

    Attributes
    ----------
    rotation : ndarray
        Rotation matrix R in crystallographic coordinates.
        shape=(3, 3), dtype=int64
    translation : ndarray
        Translation t in crystallographic coordinates.
        shape=(3,), dtype=double
    rotation_cartesian : ndarray
        Rotation matrix R_cart = L R L^-1 in Cartesian coordinates, where the
        columns of L are the basis vectors.
        shape=(3, 3), dtype=double
    permutation : ndarray
        Atom j' of the primitive cell is sent to atom j = permutation[j'],
        i.e., R x_j' + t = x_j + n with an integer vector n.  Indices are
        those of the primitive cell.  This is the direction of the mapping,
        not its inverse: the eigenvector component of atom j' is moved to
        atom j.
        shape=(num_atom,), dtype=int64
    phases : ndarray
        Phase factor multiplied to the eigenvector component moved from atom
        j' to atom j = permutation[j']:

            phases[j'] = exp(2 pi i ((q' - q) . x_j - q' . t)),

        where q' = eta q R^-1 and G = q' - q is an integer vector.  The term
        G . x_j appears because the phase of phonopy's dynamical matrix
        contains atomic positions (C-type), so the eigenvector labelled
        q + G differs from that labelled q by exp(2 pi i G . x_j) on atom j.
        The same phase is

            phases[j'] = exp(-2 pi i q . (R x_j' + t - eta x_j')),

        where R x_j' + t is the image not brought back into the unit cell.
        shape=(num_atom,), dtype=cdouble
    is_antiunitary : bool
        True for an operation combined with time reversal (eta = -1).

    """

    rotation: NDArray[np.int64]
    translation: NDArray[np.double]
    rotation_cartesian: NDArray[np.double]
    permutation: NDArray[np.int64]
    phases: NDArray[np.cdouble]
    is_antiunitary: bool

    def transform_vectors(self, vecs: NDArray[np.cdouble]) -> NDArray[np.cdouble]:
        """Return T v, or T conj(v) for an antiunitary operation.

        For each column v, the component of atom j' is rotated, multiplied
        by phases[j'] and placed at atom permutation[j'].

        Parameters
        ----------
        vecs : ndarray
            Column vectors.
            shape=(num_atom * 3, num_vecs), dtype=cdouble

        Returns
        -------
        ndarray
            Transformed column vectors.
            shape=(num_atom * 3, num_vecs), dtype=cdouble

        """
        num_atom = len(self.permutation)
        v = vecs.conj() if self.is_antiunitary else vecs
        # R_cart applied to the three components of each atom j'
        rotated = self.rotation_cartesian @ v.reshape(num_atom, 3, -1)
        rotated *= self.phases[:, None, None]
        out = np.empty_like(rotated)
        out[self.permutation] = rotated
        return out.reshape(vecs.shape)

    def transform_matrix(self, mat: NDArray[np.cdouble]) -> NDArray[np.cdouble]:
        """Return T M T^dagger, or T conj(M) T^dagger for an antiunitary one.

        The 3 x 3 block M[j', k'] of atoms j' and k' becomes the block at
        atoms (permutation[j'], permutation[k']):

            phases[j'] * conj(phases[k']) * R_cart M[j', k'] R_cart^T

        A C-type dynamical matrix at q is left unchanged by this map.

        With T = (P (x) I_3)(I_N (x) R_cart), where P is the N x N permutation
        matrix with the phases, the computation is done in two stages.  First
        every block is rotated, R_cart M[j', k'] R_cart^T, by one matrix
        product from the right and one batched product from the left.  Then
        the phases are multiplied and the blocks are moved by one gather.

        Parameters
        ----------
        mat : ndarray
            Matrix in the basis of atomic displacements, or a stack of them
            along the leading axes.
            shape=(..., num_atom * 3, num_atom * 3), dtype=cdouble

        Returns
        -------
        ndarray
            Transformed matrix, or the stack of them.
            shape=(..., num_atom * 3, num_atom * 3), dtype=cdouble

        """
        num_atom = len(self.permutation)
        r = self.rotation_cartesian
        m = mat.conj() if self.is_antiunitary else mat
        batch = mat.shape[:-2]
        # M[j', k'] R^T for all blocks, then R (...) for each row atom j'
        right = (m.reshape(-1, 3) @ r.T).reshape(*batch, num_atom, 3, -1)
        rotated = (r @ right).reshape(*batch, num_atom, 3, num_atom, 3)
        rotated *= (
            self.phases[:, None, None, None] * self.phases.conj()[None, None, :, None]
        )
        # Block (j', k') goes to (permutation[j'], permutation[k'])
        inverse = np.empty_like(self.permutation)
        inverse[self.permutation] = np.arange(num_atom)
        cart = np.arange(3)
        return rotated[
            ...,
            inverse[:, None, None, None],
            cart[None, :, None, None],
            inverse[None, None, :, None],
            cart[None, None, None, :],
        ].reshape(mat.shape)


def get_little_group_operations(
    qpoint: Sequence[float] | NDArray[np.double],
    primitive: PhonopyAtoms,
    primitive_symmetry: Symmetry,
    with_time_reversal: bool = True,
) -> list[LittleGroupOperation]:
    """Return operations that leave q invariant, unitary ones first.

    An operation S = {R|t} of the space group belongs to the little group
    when

        eta q R^-1 - q = G  (an integer vector),

    with eta = +1 for S and eta = -1 for S Theta.  One operation is kept for
    each rotation, as spglib returns them for the primitive cell.  The
    lattice and the positions are symmetrized over the space group before
    the phases are computed, so that the T(S) close as a group to round-off.

    Parameters
    ----------
    qpoint : array_like
        q-point in reduced coordinates of the reciprocal basis vectors.
        shape=(3,)
    primitive : PhonopyAtoms
        Primitive cell.
    primitive_symmetry : Symmetry
        Symmetry of the primitive cell.
    with_time_reversal : bool, optional
        Include antiunitary operations.  Default is True.

    Returns
    -------
    list of LittleGroupOperation
        The unitary operations (is_antiunitary=False) followed by the
        antiunitary ones (is_antiunitary=True).  Within each part, the
        operations are in the order of primitive_symmetry.symmetry_operations.
        The length is |G_q| + |A_q|, where |A_q| is either 0 or |G_q|; it is
        |G_q| when with_time_reversal is False.

    """
    q = np.array(qpoint, dtype="double")
    data = _get_space_group_data(primitive, primitive_symmetry)
    is_unitary, is_antiunitary = _get_little_group_masks(
        q[None], data, with_time_reversal
    )
    return _get_little_group_operations(q, data, is_unitary[0], is_antiunitary[0])


@dataclass(frozen=True)
class _SpaceGroupData:
    """Data of the space-group operations that do not depend on q.

    Attributes
    ----------
    rotations : ndarray
        Rotation matrices R in crystallographic coordinates.
        shape=(num_ops, 3, 3), dtype=int64
    translations : ndarray
        shape=(num_ops, 3), dtype=double
    inverse_rotations : ndarray
        R^-1.
        shape=(num_ops, 3, 3), dtype=double
    rotations_cartesian : ndarray
        R_cart of LittleGroupOperation for each operation.
        shape=(num_ops, 3, 3), dtype=double
    permutations : ndarray
        permutation of LittleGroupOperation for each operation.
        shape=(num_ops, num_atom), dtype=int64
    positions : ndarray
        Positions symmetrized by _get_symmetrized_positions.
        shape=(num_atom, 3), dtype=double

    """

    rotations: NDArray[np.int64]
    translations: NDArray[np.double]
    inverse_rotations: NDArray[np.double]
    rotations_cartesian: NDArray[np.double]
    permutations: NDArray[np.int64]
    positions: NDArray[np.double]


def _get_space_group_data(
    primitive: PhonopyAtoms, primitive_symmetry: Symmetry
) -> _SpaceGroupData:
    """Return the data of the space-group operations that do not depend on q.

    The lattice and the positions are symmetrized over the space group, so
    that the T(S) close as a group to round-off.

    """
    symprec = primitive_symmetry.tolerance
    rotations = np.array(
        primitive_symmetry.symmetry_operations["rotations"], dtype="int64"
    )
    translations = np.array(
        primitive_symmetry.symmetry_operations["translations"], dtype="double"
    )
    lattice = _get_symmetrized_lattice(primitive.cell, rotations)
    positions = _get_symmetrized_positions(
        primitive.scaled_positions, lattice, rotations, translations, symprec
    )
    permutations = np.array(
        [
            compute_permutation_for_rotation(
                positions, positions @ r.T + t, lattice.T, symprec, None
            )
            for r, t in zip(rotations, translations, strict=True)
        ],
        dtype="int64",
    )
    return _SpaceGroupData(
        rotations=rotations,
        translations=translations,
        inverse_rotations=np.linalg.inv(rotations),
        rotations_cartesian=np.array(
            [similarity_transformation(lattice.T, r) for r in rotations],
            dtype="double",
        ),
        permutations=permutations,
        positions=positions,
    )


def _get_little_group_masks(
    qpoints: NDArray[np.double], data: _SpaceGroupData, with_time_reversal: bool
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return which operations belong to the little group of each q-point.

    S belongs to it when q R^-1 - q is an integer vector, and S Theta when
    -q R^-1 - q is.

    Returns
    -------
    is_unitary : ndarray
        is_unitary[i, s] is True when S_s belongs to the little group of
        qpoints[i].
        shape=(num_qpoints, num_ops), dtype=bool
    is_antiunitary : ndarray
        The same for S_s Theta.  All False without time reversal.
        shape=(num_qpoints, num_ops), dtype=bool

    """
    num_ops = len(data.inverse_rotations)
    # q_dst[i, s] = qpoints[i] R_s^-1 by one matrix product
    q_dst = (
        qpoints @ data.inverse_rotations.transpose(1, 0, 2).reshape(3, num_ops * 3)
    ).reshape(-1, num_ops, 3)
    diff = q_dst - qpoints[:, None, :]
    is_unitary = (np.abs(diff - np.rint(diff)) <= QPOINT_TOLERANCE).all(axis=2)
    if with_time_reversal:
        diff = -q_dst - qpoints[:, None, :]
        is_antiunitary = (np.abs(diff - np.rint(diff)) <= QPOINT_TOLERANCE).all(axis=2)
    else:
        is_antiunitary = np.zeros_like(is_unitary)
    return is_unitary, is_antiunitary


def _has_trivial_little_group(
    qpoints: NDArray[np.double],
    data: _SpaceGroupData,
    is_unitary: NDArray[np.bool_],
    is_antiunitary: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Return whether symmetry makes every band a set of its own at each q.

    This holds when the unitary little group has only the identity and
    either there is no antiunitary operation, or the antiunitary operation
    {R|t} Theta, whose square is the lattice translation n = R t + t, has
    an integer q . n.  When q . n is a half integer, every band is paired
    with another.

    Parameters
    ----------
    qpoints : ndarray
        shape=(num_qpoints, 3), dtype=double
    is_unitary, is_antiunitary : ndarray
        Masks from _get_little_group_masks.
        shape=(num_qpoints, num_ops), dtype=bool

    Returns
    -------
    ndarray
        shape=(num_qpoints,), dtype=bool

    """
    trivial = is_unitary.sum(axis=1) == 1
    with_antiunitary = np.flatnonzero(trivial & is_antiunitary.any(axis=1))
    ops = np.argmax(is_antiunitary[with_antiunitary], axis=1)
    translations = data.translations[ops]
    lattice_vectors = np.rint(
        np.einsum("sij,sj->si", data.rotations[ops], translations) + translations
    )
    q_dot_n = np.einsum("ij,ij->i", qpoints[with_antiunitary], lattice_vectors)
    trivial[with_antiunitary] = np.abs(q_dot_n - np.rint(q_dot_n)) < 0.25
    return trivial


def _get_little_group_operations(
    qpoint: NDArray[np.double],
    data: _SpaceGroupData,
    is_unitary: NDArray[np.bool_],
    is_antiunitary: NDArray[np.bool_],
) -> list[LittleGroupOperation]:
    """Return the operations of get_little_group_operations from their masks.

    is_unitary and is_antiunitary are the rows of _get_little_group_masks
    for qpoint.

    """
    ops = []
    for sign, members, antiunitary in (
        (1, is_unitary, False),
        (-1, is_antiunitary, True),
    ):
        for s in np.flatnonzero(members):
            q_dst = sign * (qpoint @ data.inverse_rotations[s])
            permutation = data.permutations[s]
            phase = (q_dst - qpoint) @ data.positions[
                permutation
            ].T - q_dst @ data.translations[s]
            ops.append(
                LittleGroupOperation(
                    rotation=data.rotations[s],
                    translation=data.translations[s],
                    rotation_cartesian=data.rotations_cartesian[s],
                    permutation=permutation,
                    phases=np.exp(2j * np.pi * phase),
                    is_antiunitary=antiunitary,
                )
            )
    return ops


def _get_symmetrized_lattice(
    lattice: NDArray[np.double], rotations: NDArray[np.int64]
) -> NDArray[np.double]:
    """Return basis vectors whose metric tensor is exactly invariant by rotations.

    With the basis vectors in rows (lattice = L^T, L having them in
    columns), the metric tensor g = lattice lattice^T = L^T L, with
    g[i, k] = a_i . a_k, is averaged as

        g_sym = mean over R of R^T g R.

    The basis vectors are then changed through the polar decomposition
    L = Q g^(1/2) with Q = L g^(-1/2) orthogonal: Q is kept and g^(1/2) is
    replaced by g_sym^(1/2),

        L_sym = Q g_sym^(1/2) = L g^(-1/2) g_sym^(1/2),
        lattice_sym = L_sym^T = g_sym^(1/2) g^(-1/2) lattice.

    The metric tensor of L_sym is g_sym.  L_sym is not in general the basis
    closest to L among those with metric tensor g_sym (that one solves the
    orthogonal Procrustes problem), but it differs from L only by the order
    of g_sym - g.  Rotation matrices in Cartesian coordinates then become
    orthogonal to round-off, which the representation needs to close as a
    group.

    Parameters
    ----------
    lattice : ndarray
        Basis vectors in rows.
        shape=(3, 3), dtype=double
    rotations : ndarray
        shape=(num_ops, 3, 3), dtype=int64

    Returns
    -------
    ndarray
        shape=(3, 3), dtype=double

    """
    metric = lattice @ lattice.T
    metric_sym = np.mean([r.T @ metric @ r for r in rotations], axis=0)
    return _sqrtm(metric_sym) @ _sqrtm(metric, inv=True) @ lattice


def _sqrtm(mat: NDArray[np.double], inv: bool = False) -> NDArray[np.double]:
    """Return the symmetric square root of a symmetric positive-definite matrix.

    With the eigenvalue decomposition mat = U diag(lambda) U^T, where U is
    orthogonal, the result is

        S = U diag(sqrt(lambda)) U^T,

    which is symmetric and positive definite and satisfies S^2 = mat.  This
    is the unique such square root.  With inv=True, the inverse

        S^-1 = U diag(1 / sqrt(lambda)) U^T

    is returned instead.  The eigenvalues must be positive; this is not
    checked.

    Parameters
    ----------
    mat : ndarray
        Symmetric positive-definite matrix.
        shape=(n, n), dtype=double
    inv : bool, optional
        Return the inverse of the square root.  Default is False.

    Returns
    -------
    ndarray
        shape=(n, n), dtype=double

    """
    vals, vecs = np.linalg.eigh(mat)
    diag = 1 / np.sqrt(vals) if inv else np.sqrt(vals)
    return (vecs * diag) @ vecs.T


def _eigh(
    mats: list[NDArray[np.cdouble]],
) -> list[tuple[NDArray[np.double], NDArray[np.cdouble]]]:
    """Return eigenvalues and eigenvectors of Hermitian matrices.

    Matrices of the same size are diagonalized together by one call of
    ``diagonalize_dynamical_matrices``, which uses the solver of phonors when
    it is available.  As by numpy.linalg.eigh, the eigenvalues are in
    ascending order and the eigenvectors are in columns.

    Parameters
    ----------
    mats : list of ndarray
        Hermitian matrices.  Each has shape=(n, n), dtype=cdouble, where n
        may differ between the matrices.

    Returns
    -------
    list of tuple (eigenvalues, eigenvectors)
        In the order of ``mats``.

    """
    results: dict[int, tuple[NDArray[np.double], NDArray[np.cdouble]]] = {}
    for size in sorted({len(mat) for mat in mats}):
        indices = [i for i, mat in enumerate(mats) if len(mat) == size]
        vals, vecs = diagonalize_dynamical_matrices(
            np.array([mats[i] for i in indices], dtype="cdouble")
        )
        assert vecs is not None
        for i, vals_i, vecs_i in zip(indices, vals, vecs, strict=True):
            results[i] = (vals_i, vecs_i)
    return [results[i] for i in range(len(mats))]


def _get_symmetrized_positions(
    positions: NDArray[np.double],
    lattice: NDArray[np.double],
    rotations: NDArray[np.int64],
    translations: NDArray[np.double],
    symprec: float,
) -> NDArray[np.double]:
    """Return positions averaged over the images by the space group.

    For each operation s and each atom j' with j = permutation_s[j'],

        x_bar_j = mean over s of (R_s x_j' + t_s + n_s),
        n_s = rint(x_j - R_s x_j' - t_s),

    where the integer vector n_s moves each image next to x_j.

    Parameters
    ----------
    positions : ndarray
        shape=(num_atom, 3), dtype=double
    lattice : ndarray
        Basis vectors in rows.
        shape=(3, 3), dtype=double
    rotations : ndarray
        shape=(num_ops, 3, 3), dtype=int64
    translations : ndarray
        shape=(num_ops, 3), dtype=double

    Returns
    -------
    ndarray
        shape=(num_atom, 3), dtype=double

    """
    pos_sum = np.zeros_like(positions)
    for r, t in zip(rotations, translations, strict=True):
        images = positions @ r.T + t
        permutation = compute_permutation_for_rotation(
            positions, images, lattice.T, symprec, None
        )
        images += np.rint(positions[permutation] - images)
        pos_sum[permutation] += images
    return pos_sum / len(rotations)


class SymmetryAdaptedModes:
    """Phonon modes at q decomposed by the little group of q.

    With the group average of a 3N x 3N matrix M,

        <M> = (sum over unitary S of T M T^dagger
               + sum over antiunitary S Theta of T conj(M) T^dagger)
              / (number of operations),

    the steps are:

    1. X = <(Y + Y^dagger) / 2> for a random complex matrix Y with a fixed
       seed, and D_sym = <D>, where D is the C-type dynamical matrix at q.
    2. X is diagonalized.  Eigenvalues closer than SUBSPACE_TOLERANCE
       (relative) are grouped; each group spans a subspace U_k (3N x d_k)
       that is invariant under the operations.
    3. chi_k(S) = Tr(U_k^dagger T(S) U_k) for the unitary S.  Subspaces with
       equal d_k and equal chi_k within CHARACTER_TOLERANCE form one type mu
       of m_mu subspaces of dimension d_mu.
    4. For each type, B_mu = (U_k1, ..., U_k(m_mu)) (3N x m_mu d_mu), and
       B_mu^dagger D_sym B_mu is diagonalized.  Its eigenvalues come in runs
       of d_mu equal values, and each run is one degenerate set.
    5. Within each type, the basis of every set is rotated so that the set
       transforms by the same matrices as the first set of the type.  These
       matrices depend on X and on the basis the eigensolver returns for the
       first set, so they are not a standard form of the irrep.
    6. The sets of all types are sorted by eigenvalue.

    The size of a degenerate set is the subspace dimension d_mu, so no
    frequency tolerance is used.  See doc/symmetry-adapted-modes.md.

    Attributes
    ----------
    frequencies : ndarray
        shape=(num_band,), dtype=double
    eigenvectors : ndarray
        Column i is the eigenvector of band i.
        shape=(num_band, num_band), dtype=cdouble
    degenerate_sets : list[list[int]]
        Band indices of each degenerate set.
    characters : ndarray
        Characters of the unitary operations for each degenerate set.
        shape=(num_sets, num_unitary_operations), dtype=cdouble
    operations : list[LittleGroupOperation]
        Unitary operations first, then antiunitary ones.

    """

    def __init__(
        self,
        dynamical_matrix: DynamicalMatrix,
        qpoint: Sequence[float] | NDArray[np.double],
        primitive_symmetry: Symmetry,
        with_time_reversal: bool = True,
        factor: float | None = None,
    ):
        """Init method."""
        q = np.array(qpoint, dtype="double")
        operations = get_little_group_operations(
            q, dynamical_matrix.primitive, primitive_symmetry, with_time_reversal
        )
        dynamical_matrix.run(q)
        dm = dynamical_matrix.dynamical_matrix
        assert dm is not None
        self._set_input(q, operations, dm, factor)
        _run_modes([self], align=True)

    @classmethod
    def _from_dynamical_matrix_at_q(
        cls,
        qpoint: NDArray[np.double],
        operations: list[LittleGroupOperation],
        dynamical_matrix_at_q: NDArray[np.cdouble],
        factor: float | None,
    ) -> SymmetryAdaptedModes:
        """Return an instance whose modes are computed later by _run_modes."""
        modes = cls.__new__(cls)
        modes._set_input(qpoint, operations, dynamical_matrix_at_q, factor)
        return modes

    def _set_input(
        self,
        qpoint: NDArray[np.double],
        operations: list[LittleGroupOperation],
        dynamical_matrix_at_q: NDArray[np.cdouble],
        factor: float | None,
    ) -> None:
        self._qpoint = qpoint
        if factor is None:
            self._factor = get_physical_units().DefaultToTHz
        else:
            self._factor = factor
        self._operations = operations
        self._num_unitary = sum(not op.is_antiunitary for op in self._operations)
        self._dynamical_matrix = np.array(dynamical_matrix_at_q, dtype="cdouble")

        self._frequencies: NDArray[np.double]
        self._eigenvectors: NDArray[np.cdouble]
        self._degenerate_sets: list[list[int]]
        self._characters: NDArray[np.cdouble]
        # Set by _get_projected_matrices for _set_modes
        self._irrep_types: list[tuple[list[int], NDArray[np.cdouble]]] = []
        self._type_dims: list[int] = []
        self._bases: list[NDArray[np.cdouble]] = []

    @property
    def qpoint(self) -> NDArray[np.double]:
        """Return q-point."""
        return self._qpoint

    @property
    def operations(self) -> list[LittleGroupOperation]:
        """Return little-group operations."""
        return self._operations

    @property
    def frequencies(self) -> NDArray[np.double]:
        """Return frequencies."""
        return self._frequencies

    @property
    def eigenvectors(self) -> NDArray[np.cdouble]:
        """Return eigenvectors."""
        return self._eigenvectors

    @property
    def degenerate_sets(self) -> list[list[int]]:
        """Return degenerate sets."""
        return self._degenerate_sets

    @property
    def characters(self) -> NDArray[np.cdouble]:
        """Return characters of unitary operations."""
        return self._characters

    def get_representation_matrices(self, set_index: int) -> NDArray[np.cdouble]:
        """Return representation matrices of unitary operations for a set.

        For the eigenvectors E (3N x dim) of the set, the matrix of a
        unitary operation S is E^dagger T(S) E.  Its trace is the character
        in ``characters``.  Sets of the same type give the same matrices.

        Returns
        -------
        ndarray
            shape=(num_unitary_operations, dim, dim), dtype=cdouble

        """
        vecs = self._eigenvectors[:, self._degenerate_sets[set_index]]
        return np.array(
            [
                vecs.conj().T @ op.transform_vectors(vecs)
                for op in self._operations[: self._num_unitary]
            ],
            dtype="cdouble",
        )

    def _symmetrize_random_and_dynamical_matrices(
        self, random_matrix: NDArray[np.cdouble]
    ) -> tuple[NDArray[np.cdouble], NDArray[np.cdouble]]:
        """Return X and D_sym of step 1 of the class docstring.

        random_matrix is (Y + Y^dagger) / 2 of _get_random_hermitian_matrix.

        """
        x, dm_sym = self._symmetrize(np.array([random_matrix, self._dynamical_matrix]))
        return x, dm_sym

    def _get_projected_matrices(
        self,
        x_vals: NDArray[np.double],
        x_vecs: NDArray[np.cdouble],
        dm_sym: NDArray[np.cdouble],
    ) -> list[NDArray[np.cdouble]]:
        """Run steps 2 and 3 and return B_mu^dagger D_sym B_mu of step 4.

        x_vals and x_vecs are the eigenvalues and eigenvectors of X.  The
        types and the bases B_mu are kept for _set_modes.

        Returns
        -------
        list of ndarray
            One matrix for each type mu.

        """
        subspaces = self._get_irreducible_subspaces(x_vals, x_vecs)
        self._irrep_types = self._group_by_characters(subspaces)
        self._type_dims = [
            subspaces[members[0]].shape[1] for members, _ in self._irrep_types
        ]
        self._bases = [
            np.hstack([subspaces[k] for k in members])
            for members, _ in self._irrep_types
        ]
        return [basis.conj().T @ dm_sym @ basis for basis in self._bases]

    def _set_modes(
        self,
        eigenpairs: list[tuple[NDArray[np.double], NDArray[np.cdouble]]],
        align: bool,
    ) -> None:
        """Run the rest of step 4 and steps 5 and 6 of the class docstring.

        eigenpairs are the eigenvalues and eigenvectors of the matrices of
        _get_projected_matrices.  Within a type mu, the eigenvalues of
        B_mu^dagger D_sym B_mu are taken in consecutive chunks of d_mu.  The
        eigenvalue of a set is the mean of its chunk, and frequencies are
        sgn(w2) sqrt(|w2|) * factor.  Step 5 is run only with align=True.

        """
        eigvals: list[float] = []
        eigvecs: list[NDArray[np.cdouble]] = []
        chars: list[NDArray[np.cdouble]] = []
        # Indices in eigvecs of the sets of each type with two or more sets
        sets_of_types: list[list[int]] = []
        for (members, type_chars), dim, basis, (vals, vecs_in_basis) in zip(
            self._irrep_types, self._type_dims, self._bases, eigenpairs, strict=True
        ):
            vecs = basis @ vecs_in_basis
            if len(members) > 1:
                sets_of_types.append(
                    list(range(len(eigvecs), len(eigvecs) + len(members)))
                )
            for k in range(len(members)):
                chunk = slice(k * dim, (k + 1) * dim)
                eigvals.append(vals[chunk].mean())
                eigvecs.append(vecs[:, chunk])
                chars.append(type_chars)

        # Step 5
        if align:
            to_align = [i for indices in sets_of_types for i in indices]
            matrices = self._get_representation_matrices([eigvecs[i] for i in to_align])
            gammas = dict(zip(to_align, matrices, strict=True))
            for reference, *others in sets_of_types:
                for i in others:
                    eigvecs[i] = self._align(
                        eigvecs[i], gammas[i], gammas[reference], self._num_unitary
                    )

        # Step 6
        order = np.argsort(eigvals, kind="stable")
        self._eigenvectors = np.hstack([eigvecs[k] for k in order])
        self._characters = np.array([chars[k] for k in order], dtype="cdouble")
        self._degenerate_sets = []
        vals_band = []
        start = 0
        for k in order:
            dim = eigvecs[k].shape[1]
            self._degenerate_sets.append(list(range(start, start + dim)))
            vals_band += [eigvals[k]] * dim
            start += dim
        vals_band_arr = np.array(vals_band, dtype="double")
        self._frequencies = (
            np.sqrt(np.abs(vals_band_arr)) * np.sign(vals_band_arr) * self._factor
        )
        self._irrep_types = []
        self._type_dims = []
        self._bases = []

    def _get_representation_matrices(
        self, sets: list[NDArray[np.cdouble]]
    ) -> list[NDArray[np.cdouble]]:
        """Return Gamma_E(g) = E^dagger T(g) E^(*) of sets for all operations g.

        E^(*) is conj(E) for antiunitary g.  With the sets side by side in
        E = (E_1, E_2, ...), each operation is applied once, and Gamma_(E_c)(g)
        is E_c^dagger times the columns of T(g) E^(*) that belong to E_c.  Only
        these diagonal blocks of E^dagger T(g) E^(*) are computed.

        Parameters
        ----------
        sets : list of ndarray
            Eigenvectors E_c of degenerate sets.  Each has
            shape=(num_band, dim_c), dtype=cdouble.

        Returns
        -------
        list of ndarray
            Gamma_(E_c)(g) for each set, in the order of ``sets``.  Each has
            shape=(num_operations, dim_c, dim_c), dtype=cdouble.

        """
        if not sets:
            return []
        vecs = np.hstack(sets)
        # Columns bounds[c]:bounds[c + 1] of vecs are E_c
        bounds = np.cumsum([0] + [e.shape[1] for e in sets])
        gammas = [
            np.empty((len(self._operations), e.shape[1], e.shape[1]), dtype="cdouble")
            for e in sets
        ]
        for i, op in enumerate(self._operations):
            rotated = op.transform_vectors(vecs)
            for c, gamma in enumerate(gammas):
                block = slice(bounds[c], bounds[c + 1])
                gamma[i] = vecs[:, block].conj().T @ rotated[:, block]
        return gammas

    @staticmethod
    def _align(
        vecs: NDArray[np.cdouble],
        gammas_vecs: NDArray[np.cdouble],
        gammas_ref: NDArray[np.cdouble],
        num_unitary: int,
    ) -> NDArray[np.cdouble]:
        """Rotate a degenerate set to transform like a reference set.

        With Gamma_E(g) = E^dagger T(g) E^(*) over all operations g (E^(*) is
        conj(E) for antiunitary g), the matrix

            J(R) = J_unitary(R) + J_antiunitary(conj(R)),
            J_unitary(R) = sum over unitary g of
                           Gamma_vecs(g) R Gamma_reference(g)^dagger,

        with J_antiunitary the same sum over antiunitary g, satisfies
        Gamma_vecs(g) J^(*) = J Gamma_reference(g) for any R, and by Schur's
        lemma it is a multiple of a unitary matrix.  J(R) is linear in R over
        the real numbers only, so R runs over the matrix units E_ab and
        i E_ab, for which J is J_unitary(E_ab) + J_antiunitary(E_ab) and
        i (J_unitary(E_ab) - J_antiunitary(E_ab)).  With E_ab alone, J is zero
        for every R when the required rotation is i times a real matrix.
        Without antiunitary operations, J is linear over the complex numbers,
        and E_ab alone is used.  The J of largest norm is used.  With
        J = W S V^dagger, vecs W V^dagger transforms by Gamma_reference.

        Parameters
        ----------
        vecs : ndarray
            Eigenvectors of the set to rotate.
            shape=(num_band, dim), dtype=cdouble
        gammas_vecs : ndarray
            Gamma_vecs(g) from _get_representation_matrices.
            shape=(num_operations, dim, dim), dtype=cdouble
        gammas_ref : ndarray
            Gamma_reference(g) of the first set of the same type, from
            _get_representation_matrices.
            shape=(num_operations, dim, dim), dtype=cdouble
        num_unitary : int
            Number of unitary operations, which precede the antiunitary ones.

        Returns
        -------
        ndarray
            shape=(num_band, dim), dtype=cdouble

        """
        # With R = E_ab, the sum over g is
        # sum over g of outer(Gamma_vecs(g)[:, a], conj(Gamma_reference(g)[:, b]))
        unitary = slice(None, num_unitary)
        antiunitary = slice(num_unitary, None)
        js_unitary = np.einsum(
            "gia,gjb->abij", gammas_vecs[unitary], gammas_ref[unitary].conj()
        )
        js_antiunitary = np.einsum(
            "gia,gjb->abij", gammas_vecs[antiunitary], gammas_ref[antiunitary].conj()
        )
        dim = vecs.shape[1]
        if num_unitary < len(gammas_vecs):
            js = np.concatenate(
                [js_unitary + js_antiunitary, 1j * (js_unitary - js_antiunitary)]
            ).reshape(2 * dim * dim, dim, dim)
        else:
            js = js_unitary.reshape(dim * dim, dim, dim)
        norms = np.linalg.norm(js.reshape(len(js), -1), axis=1)
        w, _, vh = np.linalg.svd(js[int(np.argmax(norms))])
        return vecs @ (w @ vh)

    def _symmetrize(self, mat: NDArray[np.cdouble]) -> NDArray[np.cdouble]:
        """Return <M>, the average of M over the little group.

        <M> = (sum over operations of T M T^dagger, with M replaced by
        conj(M) for antiunitary ones) / (number of operations), made
        Hermitian by (<M> + <M>^dagger) / 2.

        Parameters
        ----------
        mat : ndarray
            Matrix, or a stack of them along the leading axes, each of which
            is averaged.
            shape=(..., num_band, num_band), dtype=cdouble

        """
        mat_sym = np.zeros_like(mat)
        for op in self._operations:
            mat_sym += op.transform_matrix(mat)
        mat_sym /= len(self._operations)
        return (mat_sym + mat_sym.conj().swapaxes(-1, -2)) / 2

    def _get_irreducible_subspaces(
        self, x_vals: NDArray[np.double], x_vecs: NDArray[np.cdouble]
    ) -> list[NDArray[np.cdouble]]:
        """Return orthonormal bases U_k of irreducible invariant subspaces.

        X = <(Y + Y^dagger) / 2>, with Y the complex Gaussian random matrix of
        _get_random_hermitian_matrix, is diagonalized by the caller.  X
        commutes with every T(S), so for
        X u = lambda u also X (T u) = lambda (T u): each eigenspace of X is
        closed under the operations.  By Schur's lemma a commuting matrix is
        X = sum over irreps mu of X_mu (x) I_(d_mu), so for a generic X each
        eigenspace is one irreducible component of one irrep mu (or of one
        pair of irreps joined by time reversal, since X also commutes with
        the antiunitary operations).  An irrep can appear several times, and
        each appearance is a separate irreducible component.  Two components
        share an eigenspace only when eigenvalues of X coincide, which has
        probability zero for a random Y.  The
        dynamical matrix is not used here because its eigenvalues can
        coincide or nearly coincide for physical reasons.

        Neighbouring eigenvalues of X with lambda_(i+1) - lambda_i <=
        SUBSPACE_TOLERANCE * max(max|lambda|, 1) are put in the same
        subspace.  Within one irreducible component the eigenvalues are equal
        to round-off; between components they are separated by the typical
        spacing of the eigenvalues of a random matrix.

        Each basis has shape=(num_band, dim), dtype=cdouble.

        Parameters
        ----------
        x_vals : ndarray
            Eigenvalues of X in ascending order, so that degenerate ones are
            adjacent.
            shape=(num_band,), dtype=double
        x_vecs : ndarray
            Eigenvectors of X in columns.
            shape=(num_band, num_band), dtype=cdouble

        """
        n = len(x_vals)
        vals, vecs = x_vals, x_vecs
        tolerance = SUBSPACE_TOLERANCE * max(np.abs(vals).max(), 1.0)
        # A new subspace starts at column i when vals[i] is apart from vals[i - 1]
        starts = [i for i in range(1, n) if vals[i] - vals[i - 1] > tolerance]
        # Columns bounds[k]:bounds[k + 1] of vecs span the k-th subspace
        bounds = [0] + starts + [n]
        return [vecs[:, bounds[k] : bounds[k + 1]] for k in range(len(bounds) - 1)]

    def _group_by_characters(
        self, subspaces: list[NDArray[np.cdouble]]
    ) -> list[tuple[list[int], NDArray[np.cdouble]]]:
        """Group subspaces carrying the same representation.

        chi_k(S) = Tr(U_k^dagger T(S) U_k) for the unitary operations S.
        Subspaces k and k' belong to the same type when d_k = d_k' and
        max over S of |chi_k(S) - chi_k'(S)| < CHARACTER_TOLERANCE.

        The characters of all subspaces are computed together.  With the bases
        side by side in U = (U_1, U_2, ...), each operation is applied once,
        the diagonal element of U^dagger T(S) U for column i is
        sum over a of conj(U[a, i]) (T(S) U)[a, i], and chi_k(S) is the sum of
        these over the columns of U_k.

        Parameters
        ----------
        subspaces : list of ndarray
            Orthonormal bases U_k of the irreducible invariant subspaces, in
            the order returned by _get_irreducible_subspaces.  Each has
            shape=(num_band, d_k), dtype=cdouble.

        Returns
        -------
        list of tuple (members, characters)
            One tuple per type mu, in the order in which the first subspace of
            each type appears in ``subspaces``.

            members : list of int
                Indices of the subspaces in ``subspaces`` that belong to the
                type, in increasing order.  The first one, members[0], is the
                subspace whose characters define the type.
            characters : ndarray
                chi_(members[0])(S) for the unitary operations S, in the order
                of self._operations.
                shape=(num_unitary_operations,), dtype=cdouble

        """
        unitary_ops = self._operations[: self._num_unitary]
        bases = np.hstack(subspaces)
        # Columns bounds[k]:bounds[k + 1] of bases are U_k
        bounds = np.cumsum([0] + [basis.shape[1] for basis in subspaces])
        # diags[s, i] = (U^dagger T(S_s) U)[i, i] for every column i of U
        diags = np.array(
            [
                np.einsum("ai,ai->i", bases.conj(), op.transform_vectors(bases))
                for op in unitary_ops
            ],
            dtype="cdouble",
        )

        irrep_types: list[tuple[list[int], NDArray[np.cdouble]]] = []
        for k in range(len(subspaces)):
            dim = bounds[k + 1] - bounds[k]
            chars = diags[:, bounds[k] : bounds[k + 1]].sum(axis=1)
            for members, type_chars in irrep_types:
                first = members[0]
                if (
                    bounds[first + 1] - bounds[first] == dim
                    and np.abs(type_chars - chars).max() < CHARACTER_TOLERANCE
                ):
                    members.append(k)
                    break
            else:  # no existing type matches
                irrep_types.append(([k], chars))
        return irrep_types


def _get_random_hermitian_matrix(num_band: int) -> NDArray[np.cdouble]:
    """Return (Y + Y^dagger) / 2 for a complex Gaussian random matrix Y.

    Y is drawn with RANDOM_SEED.

    Returns
    -------
    ndarray
        shape=(num_band, num_band), dtype=cdouble

    """
    rng = np.random.default_rng(RANDOM_SEED)
    y = np.array(
        rng.standard_normal((num_band, num_band))
        + 1j * rng.standard_normal((num_band, num_band)),
        dtype="cdouble",
    )
    return (y + y.conj().T) / 2


def _run_modes(modes_list: list[SymmetryAdaptedModes], align: bool) -> None:
    """Compute the modes of SymmetryAdaptedModes instances together.

    The steps of the class docstring are run for all the instances stage by
    stage.  The matrices of all the instances are diagonalized by a few calls
    of the solver of phonors, and BLAS is called only between these calls,
    not in a loop that also calls the solver.

    Parameters
    ----------
    modes_list : list of SymmetryAdaptedModes
        Instances from SymmetryAdaptedModes._from_dynamical_matrix_at_q, or
        one being initialized.  They have the same number of bands, and the
        list is not empty.
    align : bool
        Run step 5.

    """
    random_matrix = _get_random_hermitian_matrix(len(modes_list[0]._dynamical_matrix))
    symmetrized = [
        modes._symmetrize_random_and_dynamical_matrices(random_matrix)
        for modes in modes_list
    ]
    x_eigenpairs = _eigh([x for x, _ in symmetrized])
    projected = [
        modes._get_projected_matrices(x_vals, x_vecs, dm_sym)
        for modes, (x_vals, x_vecs), (_, dm_sym) in zip(
            modes_list, x_eigenpairs, symmetrized, strict=True
        )
    ]
    eigenpairs = _eigh([mat for mats in projected for mat in mats])
    start = 0
    for modes, mats in zip(modes_list, projected, strict=True):
        modes._set_modes(eigenpairs[start : start + len(mats)], align)
        start += len(mats)


def get_degenerate_ids_by_symmetry(
    dynamical_matrix: DynamicalMatrix,
    qpoints: Sequence[Sequence[float]] | NDArray[np.double],
    primitive_symmetry: Symmetry,
    eigenvectors: NDArray[np.cdouble] | None = None,
    with_time_reversal: bool = True,
) -> NDArray[np.int64]:
    """Return degenerate sets of bands found from symmetry.

    The degenerate sets of SymmetryAdaptedModes are given for the bands of
    ``eigenvectors``, in the form of get_degenerate_ids in
    phonopy.phonon.degeneracy.

    At the q-points found by _has_trivial_little_group, every band is a set
    of its own.  At the other q-points, steps 1-4 and 6 of
    SymmetryAdaptedModes are run for all of them together, and each band is
    assigned to the sets by _get_degenerate_ids_of_eigenvectors.

    Parameters
    ----------
    dynamical_matrix : DynamicalMatrix
        Dynamical matrix.
    qpoints : array_like
        q-points in reduced coordinates of the reciprocal basis vectors.
        shape=(num_qpoints, 3)
    primitive_symmetry : Symmetry
        Symmetry of the primitive cell.
    eigenvectors : ndarray, optional
        Eigenvectors in columns of the dynamical matrices at exactly these
        q-points, in the convention of phonopy.  An eigenvector at q + G
        differs from that at q by a phase on each atom, so it is not
        accepted for q.  The band indices refer to the columns.  Without
        them, the eigenvectors of the eigensolver are used, whose bands are
        in ascending order of frequency.
        shape=(num_qpoints, num_band, num_band), dtype=cdouble
    with_time_reversal : bool, optional
        Include antiunitary operations.  Default is True.

    Returns
    -------
    ndarray
        Smallest band index in the degenerate set of each band.
        shape=(num_qpoints, num_band), dtype=int64

    """
    _qpoints = np.array(qpoints, dtype="double").reshape(-1, 3)
    num_band = len(dynamical_matrix.primitive) * 3
    if eigenvectors is not None and np.shape(eigenvectors) != (
        len(_qpoints),
        num_band,
        num_band,
    ):
        raise ValueError(
            "Shape of eigenvectors does not match the q-points and the number of bands."
        )
    data = _get_space_group_data(dynamical_matrix.primitive, primitive_symmetry)
    is_unitary, is_antiunitary = _get_little_group_masks(
        _qpoints, data, with_time_reversal
    )
    nontrivial = np.flatnonzero(
        ~_has_trivial_little_group(_qpoints, data, is_unitary, is_antiunitary)
    )

    degenerate_ids = np.tile(np.arange(num_band, dtype="int64"), (len(_qpoints), 1))
    if len(nontrivial) > 0:
        dms = get_dynamical_matrices_at_qpoints(dynamical_matrix, _qpoints[nontrivial])
        if eigenvectors is None:
            _, eigvecs = diagonalize_dynamical_matrices(dms)
            assert eigvecs is not None
        else:
            eigvecs = np.asarray(eigenvectors, dtype="cdouble")[nontrivial]
        modes_list = [
            SymmetryAdaptedModes._from_dynamical_matrix_at_q(
                _qpoints[i],
                _get_little_group_operations(
                    _qpoints[i], data, is_unitary[i], is_antiunitary[i]
                ),
                dm,
                None,
            )
            for i, dm in zip(nontrivial, dms, strict=True)
        ]
        _run_modes(modes_list, align=False)
        for i, modes, eigvecs_at_q in zip(nontrivial, modes_list, eigvecs, strict=True):
            degenerate_ids[i] = _get_degenerate_ids_of_eigenvectors(
                modes.eigenvectors, modes.degenerate_sets, eigvecs_at_q
            )
    return degenerate_ids


def _get_degenerate_ids_of_eigenvectors(
    modes_eigenvectors: NDArray[np.cdouble],
    degenerate_sets: list[list[int]],
    eigenvectors: NDArray[np.cdouble],
) -> NDArray[np.int64]:
    """Return degenerate ids of given eigenvectors from sets of another basis.

    With the eigenvectors E of SymmetryAdaptedModes and the given ones e_j,
    the weight of band j in set k is

        w[k, j] = sum over i in set k of |E[:, i]^dagger e_j|^2,

    and the weights of a band sum to one.  Band j belongs to set k when
    w[k, j] > OVERLAP_TOLERANCE, and to the set of its largest weight.  Bands
    that belong to a common set are put in one degenerate set, also through
    other bands, so that sets mixed in the given eigenvectors, as by an
    eigensolver for sets whose frequencies agree to round-off, become one
    set.

    Parameters
    ----------
    modes_eigenvectors : ndarray
        E.
        shape=(num_band, num_band), dtype=cdouble
    degenerate_sets : list of list of int
        Columns of E of each set.
    eigenvectors : ndarray
        e_j in columns.
        shape=(num_band, num_band), dtype=cdouble

    Returns
    -------
    ndarray
        Smallest band index in the degenerate set of each band.
        shape=(num_band,), dtype=int64

    """
    num_band = eigenvectors.shape[1]
    overlaps = np.abs(modes_eigenvectors.conj().T @ eigenvectors) ** 2
    weights = np.array([overlaps[band_set].sum(axis=0) for band_set in degenerate_sets])
    belongs = weights > OVERLAP_TOLERANCE
    belongs[np.argmax(weights, axis=0), np.arange(num_band)] = True

    # Union-find whose root is the smallest band index of each component
    parent = list(range(num_band))

    def find(j: int) -> int:
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    for members in belongs:
        roots = sorted({find(int(j)) for j in np.flatnonzero(members)})
        for root in roots[1:]:
            parent[root] = roots[0]
    return np.array([find(j) for j in range(num_band)], dtype="int64")
