# SPDX-License-Identifier: BSD-3-Clause
"""Symmetry-adapted phonon modes at a q-point.

Degenerate sets are determined from the representation of the little group
of q including time reversal, not from closeness of frequencies.

The dynamical matrix is assumed to be in phonopy's convention whose phase
contains atomic positions (C-type).  Eigenvectors are returned in the same
convention.

The equations and symbols used in the docstrings of this module are given
in doc/symmetry-adapted-modes.md and doc/phonon-irreps.md.  In short:

- x_j: position of atom j in crystallographic coordinates.
- q: q-point in crystallographic coordinates (row vector).
- S = {R|t}: space-group operation with integer rotation R and translation
  t in crystallographic coordinates.
- Theta: complex conjugation.  An operation of the little group of q is
  either a unitary operation S or an antiunitary operation S Theta, which
  doc/phonon-irreps.md writes S_q and S^star Theta.
- G = q R^-1 - q for S and G = -q R^-1 - q for S Theta.  S or S Theta
  belongs to the little group of q when G is an integer vector.
- T: 3N x 3N representation matrix of an operation, acting on C-type
  eigenvectors at q.

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    diagonalize_dynamical_matrices,
)
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import compute_permutation_for_rotation
from phonopy.structure.symmetry import Symmetry
from phonopy.utils import similarity_transformation

QPOINT_TOLERANCE = 1e-5
SUBSPACE_TOLERANCE = 1e-8
CHARACTER_TOLERANCE = 1e-5
IRREDUCIBILITY_TOLERANCE = 1e-5
RANDOM_SEED = 42
MAX_RANDOM_MATRICES = 3
OVERLAP_TOLERANCE = 1e-2

_IrreducibleDecomposition: TypeAlias = tuple[
    list[NDArray[np.cdouble]], list[tuple[list[int], NDArray[np.cdouble]]]
]
"""(subspaces, irrep_types) of SymmetryAdaptedModes._get_irreducible_decomposition."""


@dataclass(frozen=True)
class LittleGroupOperation:
    """Representation matrix T of one little-group operation at q.

    T is the 3N x 3N matrix

        T[3j + a, 3j' + b] = R_cart[a, b] * phases[j'] * delta(j, permutation[j'])

    with T = V(G) Gamma^{C, q}(S) for a unitary operation S and
    T = V(G) Gamma^{C, -q}(S) for an antiunitary operation S Theta (Eqs.
    phirreps_t and phirreps_t_anti in doc/phonon-irreps.md).  It acts on a
    C-type eigenvector e at q as

        e -> T e        (S)
        e -> T conj(e)  (S Theta)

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

            phases[j'] = exp(2 pi i (G . x_j - (q + G) . t)),

        with G = q R^-1 - q for S and G = -q R^-1 - q for S Theta, an
        integer vector in both cases (Eq. phirreps_phase in
        doc/phonon-irreps.md).  The term G . x_j appears because the phase
        of phonopy's dynamical matrix contains atomic positions (C-type), so
        the eigenvector labelled q + G differs from that labelled q by
        exp(2 pi i G . x_j) on atom j.  The same phase is

            phases[j'] = exp(-2 pi i q . (R x_j' + t - x_j'))   for S,
            phases[j'] = exp(-2 pi i q . (R x_j' + t + x_j'))   for S Theta,

        where R x_j' + t is the image not brought back into the unit cell.
        shape=(num_atom,), dtype=cdouble
    is_antiunitary : bool
        True for an antiunitary operation S Theta.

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
    when G = q R^-1 - q is an integer vector, and S Theta belongs to it when
    G = -q R^-1 - q is.  One operation is kept for each rotation, as spglib
    returns them for the primitive cell.  The lattice and the positions are
    symmetrized over the space group before the phases are computed, so
    that the matrices T close as a group to round-off.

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
    for qpoint.  In the loop, sign is +1 for S and -1 for S Theta, and
    q_dst = sign q R^-1 = q + G, so the phase is G . x_j - q_dst . t of
    LittleGroupOperation.phases.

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
    3. chi_k(S) = Tr(U_k^dagger T(S) U_k) for the unitary S.  Every U_k is
       checked to be irreducible by n_V = 1 of Eq. phirreps_irreducibility
       in doc/phonon-irreps.md (_is_irreducible); when one is not, steps
       1-3 are run again with Y drawn with another seed.
       Subspaces with equal d_k and equal chi_k within CHARACTER_TOLERANCE
       form one type mu of m_mu subspaces of dimension d_mu.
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

        self._eigenvalues: NDArray[np.double]
        self._frequencies: NDArray[np.double]
        self._eigenvectors: NDArray[np.cdouble]
        self._degenerate_sets: list[list[int]]
        self._characters: NDArray[np.cdouble]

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

    def _get_irreducible_decomposition(
        self, x_vals: NDArray[np.double], x_vecs: NDArray[np.cdouble]
    ) -> _IrreducibleDecomposition | None:
        """Run steps 2 and 3 of the class docstring.

        The subspaces U_k of _get_eigenspaces_of_x are grouped into
        types by _group_by_characters only when every U_k is irreducible by
        _is_irreducible.  Nothing is kept in the instance.

        Parameters
        ----------
        x_vals : ndarray
            Eigenvalues of X in ascending order.
            shape=(num_band,), dtype=double
        x_vecs : ndarray
            Eigenvectors of X in columns.
            shape=(num_band, num_band), dtype=cdouble

        Returns
        -------
        tuple (subspaces, irrep_types) or None
            subspaces from _get_eigenspaces_of_x and irrep_types from
            _group_by_characters.  None when a subspace is not irreducible.

        """
        subspaces = self._get_eigenspaces_of_x(x_vals, x_vecs)
        characters = self._get_characters(subspaces)
        if self._is_irreducible(subspaces, characters):
            decomposition = (subspaces, self._group_by_characters(characters))
        else:
            decomposition = None
        return decomposition

    def _set_modes(
        self,
        irrep_types: list[tuple[list[int], NDArray[np.cdouble]]],
        bases: list[NDArray[np.cdouble]],
        eigenpairs: list[tuple[NDArray[np.double], NDArray[np.cdouble]]],
        align: bool,
    ) -> None:
        """Run the rest of step 4 and steps 5 and 6 of the class docstring.

        Within a type mu, the eigenvalues of B_mu^dagger D_sym B_mu are taken
        in consecutive chunks of d_mu, where d_mu is the number of columns of
        B_mu divided by the number m_mu of subspaces of the type.  The
        eigenvalue of a set is the mean of its chunk, and frequencies are
        sgn(w2) sqrt(|w2|) * factor.  Step 5 is run only with align=True.

        Parameters
        ----------
        irrep_types : list of tuple
            Those of _get_irreducible_decomposition.
        bases : list of ndarray
            B_mu of step 4 for each type mu.
            Each has shape=(num_band, m_mu d_mu), dtype=cdouble.
        eigenpairs : list of tuple (eigenvalues, eigenvectors)
            Those of B_mu^dagger D_sym B_mu for each type mu.
        align : bool
            Run step 5.

        """
        eigvals: list[float] = []
        eigvecs: list[NDArray[np.cdouble]] = []
        chars: list[NDArray[np.cdouble]] = []
        # Indices in eigvecs of the sets of each type with two or more sets
        sets_of_types: list[list[int]] = []
        for (members, type_chars), basis, (vals, vecs_in_basis) in zip(
            irrep_types, bases, eigenpairs, strict=True
        ):
            dim = basis.shape[1] // len(members)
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
        self._eigenvalues = np.array(vals_band, dtype="double")
        self._frequencies = (
            np.sqrt(np.abs(self._eigenvalues))
            * np.sign(self._eigenvalues)
            * self._factor
        )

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
        conj(E) for antiunitary g), the average

            J = sum over unitary g of Gamma_vecs(g) R Gamma_reference(g)^dagger
                + sum over antiunitary g of
                  Gamma_vecs(g) conj(R) Gamma_reference(g)^dagger

        of a matrix R satisfies Gamma_vecs(g) J^(*) = J Gamma_reference(g),
        and by Schur's lemma it is a multiple of a unitary matrix.  R is a
        complex Gaussian random matrix drawn with RANDOM_SEED, as Y of
        _get_random_hermitian_matrix.  J is zero only for R in a set of
        measure zero.  With J = W S V^dagger, vecs W V^dagger transforms by
        Gamma_reference.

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
        dim = vecs.shape[1]
        rng = np.random.default_rng(RANDOM_SEED)
        r = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        unitary = slice(None, num_unitary)
        antiunitary = slice(num_unitary, None)
        j = np.einsum(
            "gia,ab,gjb->ij", gammas_vecs[unitary], r, gammas_ref[unitary].conj()
        ) + np.einsum(
            "gia,ab,gjb->ij",
            gammas_vecs[antiunitary],
            r.conj(),
            gammas_ref[antiunitary].conj(),
        )
        w, _, vh = np.linalg.svd(j)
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

    def _get_eigenspaces_of_x(
        self, x_vals: NDArray[np.double], x_vecs: NDArray[np.cdouble]
    ) -> list[NDArray[np.cdouble]]:
        """Return orthonormal bases U_k of the eigenspaces of X.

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

        Parameters
        ----------
        x_vals : ndarray
            Eigenvalues of X in ascending order, so that degenerate ones are
            adjacent.
            shape=(num_band,), dtype=double
        x_vecs : ndarray
            Eigenvectors of X in columns.
            shape=(num_band, num_band), dtype=cdouble

        Returns
        -------
        list of ndarray
            Orthonormal bases U_k, one per group of eigenvalues, in ascending
            order of the eigenvalues.  U_k is the block of consecutive columns
            of x_vecs for its group, so that the d_k of all U_k sum to
            num_band.  Each U_k is invariant under the operations.  It is
            irreducible except by chance, and this is checked by
            _is_irreducible.
            Each has shape=(num_band, d_k), dtype=cdouble.

        """
        n = len(x_vals)
        vals, vecs = x_vals, x_vecs
        tolerance = SUBSPACE_TOLERANCE * max(np.abs(vals).max(), 1.0)
        # A new subspace starts at column i when vals[i] is apart from vals[i - 1]
        starts = [i for i in range(1, n) if vals[i] - vals[i - 1] > tolerance]
        # Columns bounds[k]:bounds[k + 1] of vecs span the k-th subspace
        bounds = [0] + starts + [n]
        return [vecs[:, bounds[k] : bounds[k + 1]] for k in range(len(bounds) - 1)]

    def _get_characters(
        self, subspaces: list[NDArray[np.cdouble]]
    ) -> NDArray[np.cdouble]:
        """Return chi_k(S) = Tr(U_k^dagger T(S) U_k) for the unitary S.

        Each operation is applied once to the bases side by side,
        U = (U_1, U_2, ...), and chi_k(S) = Tr(U_k^dagger (T(S) U)_k), where
        (T(S) U)_k are the columns of T(S) U that belong to U_k.  num_subspaces
        is the number of the subspaces U_k.

        Parameters
        ----------
        subspaces : list of ndarray
            Orthonormal bases U_k of the invariant subspaces, in the order
            returned by _get_eigenspaces_of_x.  Each has
            shape=(num_band, d_k), dtype=cdouble.

        Returns
        -------
        ndarray
            chi_k(S) in row k, in the order of ``subspaces``, and in the order
            of self._operations along the columns.
            shape=(num_subspaces, num_unitary_operations), dtype=cdouble

        """
        unitary_ops = self._operations[: self._num_unitary]
        bases = np.hstack(subspaces)
        # Columns bounds[k]:bounds[k + 1] of bases are U_k
        bounds = np.cumsum([0] + [basis.shape[1] for basis in subspaces])
        characters = np.empty((len(subspaces), len(unitary_ops)), dtype="cdouble")
        for s, op in enumerate(unitary_ops):
            transformed = op.transform_vectors(bases)
            for k in range(len(subspaces)):
                cols = slice(bounds[k], bounds[k + 1])
                characters[k, s] = np.vdot(bases[:, cols], transformed[:, cols])
        return characters

    def _is_irreducible(
        self,
        subspaces: list[NDArray[np.cdouble]],
        characters: NDArray[np.cdouble],
    ) -> bool:
        """Return whether every invariant subspace U_k is irreducible.

        U_k is irreducible if and only if n_V = 1 for V = U_k, where n_V is
        defined around Eq. phirreps_irreducibility in doc/phonon-irreps.md.
        With the number |G_q| of unitary operations, n^G_V of
        Eq. phirreps_irreducibility_sums is

            n^G_V = sum over S in G_q of |chi_k(S)|^2 / |G_q|,

        and n^A_V of the same equation is given by _get_antiunitary_sum.

        - When A_q is empty, n_V = n^G_V.
        - When A_q is not empty, n_V = (n^G_V + n^A_V) / 2
          (Eq. phirreps_irreducibility).  n^G_V = 1 means
          that U_k is irreducible under G_q alone, and then it is
          irreducible under G_q and A_q together.  n^A_V is therefore
          computed only for the subspaces with n^G_V other than 1.

        n^G_V and n_V are compared with 1 by IRREDUCIBILITY_TOLERANCE.

        Parameters
        ----------
        subspaces : list of ndarray
            Orthonormal bases U_k from _get_eigenspaces_of_x.
        characters : ndarray
            chi_k(S) in row k, from _get_characters.
            shape=(num_subspaces, num_unitary_operations), dtype=cdouble

        """
        num_unitary = self._num_unitary
        tolerance = IRREDUCIBILITY_TOLERANCE
        unitary_sums = (np.abs(characters) ** 2).sum(axis=1) / num_unitary
        if num_unitary == len(self._operations):
            is_irreducible = all(abs(n_g - 1) < tolerance for n_g in unitary_sums)
        else:
            is_irreducible = True
            for basis, n_g in zip(subspaces, unitary_sums, strict=True):
                if abs(n_g - 1) >= tolerance:
                    n_v = (n_g + self._get_antiunitary_sum(basis)) / 2
                    if abs(n_v - 1) >= tolerance:
                        is_irreducible = False
                        break
        return is_irreducible

    def _get_antiunitary_sum(self, basis: NDArray[np.cdouble]) -> float:
        """Return n^A_V of Eq. phirreps_irreducibility_sums for V = basis.

            n^A_V = sum over S Theta in A_q of
                    tr(Gamma_V(S Theta) conj(Gamma_V(S Theta))) / |G_q|

        with Gamma_V(S Theta) = V^dagger T(S Theta) conj(V)
        (Eq. phirreps_gamma_u_anti in doc/phonon-irreps.md), where
        transform_vectors of an antiunitary operation gives
        T(S Theta) conj(V).

        Parameters
        ----------
        basis : ndarray
            Orthonormal basis V of an invariant subspace.
            shape=(num_band, d), dtype=cdouble

        """
        antiunitary_sum = 0.0
        for op in self._operations[self._num_unitary :]:
            gamma = basis.conj().T @ op.transform_vectors(basis)
            antiunitary_sum += np.einsum("ij,ji->", gamma, gamma.conj()).real
        return antiunitary_sum / self._num_unitary

    def _group_by_characters(
        self, characters: NDArray[np.cdouble]
    ) -> list[tuple[list[int], NDArray[np.cdouble]]]:
        """Group the subspaces by their characters of the unitary operations.

        Subspaces k and k' belong to the same type when
        max over the unitary S of |chi_k(S) - chi_k'(S)| < CHARACTER_TOLERANCE.
        The identity E is one of the unitary operations, and chi_k(E) = d_k,
        so subspaces of the same type have the same dimension.

        The subspaces are irreducible under the unitary and antiunitary
        operations (_is_irreducible), and then equal characters of the unitary
        operations mean equivalent representations (doc/phonon-irreps.md).

        Every pair of subspaces is compared first.  The first subspace of
        each type is one that no earlier subspace has the same characters
        as, and the members of the type are the subspaces with its
        characters.  When "the same characters" is not transitive within
        the tolerance, a subspace can be counted in two types or in none,
        and this is detected.

        Parameters
        ----------
        characters : ndarray
            chi_k(S) in row k, from _get_characters, in the order of the
            subspaces returned by _get_eigenspaces_of_x.
            shape=(num_subspaces, num_unitary_operations), dtype=cdouble

        Returns
        -------
        list of tuple (members, type_characters)
            One tuple per type mu, in the order in which the first subspace of
            each type appears.

            members : list of int
                Indices k of the subspaces that belong to the type, in
                increasing order.  The first one, members[0], is the subspace
                whose characters define the type.
            type_characters : ndarray
                chi_(members[0])(S) for the unitary operations S, in the order
                of self._operations.
                shape=(num_unitary_operations,), dtype=cdouble

        Raises
        ------
        RuntimeError
            When a subspace is counted in two types or in none.

        """
        num_subspaces = len(characters)
        is_same = (
            np.abs(characters[:, None, :] - characters[None, :, :]).max(axis=2)
            < CHARACTER_TOLERANCE
        )
        representatives = [k for k in range(num_subspaces) if not is_same[k, :k].any()]
        irrep_types = [
            (np.flatnonzero(is_same[r]).tolist(), characters[r])
            for r in representatives
        ]
        counted = sorted(k for members, _ in irrep_types for k in members)
        if counted != list(range(num_subspaces)):
            raise RuntimeError(
                "Subspaces could not be grouped by their characters within "
                f"CHARACTER_TOLERANCE={CHARACTER_TOLERANCE}."
            )
        return irrep_types


def _get_random_hermitian_matrix(
    num_band: int, seed: int = RANDOM_SEED
) -> NDArray[np.cdouble]:
    """Return (Y + Y^dagger) / 2 for a complex Gaussian random matrix Y.

    Y is drawn with ``seed``.

    Returns
    -------
    ndarray
        shape=(num_band, num_band), dtype=cdouble

    """
    rng = np.random.default_rng(seed)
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

    Y of step 1 is drawn with RANDOM_SEED.  For the instances with a
    subspace that is not irreducible, steps 1-3 are run again with Y drawn
    with RANDOM_SEED + 1, RANDOM_SEED + 2, ..., up to MAX_RANDOM_MATRICES
    matrices Y in all.  A random Y gives a reducible subspace only by
    chance, so a failure with every Y means that the operations do not form
    a group to round-off.

    Each instance uses the first Y that gives it irreducible subspaces, so
    its result does not depend on the other instances computed with it.

    Parameters
    ----------
    modes_list : list of SymmetryAdaptedModes
        Instances from SymmetryAdaptedModes._from_dynamical_matrix_at_q, or
        one being initialized.  They have the same number of bands, and the
        list is not empty.
    align : bool
        Run step 5.

    Raises
    ------
    RuntimeError
        When a subspace is not irreducible with any of the matrices Y.

    """
    num_band = len(modes_list[0]._dynamical_matrix)
    decompositions: list[_IrreducibleDecomposition | None] = [None] * len(modes_list)
    # D_sym does not depend on Y, and the one of the last attempt is kept.
    dm_syms: list[NDArray[np.cdouble] | None] = [None] * len(modes_list)

    # Steps 1-3
    for attempt in range(MAX_RANDOM_MATRICES):
        undecomposed = [i for i, d in enumerate(decompositions) if d is None]
        if not undecomposed:
            break
        random_matrix = _get_random_hermitian_matrix(num_band, RANDOM_SEED + attempt)
        # X = <(Y + Y^dagger) / 2> for each instance
        random_matrix_syms = []
        for i in undecomposed:
            modes = modes_list[i]
            random_matrix_sym, dm_syms[i] = (
                modes._symmetrize_random_and_dynamical_matrices(random_matrix)
            )
            random_matrix_syms.append(random_matrix_sym)
        x_eigenpairs = _eigh(random_matrix_syms)
        for i, (x_vals, x_vecs) in zip(undecomposed, x_eigenpairs, strict=True):
            decompositions[i] = modes_list[i]._get_irreducible_decomposition(
                x_vals, x_vecs
            )
    failed_qpoints = [
        modes.qpoint.tolist()
        for modes, decomposition in zip(modes_list, decompositions, strict=True)
        if decomposition is None
    ]
    if failed_qpoints:
        raise RuntimeError(
            f"Irreducible subspaces were not found at q-points {failed_qpoints} "
            f"with {MAX_RANDOM_MATRICES} random matrices.  The symmetry "
            "operations may not form a group to round-off."
        )

    # Step 4
    irrep_types_list = []
    bases_list = []
    blocks_list = []
    for decomposition, kept_dm_sym in zip(decompositions, dm_syms, strict=True):
        assert decomposition is not None and kept_dm_sym is not None
        subspaces, irrep_types = decomposition
        bases = [
            np.hstack([subspaces[k] for k in members]) for members, _ in irrep_types
        ]
        irrep_types_list.append(irrep_types)
        bases_list.append(bases)
        blocks_list.append([basis.conj().T @ kept_dm_sym @ basis for basis in bases])
    eigenpairs = _eigh([block for blocks in blocks_list for block in blocks])

    # Rest of step 4 and steps 5 and 6
    start = 0
    for modes, irrep_types, bases in zip(
        modes_list, irrep_types_list, bases_list, strict=True
    ):
        modes._set_modes(
            irrep_types, bases, eigenpairs[start : start + len(bases)], align
        )
        start += len(bases)


def diagonalize_dynamical_matrices_by_symmetry(
    dynamical_matrices: NDArray[np.cdouble],
    qpoints: Sequence[Sequence[float]] | NDArray[np.double],
    primitive: PhonopyAtoms,
    primitive_symmetry: Symmetry,
    with_time_reversal: bool = True,
    symmetry_adapted: bool = False,  # CHANGE-AT-V5: default True
) -> tuple[NDArray[np.double], NDArray[np.cdouble], NDArray[np.int64]]:
    """Diagonalize dynamical matrices and order the bands by degenerate sets.

    The bands are in ascending order of eigenvalue, and the bands of each
    degenerate set are consecutive.

    At the q-points found by _has_trivial_little_group, every band is a set
    of its own, and the eigenvalues and eigenvectors are those of
    diagonalize_dynamical_matrices.  At the other q-points, steps 1-4 and 6
    of SymmetryAdaptedModes are run for all of them together, and the
    result depends on symmetry_adapted.

    - With symmetry_adapted=True, the eigenvalues, eigenvectors and sets are
      those of SymmetryAdaptedModes, i.e., of D_sym of step 1.  Bands of
      different sets are told apart also when their eigenvalues agree to
      round-off.
    - With symmetry_adapted=False, the eigenvalues and eigenvectors are
      those of diagonalize_dynamical_matrices.  Each band is assigned to the
      sets by _get_degenerate_ids_of_eigenvectors, which joins sets mixed by
      the eigensolver, and the bands are reordered by _get_band_order.
      Bands of different sets are interleaved only when their eigenvalues
      agree to round-off, so the eigenvalues stay in ascending order to
      round-off.

    Parameters
    ----------
    dynamical_matrices : ndarray
        C-type dynamical matrices at exactly these q-points.  The one at
        q + G differs from that at q by a phase on each atom, so it is not
        accepted for q.
        shape=(num_qpoints, num_band, num_band), dtype=cdouble
    qpoints : array_like
        q-points in reduced coordinates of the reciprocal basis vectors.
        shape=(num_qpoints, 3)
    primitive : PhonopyAtoms
        Primitive cell of the dynamical matrices.
    primitive_symmetry : Symmetry
        Symmetry of the primitive cell.
    with_time_reversal : bool, optional
        Include antiunitary operations.  Default is True.
    symmetry_adapted : bool, optional
        Return the eigenvectors of SymmetryAdaptedModes at the q-points
        whose little group is not trivial.  Default is False, and will be
        True in v5.

    Returns
    -------
    eigenvalues : ndarray
        shape=(num_qpoints, num_band), dtype=double, order='C'
    eigenvectors : ndarray
        Eigenvectors in columns.
        shape=(num_qpoints, num_band, num_band), dtype=cdouble, order='C'
    degenerate_ids : ndarray
        Smallest band index in the degenerate set of each band, in the form
        of get_degenerate_ids in phonopy.phonon.degeneracy.
        shape=(num_qpoints, num_band), dtype=int64, order='C'

    """
    _qpoints = np.array(qpoints, dtype="double").reshape(-1, 3)
    num_band = len(primitive) * 3
    if np.shape(dynamical_matrices) != (len(_qpoints), num_band, num_band):
        raise ValueError(
            "Shape of dynamical_matrices does not match the q-points and the "
            "number of bands."
        )
    dms = np.ascontiguousarray(dynamical_matrices, dtype="cdouble")
    eigenvalues, eigenvectors = diagonalize_dynamical_matrices(dms)
    assert eigenvectors is not None
    data = _get_space_group_data(primitive, primitive_symmetry)
    is_unitary, is_antiunitary = _get_little_group_masks(
        _qpoints, data, with_time_reversal
    )
    nontrivial = np.flatnonzero(
        ~_has_trivial_little_group(_qpoints, data, is_unitary, is_antiunitary)
    )

    degenerate_ids = np.tile(np.arange(num_band, dtype="int64"), (len(_qpoints), 1))
    modes_list = [
        SymmetryAdaptedModes._from_dynamical_matrix_at_q(
            _qpoints[i],
            _get_little_group_operations(
                _qpoints[i], data, is_unitary[i], is_antiunitary[i]
            ),
            dms[i],
            None,
        )
        for i in nontrivial
    ]
    if modes_list:
        _run_modes(modes_list, align=False)
    for i, modes in zip(nontrivial, modes_list, strict=True):
        if symmetry_adapted:
            eigenvalues[i] = modes._eigenvalues
            eigenvectors[i] = modes.eigenvectors
            for band_set in modes.degenerate_sets:
                degenerate_ids[i, band_set] = band_set[0]
        else:
            ids_at_q = _get_degenerate_ids_of_eigenvectors(
                modes.eigenvectors, modes.degenerate_sets, eigenvectors[i]
            )
            band_order, degenerate_ids[i] = _get_band_order(ids_at_q)
            eigenvalues[i] = eigenvalues[i, band_order]
            # eigenvectors[i, :, band_order] would put the band axis first
            eigenvectors[i] = eigenvectors[i][:, band_order]
    return eigenvalues, eigenvectors, degenerate_ids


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
    set.  The bands of a set need not be consecutive, and _get_band_order
    gives the order that makes them so.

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


def _get_band_order(
    degenerate_ids: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return the order of the bands that makes every degenerate set consecutive.

    The bands are sorted by the smallest band index of their sets, and the
    bands of one set keep their order.  Two bands change their relative
    order only when one of them lies between two bands of the set of the
    other.  For bands in ascending order of eigenvalue, the bands of a set
    have one eigenvalue to round-off, so the bands that move past each other
    have this eigenvalue too.

    Parameters
    ----------
    degenerate_ids : ndarray
        Smallest band index in the degenerate set of each band.
        shape=(num_band,), dtype=int64

    Returns
    -------
    band_order : ndarray
        Band indices in the new order.
        shape=(num_band,), dtype=int64
    reordered_ids : ndarray
        Smallest band index in the degenerate set of each band in the new
        order.
        shape=(num_band,), dtype=int64

    Example
    -------
    In : _get_band_order(np.array([0, 1, 0]))
    Out: (array([0, 2, 1]), array([0, 0, 2]))

    """
    num_band = len(degenerate_ids)
    band_order = np.argsort(degenerate_ids, kind="stable").astype("int64")
    sorted_ids = degenerate_ids[band_order]
    reordered_ids = np.empty(num_band, dtype="int64")
    first = 0
    for band in range(num_band):
        if sorted_ids[band] != sorted_ids[first]:
            first = band
        reordered_ids[band] = first
    return band_order, reordered_ids
