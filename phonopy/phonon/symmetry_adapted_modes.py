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

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    DynamicalMatrixGL,
    DynamicalMatrixNAC,
    DynamicalMatrixWang,
    diagonalize_dynamical_matrices,
    get_dynamical_matrices_at_qpoints,
)
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import compute_permutation_for_rotation
from phonopy.structure.symmetry import Symmetry
from phonopy.utils import similarity_transformation

QPOINT_TOLERANCE = 1e-5
NAC_Q_DIRECTION_LENGTH = 0.01
SUBSPACE_TOLERANCE = 1e-8
CHARACTER_TOLERANCE = 1e-5
IRREDUCIBILITY_TOLERANCE = 1e-5
RANDOM_SEED = 42
MAX_RANDOM_MATRICES = 3

_IrreducibleDecomposition: TypeAlias = tuple[
    list[NDArray[np.cdouble]], list[tuple[list[int], NDArray[np.cdouble]]]
]
"""(subspaces, irrep_types) of _get_irreducible_decomposition."""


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


def get_symmetry_adapted_unavailable_reason(
    dynamical_matrix: DynamicalMatrix,
    primitive_symmetry: Symmetry,
) -> Literal["nac_wang", "not_primitive"] | None:
    """Return why diagonalize_dynamical_matrices_by_symmetry cannot be used.

    Returns
    -------
    "nac_wang" with the NAC method of Wang, "not_primitive" for a primitive
    cell whose symmetry operations outnumber its rotations (some operations
    are pure translations), and None when it can be used.

    """
    num_ops = len(primitive_symmetry.symmetry_operations["rotations"])
    num_rotations = len(primitive_symmetry.pointgroup_operations)
    reason: Literal["nac_wang", "not_primitive"] | None = None
    if isinstance(dynamical_matrix, DynamicalMatrixWang):
        reason = "nac_wang"
    elif num_ops != num_rotations:
        reason = "not_primitive"
    return reason


def is_symmetry_adapted_available(
    dynamical_matrix: DynamicalMatrix,
    primitive_symmetry: Symmetry,
) -> bool:
    """Return whether diagonalize_dynamical_matrices_by_symmetry can be used.

    It cannot be used with the NAC method of Wang, nor with a primitive cell
    whose symmetry operations outnumber its rotations.  A warning is given
    then.  See ``get_symmetry_adapted_unavailable_reason``.

    """
    reason = get_symmetry_adapted_unavailable_reason(
        dynamical_matrix, primitive_symmetry
    )
    num_ops = len(primitive_symmetry.symmetry_operations["rotations"])
    num_rotations = len(primitive_symmetry.pointgroup_operations)
    message = None
    if reason == "nac_wang":
        message = (
            "is_symmetry_adapted is not used with the NAC method of Wang. "
            "Use the method of Gonze and Lee."
        )
    elif reason == "not_primitive":
        message = (
            "is_symmetry_adapted is not used: the primitive cell has "
            f"{num_ops} symmetry operations for {num_rotations} rotations, "
            "so it is not primitive."
        )
    if message is not None:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return message is None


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
    is_unitary, is_antiunitary = _get_little_groups_of_qpoints(
        q[None], data.inverse_rotations, with_time_reversal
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
        R^-1, an integer matrix in crystallographic coordinates.
        shape=(num_ops, 3, 3), dtype=int64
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
    inverse_rotations: NDArray[np.int64]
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
    types = primitive.permutation_types
    positions = _get_symmetrized_positions(
        primitive.scaled_positions, lattice, rotations, translations, symprec, types
    )
    permutations = np.array(
        [
            compute_permutation_for_rotation(
                positions, positions @ r.T + t, lattice.T, symprec, types
            )
            for r, t in zip(rotations, translations, strict=True)
        ],
        dtype="int64",
    )
    return _SpaceGroupData(
        rotations=rotations,
        translations=translations,
        inverse_rotations=np.array(
            np.rint(np.linalg.inv(rotations)), dtype="int64", order="C"
        ),
        rotations_cartesian=np.array(
            [similarity_transformation(lattice.T, r) for r in rotations],
            dtype="double",
        ),
        permutations=permutations,
        positions=positions,
    )


def _get_little_groups_of_qpoints(
    qpoints: NDArray[np.double],
    inverse_rotations: NDArray[np.int64],
    with_time_reversal: bool,
    lang: Literal["Python", "Rust"] = "Rust",
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the little group of each q-point.

    The little group is given by which operations S_s = {R_s|t_s} of the
    space group belong to it: S_s when is_unitary[i, s] is True, and
    S_s Theta when is_antiunitary[i, s] is True.  S belongs to it when
    q R^-1 - q is an integer vector, and S Theta when -q R^-1 - q is.  With
    one operation for each rotation, the unitary part gives the little
    co-group of q.  It is computed by phonors.get_little_groups_of_qpoints
    with lang="Rust", and by NumPy with "Python".

    Parameters
    ----------
    qpoints : ndarray
        q-points in reduced coordinates of the reciprocal basis vectors.
        shape=(num_qpoints, 3), dtype=double
    inverse_rotations : ndarray
        R_s^-1 of the operations of the space group, as
        _SpaceGroupData.inverse_rotations.
        shape=(num_ops, 3, 3), dtype=int64
    with_time_reversal : bool
        Include antiunitary operations.
    lang : {"Python", "Rust"}, optional
        Default is "Rust".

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
    num_ops = len(inverse_rotations)
    if lang == "Rust":
        import phonors  # type: ignore[import-untyped]

        is_unitary = np.zeros((len(qpoints), num_ops), dtype=bool)
        is_antiunitary = np.zeros_like(is_unitary)
        phonors.get_little_groups_of_qpoints(
            is_unitary,
            is_antiunitary,
            np.ascontiguousarray(qpoints, dtype="double"),
            np.ascontiguousarray(inverse_rotations, dtype="int64"),
            with_time_reversal,
            QPOINT_TOLERANCE,
        )
    else:
        # q_dst[i, s] = qpoints[i] R_s^-1 by one matrix product
        q_dst = (
            qpoints @ inverse_rotations.transpose(1, 0, 2).reshape(3, num_ops * 3)
        ).reshape(-1, num_ops, 3)
        diff = q_dst - qpoints[:, None, :]
        is_unitary = (np.abs(diff - np.rint(diff)) <= QPOINT_TOLERANCE).all(axis=2)
        if with_time_reversal:
            diff = -q_dst - qpoints[:, None, :]
            is_antiunitary = (np.abs(diff - np.rint(diff)) <= QPOINT_TOLERANCE).all(
                axis=2
            )
        else:
            is_antiunitary = np.zeros_like(is_unitary)
    return is_unitary, is_antiunitary


def _get_little_group_of_nac_q_direction(
    nac_q_direction: NDArray[np.double],
    inverse_rotations: NDArray[np.int64],
    with_time_reversal: bool,
    lang: Literal["Python", "Rust"] = "Rust",
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the little group of q -> Gamma along nac_q_direction."""
    qpoint = nac_q_direction / np.abs(nac_q_direction).max() * NAC_Q_DIRECTION_LENGTH
    is_unitary, is_antiunitary = _get_little_groups_of_qpoints(
        qpoint[None], inverse_rotations, with_time_reversal, lang=lang
    )
    return is_unitary[0], is_antiunitary[0]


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
        Little groups of the q-points given by _get_little_groups_of_qpoints.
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
    """Return the operations of the little group of qpoint.

    is_unitary and is_antiunitary give the little group of qpoint in the
    form of a row of _get_little_groups_of_qpoints, and the operations are
    those of get_little_group_operations.  In the loop, sign is +1 for S and
    -1 for S Theta, and q_dst = sign q R^-1 = q + G, so the phase is
    G . x_j - q_dst . t of LittleGroupOperation.phases.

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
    lang: Literal["Python", "Rust"] = "Rust",
) -> list[tuple[NDArray[np.double], NDArray[np.cdouble]]]:
    """Return eigenvalues and eigenvectors of Hermitian matrices.

    Matrices of the same size are diagonalized together by one call of
    ``diagonalize_dynamical_matrices``, which uses the solver of phonors
    with lang="Rust".  As by numpy.linalg.eigh, the eigenvalues are in
    ascending order and the eigenvectors are in columns.

    Parameters
    ----------
    mats : list of ndarray
        Hermitian matrices.  Each has shape=(n, n), dtype=cdouble, where n
        may differ between the matrices.
    lang : {"Python", "Rust"}, optional
        Passed to ``diagonalize_dynamical_matrices``.  Default is "Rust".

    Returns
    -------
    list of tuple (eigenvalues, eigenvectors)
        In the order of ``mats``.

    """
    results: dict[int, tuple[NDArray[np.double], NDArray[np.cdouble]]] = {}
    for size in sorted({len(mat) for mat in mats}):
        indices = [i for i, mat in enumerate(mats) if len(mat) == size]
        vals, vecs = diagonalize_dynamical_matrices(
            np.array([mats[i] for i in indices], dtype="cdouble"), lang=lang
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
    types: NDArray[np.int64] | None,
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
    symprec : float
        Symmetry tolerance of the distance unit.
    types : ndarray or None
        Atoms are matched only within the same type. See
        PhonopyAtoms.permutation_types.
        shape=(num_atom,), dtype=int64

    Returns
    -------
    ndarray
        shape=(num_atom, 3), dtype=double

    """
    pos_sum = np.zeros_like(positions)
    for r, t in zip(rotations, translations, strict=True):
        images = positions @ r.T + t
        permutation = compute_permutation_for_rotation(
            positions, images, lattice.T, symprec, types
        )
        images += np.rint(positions[permutation] - images)
        pos_sum[permutation] += images
    return pos_sum / len(rotations)


@dataclass(frozen=True)
class _Modes:
    """Result of SymmetryAdaptedModes at one q-point.

    Attributes
    ----------
    eigenvalues : ndarray
        Eigenvalues of D_sym of the bands, in ascending order.
        shape=(num_band,), dtype=double
    eigenvectors : ndarray
        Column i is the eigenvector of band i.
        shape=(num_band, num_band), dtype=cdouble
    degenerate_sets : list[list[int]]
        Band indices of each degenerate set.
    characters : ndarray
        Characters of the unitary operations for each degenerate set.
        shape=(num_sets, num_unitary_operations), dtype=cdouble

    """

    eigenvalues: NDArray[np.double]
    eigenvectors: NDArray[np.cdouble]
    degenerate_sets: list[list[int]]
    characters: NDArray[np.cdouble]


def _get_num_unitary(operations: list[LittleGroupOperation]) -> int:
    """Return the number of unitary operations, which precede the others."""
    return sum(not op.is_antiunitary for op in operations)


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
        self._qpoint = np.array(qpoint, dtype="double")
        if factor is None:
            self._factor = get_physical_units().DefaultToTHz
        else:
            self._factor = factor
        self._operations = get_little_group_operations(
            self._qpoint,
            dynamical_matrix.primitive,
            primitive_symmetry,
            with_time_reversal,
        )
        self._num_unitary = _get_num_unitary(self._operations)
        dynamical_matrix.run(self._qpoint)
        dm = dynamical_matrix.dynamical_matrix
        assert dm is not None
        self._dynamical_matrix = np.array(dm, dtype="cdouble")
        self._modes = _run_modes(
            [self._operations], [self._dynamical_matrix], [self._qpoint], align=True
        )[0]
        eigenvalues = self._modes.eigenvalues
        self._frequencies = (
            np.sqrt(np.abs(eigenvalues)) * np.sign(eigenvalues) * self._factor
        )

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
        return self._modes.eigenvectors

    @property
    def degenerate_sets(self) -> list[list[int]]:
        """Return degenerate sets."""
        return self._modes.degenerate_sets

    @property
    def characters(self) -> NDArray[np.cdouble]:
        """Return characters of unitary operations."""
        return self._modes.characters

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
        vecs = self._modes.eigenvectors[:, self._modes.degenerate_sets[set_index]]
        return np.array(
            [
                vecs.conj().T @ op.transform_vectors(vecs)
                for op in self._operations[: self._num_unitary]
            ],
            dtype="cdouble",
        )


def _symmetrize(
    operations: list[LittleGroupOperation], mat: NDArray[np.cdouble]
) -> NDArray[np.cdouble]:
    """Return <M>, the average of M over the little group.

    <M> = (sum over operations of T M T^dagger, with M replaced by
    conj(M) for antiunitary ones) / (number of operations), made
    Hermitian by (<M> + <M>^dagger) / 2.

    Parameters
    ----------
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
    mat : ndarray
        Matrix, or a stack of them along the leading axes, each of which
        is averaged.
        shape=(..., num_band, num_band), dtype=cdouble

    """
    mat_sym = np.zeros_like(mat)
    for op in operations:
        mat_sym += op.transform_matrix(mat)
    mat_sym /= len(operations)
    return (mat_sym + mat_sym.conj().swapaxes(-1, -2)) / 2


def _get_eigenspaces_of_x(
    x_vals: NDArray[np.double], x_vecs: NDArray[np.cdouble]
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
    operations: list[LittleGroupOperation],
    num_unitary: int,
    subspaces: list[NDArray[np.cdouble]],
) -> NDArray[np.cdouble]:
    """Return chi_k(S) = Tr(U_k^dagger T(S) U_k) for the unitary S.

    Each operation is applied once to the bases side by side,
    U = (U_1, U_2, ...), and chi_k(S) = Tr(U_k^dagger (T(S) U)_k), where
    (T(S) U)_k are the columns of T(S) U that belong to U_k.  num_subspaces
    is the number of the subspaces U_k.

    Parameters
    ----------
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
    num_unitary : int
        Number of unitary operations in ``operations``.
    subspaces : list of ndarray
        Orthonormal bases U_k of the invariant subspaces, in the order
        returned by _get_eigenspaces_of_x.  Each has
        shape=(num_band, d_k), dtype=cdouble.

    Returns
    -------
    ndarray
        chi_k(S) in row k, in the order of ``subspaces``, and in the order
        of operations along the columns.
        shape=(num_subspaces, num_unitary_operations), dtype=cdouble

    """
    unitary_ops = operations[:num_unitary]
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
    operations: list[LittleGroupOperation],
    num_unitary: int,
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
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
    num_unitary : int
        Number of unitary operations in ``operations``.
    subspaces : list of ndarray
        Orthonormal bases U_k from _get_eigenspaces_of_x.
    characters : ndarray
        chi_k(S) in row k, from _get_characters.
        shape=(num_subspaces, num_unitary_operations), dtype=cdouble

    """
    tolerance = IRREDUCIBILITY_TOLERANCE
    unitary_sums = (np.abs(characters) ** 2).sum(axis=1) / num_unitary
    if num_unitary == len(operations):
        is_irreducible = all(abs(n_g - 1) < tolerance for n_g in unitary_sums)
    else:
        is_irreducible = True
        for basis, n_g in zip(subspaces, unitary_sums, strict=True):
            if abs(n_g - 1) >= tolerance:
                n_v = (n_g + _get_antiunitary_sum(operations, num_unitary, basis)) / 2
                if abs(n_v - 1) >= tolerance:
                    is_irreducible = False
                    break
    return is_irreducible


def _get_antiunitary_sum(
    operations: list[LittleGroupOperation],
    num_unitary: int,
    basis: NDArray[np.cdouble],
) -> float:
    """Return n^A_V of Eq. phirreps_irreducibility_sums for V = basis.

        n^A_V = sum over S Theta in A_q of
                tr(Gamma_V(S Theta) conj(Gamma_V(S Theta))) / |G_q|

    with Gamma_V(S Theta) = V^dagger T(S Theta) conj(V)
    (Eq. phirreps_gamma_u_anti in doc/phonon-irreps.md), where
    transform_vectors of an antiunitary operation gives
    T(S Theta) conj(V).

    Parameters
    ----------
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
    num_unitary : int
        Number of unitary operations in ``operations``.
    basis : ndarray
        Orthonormal basis V of an invariant subspace.
        shape=(num_band, d), dtype=cdouble

    """
    antiunitary_sum = 0.0
    for op in operations[num_unitary:]:
        gamma = basis.conj().T @ op.transform_vectors(basis)
        antiunitary_sum += np.einsum("ij,ji->", gamma, gamma.conj()).real
    return antiunitary_sum / num_unitary


def _group_by_characters(
    characters: NDArray[np.cdouble],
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
            of the operations.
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
        (np.flatnonzero(is_same[r]).tolist(), characters[r]) for r in representatives
    ]
    counted = sorted(k for members, _ in irrep_types for k in members)
    if counted != list(range(num_subspaces)):
        raise RuntimeError(
            "Subspaces could not be grouped by their characters within "
            f"CHARACTER_TOLERANCE={CHARACTER_TOLERANCE}."
        )
    return irrep_types


def _get_irreducible_decomposition(
    operations: list[LittleGroupOperation],
    num_unitary: int,
    x_vals: NDArray[np.double],
    x_vecs: NDArray[np.cdouble],
) -> _IrreducibleDecomposition | None:
    """Run steps 2 and 3 of the class docstring.

    The subspaces U_k of _get_eigenspaces_of_x are grouped into
    types by _group_by_characters only when every U_k is irreducible by
    _is_irreducible.

    Parameters
    ----------
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
    num_unitary : int
        Number of unitary operations in ``operations``.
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
    subspaces = _get_eigenspaces_of_x(x_vals, x_vecs)
    characters = _get_characters(operations, num_unitary, subspaces)
    if _is_irreducible(operations, num_unitary, subspaces, characters):
        decomposition = (subspaces, _group_by_characters(characters))
    else:
        decomposition = None
    return decomposition


def _get_modes(
    operations: list[LittleGroupOperation],
    num_unitary: int,
    irrep_types: list[tuple[list[int], NDArray[np.cdouble]]],
    bases: list[NDArray[np.cdouble]],
    eigenpairs: list[tuple[NDArray[np.double], NDArray[np.cdouble]]],
    align: bool,
) -> _Modes:
    """Run the rest of step 4 and steps 5 and 6 of the class docstring.

    Within a type mu, the eigenvalues of B_mu^dagger D_sym B_mu are taken
    in consecutive chunks of d_mu, where d_mu is the number of columns of
    B_mu divided by the number m_mu of subspaces of the type.  The
    eigenvalue of a set is the mean of its chunk.  Step 5 is run only with
    align=True.

    Parameters
    ----------
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
    num_unitary : int
        Number of unitary operations in ``operations``.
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
            sets_of_types.append(list(range(len(eigvecs), len(eigvecs) + len(members))))
        for k in range(len(members)):
            chunk = slice(k * dim, (k + 1) * dim)
            eigvals.append(vals[chunk].mean())
            eigvecs.append(vecs[:, chunk])
            chars.append(type_chars)

    # Step 5
    if align:
        to_align = [i for indices in sets_of_types for i in indices]
        matrices = _get_representation_matrices(
            operations, [eigvecs[i] for i in to_align]
        )
        gammas = dict(zip(to_align, matrices, strict=True))
        for reference, *others in sets_of_types:
            for i in others:
                eigvecs[i] = _align(
                    eigvecs[i], gammas[i], gammas[reference], num_unitary
                )

    # Step 6
    order = np.argsort(eigvals, kind="stable")
    degenerate_sets = []
    vals_band = []
    start = 0
    for k in order:
        dim = eigvecs[k].shape[1]
        degenerate_sets.append(list(range(start, start + dim)))
        vals_band += [eigvals[k]] * dim
        start += dim
    return _Modes(
        eigenvalues=np.array(vals_band, dtype="double"),
        eigenvectors=np.hstack([eigvecs[k] for k in order]),
        degenerate_sets=degenerate_sets,
        characters=np.array([chars[k] for k in order], dtype="cdouble"),
    )


def _get_representation_matrices(
    operations: list[LittleGroupOperation], sets: list[NDArray[np.cdouble]]
) -> list[NDArray[np.cdouble]]:
    """Return Gamma_E(g) = E^dagger T(g) E^(*) of sets for all operations g.

    E^(*) is conj(E) for antiunitary g.  With the sets side by side in
    E = (E_1, E_2, ...), each operation is applied once, and Gamma_(E_c)(g)
    is E_c^dagger times the columns of T(g) E^(*) that belong to E_c.  Only
    these diagonal blocks of E^dagger T(g) E^(*) are computed.

    Parameters
    ----------
    operations : list of LittleGroupOperation
        Operations of the little group, unitary ones first.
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
        np.empty((len(operations), e.shape[1], e.shape[1]), dtype="cdouble")
        for e in sets
    ]
    for i, op in enumerate(operations):
        rotated = op.transform_vectors(vecs)
        for c, gamma in enumerate(gammas):
            block = slice(bounds[c], bounds[c + 1])
            gamma[i] = vecs[:, block].conj().T @ rotated[:, block]
    return gammas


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


def _get_irreducibility_error(
    failed_qpoints: Sequence[NDArray[np.double]] | NDArray[np.double],
) -> RuntimeError:
    """Return the error for q-points without irreducible subspaces."""
    return RuntimeError(
        "Irreducible subspaces were not found at q-points "
        f"{[np.array(q).tolist() for q in failed_qpoints]} with "
        f"{MAX_RANDOM_MATRICES} random matrices.  The symmetry operations may "
        "not form a group to round-off."
    )


def _run_symmetry_adapted_modes_rust(
    qpoints: NDArray[np.double],
    dynamical_matrices: NDArray[np.cdouble],
    is_unitary: NDArray[np.bool_],
    is_antiunitary: NDArray[np.bool_],
    data: _SpaceGroupData,
) -> tuple[NDArray[np.double], NDArray[np.cdouble], NDArray[np.int64]]:
    """Return the modes of _run_modes with align=False by phonors.

    phonors.run_symmetry_adapted_modes runs steps 1-4 and 6 of the class
    docstring of SymmetryAdaptedModes for each q-point with one matrix Y,
    in parallel over the q-points, and reports whether the subspaces were
    irreducible.  The retry with another Y is done here, by the rule of
    _run_modes: the q-points whose subspaces were not irreducible are run
    again with Y drawn with RANDOM_SEED + 1, RANDOM_SEED + 2, ..., up to
    MAX_RANDOM_MATRICES matrices Y in all.

    Parameters
    ----------
    qpoints : ndarray
        shape=(num_qpoints, 3), dtype=double
    dynamical_matrices : ndarray
        C-type dynamical matrix at each q-point.
        shape=(num_qpoints, num_band, num_band), dtype=cdouble
    is_unitary, is_antiunitary : ndarray
        Little groups of the q-points in the form of
        _get_little_groups_of_qpoints.
        shape=(num_qpoints, num_operations), dtype=bool
    data : _SpaceGroupData
        Space group of the primitive cell.

    Returns
    -------
    eigenvalues : ndarray
        shape=(num_qpoints, num_band), dtype=double
    eigenvectors : ndarray
        shape=(num_qpoints, num_band, num_band), dtype=cdouble
    degenerate_ids : ndarray
        shape=(num_qpoints, num_band), dtype=int64

    Raises
    ------
    RuntimeError
        When a subspace is not irreducible with any of the matrices Y.

    """
    import phonors  # type: ignore[import-untyped]

    num_qpoints, num_band = dynamical_matrices.shape[:2]
    eigenvalues = np.zeros((num_qpoints, num_band), dtype="double")
    eigenvectors = np.zeros((num_qpoints, num_band, num_band), dtype="cdouble")
    degenerate_ids = np.zeros((num_qpoints, num_band), dtype="int64")
    remaining = np.arange(num_qpoints)
    for attempt in range(MAX_RANDOM_MATRICES):
        if len(remaining) == 0:
            break
        vals = np.zeros((len(remaining), num_band), dtype="double")
        vecs = np.zeros((len(remaining), num_band, num_band), dtype="cdouble")
        ids = np.zeros((len(remaining), num_band), dtype="int64")
        is_irreducible = np.zeros(len(remaining), dtype=bool)
        phonors.run_symmetry_adapted_modes(
            vals,
            vecs,
            ids,
            is_irreducible,
            np.ascontiguousarray(qpoints[remaining], dtype="double"),
            np.ascontiguousarray(dynamical_matrices[remaining], dtype="cdouble"),
            _get_random_hermitian_matrix(num_band, RANDOM_SEED + attempt),
            np.ascontiguousarray(is_unitary[remaining], dtype=bool),
            np.ascontiguousarray(is_antiunitary[remaining], dtype=bool),
            np.ascontiguousarray(data.rotations_cartesian, dtype="double"),
            np.ascontiguousarray(data.inverse_rotations, dtype="int64"),
            np.ascontiguousarray(data.translations, dtype="double"),
            np.ascontiguousarray(data.permutations, dtype="int64"),
            np.ascontiguousarray(data.positions, dtype="double"),
            SUBSPACE_TOLERANCE,
            CHARACTER_TOLERANCE,
            IRREDUCIBILITY_TOLERANCE,
        )
        done = remaining[is_irreducible]
        eigenvalues[done] = vals[is_irreducible]
        eigenvectors[done] = vecs[is_irreducible]
        degenerate_ids[done] = ids[is_irreducible]
        remaining = remaining[~is_irreducible]
    if len(remaining) > 0:
        raise _get_irreducibility_error(qpoints[remaining])
    return eigenvalues, eigenvectors, degenerate_ids


def _run_modes(
    operations_list: list[list[LittleGroupOperation]],
    dynamical_matrices: Sequence[NDArray[np.cdouble]] | NDArray[np.cdouble],
    qpoints: Sequence[NDArray[np.double]] | NDArray[np.double],
    align: bool,
    lang: Literal["Python", "Rust"] = "Rust",
) -> list[_Modes]:
    """Return the modes of SymmetryAdaptedModes at q-points computed together.

    The steps of the class docstring are run for all the q-points stage by
    stage.  The matrices of all the q-points are diagonalized by a few calls
    of the solver of phonors, and BLAS is called only between these calls,
    not in a loop that also calls the solver.

    Y of step 1 is drawn with RANDOM_SEED.  For the q-points with a
    subspace that is not irreducible, steps 1-3 are run again with Y drawn
    with RANDOM_SEED + 1, RANDOM_SEED + 2, ..., up to MAX_RANDOM_MATRICES
    matrices Y in all.  A random Y gives a reducible subspace only by
    chance, so a failure with every Y means that the operations do not form
    a group to round-off.

    Each q-point uses the first Y that gives it irreducible subspaces, so
    its result does not depend on the other q-points computed with it.

    Parameters
    ----------
    operations_list : list of list of LittleGroupOperation
        Operations of the little group of each q-point, unitary ones first.
    dynamical_matrices : sequence of ndarray
        C-type dynamical matrix at each q-point.  They have the same number
        of bands, and there is at least one.
        Each has shape=(num_band, num_band), dtype=cdouble.
    qpoints : sequence of ndarray
        q-points, used only in the error message.
    align : bool
        Run step 5.
    lang : {"Python", "Rust"}, optional
        Passed to _eigh.  Default is "Rust".

    Returns
    -------
    list of _Modes
        Modes at each q-point.

    Raises
    ------
    RuntimeError
        When a subspace is not irreducible with any of the matrices Y.

    """
    num_qpoints = len(operations_list)
    num_band = len(dynamical_matrices[0])
    num_unitaries = [_get_num_unitary(operations) for operations in operations_list]
    decompositions: list[_IrreducibleDecomposition | None] = [None] * num_qpoints
    # D_sym does not depend on Y, and the one of the last attempt is kept.
    dm_syms: list[NDArray[np.cdouble] | None] = [None] * num_qpoints

    # Steps 1-3
    for attempt in range(MAX_RANDOM_MATRICES):
        undecomposed = [i for i, d in enumerate(decompositions) if d is None]
        if not undecomposed:
            break
        random_matrix = _get_random_hermitian_matrix(num_band, RANDOM_SEED + attempt)
        # X = <(Y + Y^dagger) / 2> for each q-point
        random_matrix_syms = []
        for i in undecomposed:
            random_matrix_sym, dm_syms[i] = _symmetrize(
                operations_list[i], np.array([random_matrix, dynamical_matrices[i]])
            )
            random_matrix_syms.append(random_matrix_sym)
        x_eigenpairs = _eigh(random_matrix_syms, lang=lang)
        for i, (x_vals, x_vecs) in zip(undecomposed, x_eigenpairs, strict=True):
            decompositions[i] = _get_irreducible_decomposition(
                operations_list[i], num_unitaries[i], x_vals, x_vecs
            )
    failed_qpoints = [
        q
        for q, decomposition in zip(qpoints, decompositions, strict=True)
        if decomposition is None
    ]
    if failed_qpoints:
        raise _get_irreducibility_error(failed_qpoints)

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
    eigenpairs = _eigh([block for blocks in blocks_list for block in blocks], lang=lang)

    # Rest of step 4 and steps 5 and 6
    modes_list = []
    start = 0
    for operations, num_unitary, irrep_types, bases in zip(
        operations_list, num_unitaries, irrep_types_list, bases_list, strict=True
    ):
        modes_list.append(
            _get_modes(
                operations,
                num_unitary,
                irrep_types,
                bases,
                eigenpairs[start : start + len(bases)],
                align,
            )
        )
        start += len(bases)
    return modes_list


def diagonalize_dynamical_matrices_by_symmetry(
    dynamical_matrices: NDArray[np.cdouble],
    qpoints: Sequence[Sequence[float]] | NDArray[np.double],
    primitive: PhonopyAtoms,
    primitive_symmetry: Symmetry,
    with_time_reversal: bool = True,
    nac_q_direction: Sequence[float] | NDArray[np.double] | None = None,
    lang: Literal["Python", "Rust"] = "Rust",
) -> tuple[NDArray[np.double], NDArray[np.cdouble], NDArray[np.int64]]:
    """Diagonalize dynamical matrices and give the degenerate sets by symmetry.

    The bands are in ascending order of eigenvalue, and the bands of each
    degenerate set are consecutive.

    At the q-points found by _has_trivial_little_group, every band is a set
    of its own, and the eigenvalues and eigenvectors are those of
    diagonalize_dynamical_matrices.  At the other q-points, steps 1-4 and 6
    of SymmetryAdaptedModes are run for all of them together, and the
    eigenvalues, eigenvectors and sets are those of SymmetryAdaptedModes,
    i.e., of D_sym of step 1.  Bands of different sets are told apart also
    when their eigenvalues agree to round-off.  The steps are run by
    phonors.run_symmetry_adapted_modes with lang="Rust", and by
    _run_modes with "Python".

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
    nac_q_direction : array_like or None, optional
        q-point direction d from Gamma-point in fractional coordinates of
        reciprocal basis vectors, with which the dynamical matrices at
        Gamma were built by DynamicalMatrixNAC.  At the q-points equivalent
        to Gamma, i.e., whose distance from the nearest reciprocal lattice
        point in Cartesian coordinates is below
        DynamicalMatrixNAC.Q_DIRECTION_TOLERANCE, the little group is that
        of q -> Gamma along d: S with d R^-1 = d, and S Theta with
        d R^-1 = -d.  This includes q = G, where the NAC term along d is
        also added.  A direction shorter than that tolerance is ignored,
        as by DynamicalMatrixNAC.  Default is None.
        shape=(3,)
    lang : {"Python", "Rust"}, optional
        With "Python", phonors is not used, and the steps and the
        eigensolver run in Python and NumPy.  Default is "Rust".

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
    data = _get_space_group_data(primitive, primitive_symmetry)
    is_unitary, is_antiunitary = _get_little_groups_of_qpoints(
        _qpoints, data.inverse_rotations, with_time_reversal, lang=lang
    )
    reciprocal_lattice = np.linalg.inv(primitive.cell)
    tolerance = DynamicalMatrixNAC.Q_DIRECTION_TOLERANCE
    if (
        nac_q_direction is not None
        and np.linalg.norm(reciprocal_lattice @ nac_q_direction) >= tolerance
    ):
        qpoints_from_gamma = _qpoints - np.rint(_qpoints)
        at_gamma = (
            np.linalg.norm(qpoints_from_gamma @ reciprocal_lattice.T, axis=1)
            < tolerance
        )
        is_unitary[at_gamma], is_antiunitary[at_gamma] = (
            _get_little_group_of_nac_q_direction(
                np.array(nac_q_direction, dtype="double"),
                data.inverse_rotations,
                with_time_reversal,
                lang=lang,
            )
        )
    is_trivial = _has_trivial_little_group(_qpoints, data, is_unitary, is_antiunitary)
    trivial = np.flatnonzero(is_trivial)
    nontrivial = np.flatnonzero(~is_trivial)

    eigenvalues = np.zeros((len(_qpoints), num_band), dtype="double")
    eigenvectors = np.zeros((len(_qpoints), num_band, num_band), dtype="cdouble")
    degenerate_ids = np.tile(np.arange(num_band, dtype="int64"), (len(_qpoints), 1))
    if len(trivial) > 0:
        vals, vecs = diagonalize_dynamical_matrices(
            dynamical_matrices[trivial], lang=lang
        )
        assert vecs is not None
        eigenvalues[trivial] = vals
        eigenvectors[trivial] = vecs
    use_rust = lang == "Rust"
    if len(nontrivial) > 0 and use_rust:
        (
            eigenvalues[nontrivial],
            eigenvectors[nontrivial],
            degenerate_ids[nontrivial],
        ) = _run_symmetry_adapted_modes_rust(
            _qpoints[nontrivial],
            dynamical_matrices[nontrivial],
            is_unitary[nontrivial],
            is_antiunitary[nontrivial],
            data,
        )
    elif len(nontrivial) > 0:
        operations_list = [
            _get_little_group_operations(
                _qpoints[i], data, is_unitary[i], is_antiunitary[i]
            )
            for i in nontrivial
        ]
        modes_list = _run_modes(
            operations_list,
            dynamical_matrices[nontrivial],
            _qpoints[nontrivial],
            align=False,
            lang=lang,
        )
        for i, modes in zip(nontrivial, modes_list, strict=True):
            eigenvalues[i] = modes.eigenvalues
            eigenvectors[i] = modes.eigenvectors
            for band_set in modes.degenerate_sets:
                degenerate_ids[i, band_set] = band_set[0]
    return eigenvalues, eigenvectors, degenerate_ids


def get_phonons_at_qpoints_by_symmetry(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    frequency_factor_to_THz: float,
    primitive_symmetry: Symmetry,
    nac_q_direction: NDArray[np.double] | None = None,
    lang: Literal["C", "Rust"] | None = None,
) -> tuple[NDArray[np.double], NDArray[np.cdouble], NDArray[np.int64]]:
    """Return frequencies, eigenvectors and degenerate ids at q-points.

    Counterpart of ``get_phonons_at_qpoints``.  The dynamical matrices built
    by ``get_dynamical_matrices_at_qpoints`` are diagonalized by
    ``diagonalize_dynamical_matrices_by_symmetry`` with time reversal, and
    the eigenvalues are converted to frequencies by sqrt(|eigenvalue|) *
    sign(eigenvalue) * frequency_factor_to_THz.

    Parameters
    ----------
    dm : DynamicalMatrix
        DynamicalMatrix instance of the primitive cell ``dm.primitive``.
    qpoints : ndarray
        q-points in reduced coordinates.  shape=(n_qpoints, 3)
    frequency_factor_to_THz : float
        Factor that converts sqrt of eigenvalues to frequencies in THz.
    primitive_symmetry : Symmetry
        Symmetry of ``dm.primitive``.
    nac_q_direction : ndarray, optional
        Passed to both ``get_dynamical_matrices_at_qpoints`` and
        ``diagonalize_dynamical_matrices_by_symmetry``.  Default is None.
    lang : {"C", "Rust"}, optional
        Backend of building the dynamical matrices; ``dm.lang`` when None
        (default).  They are diagonalized by phonors, as there is no C
        implementation.

    Returns
    -------
    frequencies : ndarray
        Frequencies in THz.  Imaginary frequencies are given as negative
        values.  shape=(n_qpoints, num_band), dtype='double'
    eigenvectors : ndarray
        Eigenvectors in columns.
        shape=(n_qpoints, num_band, num_band), dtype='cdouble'
    degenerate_ids : ndarray
        Each band has the smallest band index of its set.
        shape=(n_qpoints, num_band), dtype='int64'

    """
    dynamical_matrices = get_dynamical_matrices_at_qpoints(
        dm, qpoints, nac_q_direction=nac_q_direction, lang=lang
    )
    eigenvalues, eigenvectors, degenerate_ids = (
        diagonalize_dynamical_matrices_by_symmetry(
            dynamical_matrices,
            qpoints,
            dm.primitive,
            primitive_symmetry,
            with_time_reversal=True,
            nac_q_direction=nac_q_direction,
            lang="Rust",
        )
    )
    frequencies = (
        np.sqrt(np.abs(eigenvalues)) * np.sign(eigenvalues) * frequency_factor_to_THz
    )
    return frequencies, eigenvectors, degenerate_ids
