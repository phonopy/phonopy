# SPDX-License-Identifier: BSD-3-Clause
"""Group velocity calculation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, get_phonons_at_qpoints
from phonopy.phonon.degeneracy import delta_dynamical_matrix, lift_degeneracy
from phonopy.physical_units import get_physical_units
from phonopy.structure.symmetry import Symmetry
from phonopy.utils import similarity_transformation


def get_little_group_projector(
    q: Sequence[float] | NDArray[np.double],
    reciprocal_operations: NDArray[np.int64],
    rotations_cartesian: NDArray[np.double],
    tolerance: float = 1e-5,
) -> NDArray[np.double]:
    """Return the mean of the Cartesian matrices of the little group of q.

    An operation R is in the little group when R q = q within ``tolerance``
    for q reduced to [-1/2, 1/2] by ``np.rint``.  The operations that map q
    to q + G with G != 0 on the boundary of the Brillouin zone are therefore
    not taken.  The mean is the projector onto the vectors invariant under the
    little group.  A vector v at q, such as a group velocity, is projected by
    ``projector @ v``.

    Parameters
    ----------
    q : array_like
        q-point in reduced coordinates.  shape=(3,)
    reciprocal_operations : ndarray
        Operations on q-points in reduced coordinates.
        shape=(num_ops, 3, 3), dtype='int64'
    rotations_cartesian : ndarray
        Cartesian matrices of the same operations in the same order.
        shape=(num_ops, 3, 3), dtype='double'
    tolerance : float, optional
        Tolerance of R q = q in reduced coordinates.  Default is 1e-5.

    Returns
    -------
    ndarray
        shape=(3, 3), dtype='double'

    """
    q_reduced = np.asarray(q, dtype="double")
    q_reduced = q_reduced - np.rint(q_reduced)
    diff = q_reduced - np.asarray(reciprocal_operations) @ q_reduced
    is_little = (np.abs(diff) < tolerance).all(axis=1)
    return np.asarray(rotations_cartesian, dtype="double")[is_little].mean(axis=0)


def get_dynamical_matrix_derivatives(
    dynamical_matrix: DynamicalMatrix,
    qpoints: NDArray[np.double],
    q_length: float | None = None,
) -> NDArray[np.cdouble]:
    """Return derivatives of dynamical matrices at q-points.

    The derivatives with respect to the Cartesian components of q are
    returned.  The derivative along a Cartesian direction n is
    ``np.einsum("a,qaij->qij", n, derivatives)``.

    The arrays of all q-points are allocated at once.  Call this before a
    loop over q-points that calls BLAS, so that kernels of phonors are not
    called in that loop.

    Parameters
    ----------
    dynamical_matrix : DynamicalMatrix
        Dynamical matrix class instance.
    qpoints : ndarray
        q-points in reduced coordinates.  shape=(num_qpoints, 3)
    q_length : float, optional
        When set, the derivatives are approximated by central finite
        differences (D(q + dq) - D(q - dq)) / (2 q_length), where dq is
        q_length along each Cartesian axis.  Default is None, which selects
        the analytical derivatives.

    Returns
    -------
    ndarray
        shape=(num_qpoints, 3, num_band, num_band), dtype='cdouble'

    """
    if q_length is not None:
        return _get_finite_differences(dynamical_matrix, qpoints, q_length)
    derivative = DerivativeOfDynamicalMatrix(
        dynamical_matrix, lang=dynamical_matrix.lang
    )
    return derivative.run_at_qpoints(qpoints)


def _get_finite_differences(
    dynamical_matrix: DynamicalMatrix,
    qpoints: NDArray[np.double],
    q_length: float,
) -> NDArray[np.cdouble]:
    """Return central finite differences of dynamical matrices.

    See ``get_dynamical_matrix_derivatives``.  The steps along the Cartesian
    axes are converted to reduced coordinates by dq = L dq_cart, where the
    rows of L are the basis vectors of the primitive cell.

    """
    dq_reduced = dynamical_matrix.primitive.cell @ (np.eye(3) * q_length)
    return np.array(
        [
            [
                delta_dynamical_matrix(q, dq, dynamical_matrix) / (2 * q_length)
                for dq in dq_reduced.T
            ]
            for q in qpoints
        ],
        dtype="cdouble",
        order="C",
    )


class GroupVelocity:
    r"""Class to calculate group velocities of phonons.

    d omega   ----
    ------- = \  / omega
    d q        \/q

    Gradient of omega in reciprocal space, which is calculated here by

       1             d D(q)
    ------- <e(q,nu)|------|e(q,nu)>
    2 omega           d q

    Attributes
    ----------
    group_velocity : ndarray
        Group velocities at q-points.
        shape=(q-points, num_band, 3), dtype='double', order='C'
    q_length : float or None
        Distance in reciprocal space used to calculate finite difference of
        dynamcial matrix.  None selects the analytical derivative.

    """

    def __init__(
        self,
        dynamical_matrix: DynamicalMatrix,
        q_length: float | None = None,
        symmetry: Symmetry | None = None,
        frequency_factor_to_THz: float | None = None,
        cutoff_frequency: float = 1e-4,
    ) -> None:
        """Init method.

        dynamical_matrix : DynamicalMatrix
            Dynamical matrix class instance.
        q_length : float, optional
            When set, the dynamical-matrix derivative is approximated by a
            central finite difference ``D(q + q_length) - D(q - q_length)``.
            Default is None, which selects the analytical derivative via
            ``DerivativeOfDynamicalMatrix`` (including Gonze-Lee NAC, since
            the dipole-dipole derivative kernel is now available).
        symmetry : Symmetry
            This is used to symmetrize group velocity at each q-points.
            Default is None, which means no symmetrization.
        frequency_factor_to_THz : float
            Unit conversion factor to convert to THz. Default is VaspToTHz.
        cutoff_frequency : float
            Group velocity is set zero if phonon frequency is below this value.

        """
        self._dynmat = dynamical_matrix
        self._reciprocal_lattice: NDArray[np.double] = np.linalg.inv(
            dynamical_matrix.primitive.cell
        )  # type: ignore
        self.q_length = q_length

        self._symmetry = symmetry
        if symmetry is not None:
            # Rotations of q in reduced coordinates and of v in Cartesian.
            self._reciprocal_ops = symmetry.reciprocal_operations
            self._reciprocal_ops_cart = np.array(
                [
                    similarity_transformation(self._reciprocal_lattice, r)
                    for r in self._reciprocal_ops
                ],
                dtype="double",
            )
        if frequency_factor_to_THz is None:
            self._factor = get_physical_units().DefaultToTHz
        else:
            self._factor = frequency_factor_to_THz
        self._cutoff_frequency = cutoff_frequency

        self._lifting_direction = self._get_lifting_direction(None)

        self._group_velocities: NDArray[np.double] | None = None

    def run(
        self,
        q_points: Sequence[Sequence[float]]
        | Sequence[NDArray[np.double]]
        | NDArray[np.double],
        perturbation: Sequence[float] | NDArray[np.double] | None = None,
        degeneracy_lifting_direction: Sequence[float]
        | NDArray[np.double]
        | None = None,
    ) -> None:
        """Group velocities are computed at q-points.

        Calculated group velocities are stored in self._group_velocities.

        Parameters
        ----------
        q_points : array-like
            List of q-points such as [[0, 0, 0], [0.1, 0.2, 0.3], ...].
        perturbation : array-like, optional
            Deprecated.  Use ``degeneracy_lifting_direction``.
        degeneracy_lifting_direction : array-like, optional
            Direction in reduced coordinates of the reciprocal lattice used to
            choose eigenvectors of degenerate bands.  In each degenerate
            subspace, the eigenvectors are rotated to diagonalize the
            derivative of the dynamical matrix along this direction.  Only the
            direction is used.  When None, the direction (1, 2, 3) in
            Cartesian coordinates is used.  ``shape=(3,)``.

        """
        degeneracy_lifting_direction = self._handle_deprecated_perturbation(
            perturbation, degeneracy_lifting_direction
        )
        self._lifting_direction = self._get_lifting_direction(
            degeneracy_lifting_direction
        )

        qpoints = np.array(q_points, dtype="double")
        if len(qpoints) == 0:
            self._group_velocities = np.array([], dtype="double")
            return

        freqs, eigvecs = get_phonons_at_qpoints(self._dynmat, qpoints, self._factor)
        assert eigvecs is not None
        dD_cart = get_dynamical_matrix_derivatives(
            self._dynmat, qpoints, q_length=self.q_length
        )
        dD_lifting = np.einsum("a,qaij->qij", self._lifting_direction, dD_cart)
        gv = np.array(
            [
                self._calculate_group_velocity_at_q(
                    freqs_at_q, eigvecs_at_q, dD_lifting_at_q, dD_cart_at_q
                )
                for freqs_at_q, eigvecs_at_q, dD_lifting_at_q, dD_cart_at_q in zip(
                    freqs, eigvecs, dD_lifting, dD_cart, strict=True
                )
            ],
            dtype="double",
            order="C",
        )
        if self._symmetry is not None:
            gv = self._symmetrize_group_velocities(gv, qpoints)
        self._group_velocities = gv

    @property
    def group_velocities(self) -> NDArray[np.double] | None:
        """Return group velocities."""
        return self._group_velocities

    def _calculate_group_velocity_at_q(
        self,
        freqs: NDArray[np.double],
        eigvecs: NDArray[np.cdouble],
        dD_lifting: NDArray[np.cdouble],
        dD_cart: NDArray[np.cdouble],
    ) -> NDArray[np.double]:
        """Return group velocities at a q-point.

        dD_cart is that of ``get_dynamical_matrix_derivatives`` at this
        q-point, and dD_lifting is the derivative along
        self._lifting_direction.

        """
        gv = np.zeros((len(freqs), 3), dtype="double", order="C")

        # Degenerate eigenvectors are rotated by the derivative along
        # self._lifting_direction so that their group velocities along the
        # Cartesian directions are well defined.
        _, rot_eigvecs = lift_degeneracy(freqs, eigvecs, dD_lifting)
        for i, dD in enumerate(dD_cart):
            gv[:, i] = (rot_eigvecs.conj() * (dD @ rot_eigvecs)).sum(axis=0).real

        for i, f in enumerate(freqs):
            if f > self._cutoff_frequency:
                gv[i, :] *= self._factor**2 / f / 2
            else:
                gv[i, :] = 0

        return gv

    def _symmetrize_group_velocities(
        self, gv: NDArray[np.double], qpoints: NDArray[np.double]
    ) -> NDArray[np.double]:
        """Symmetrize group velocities by the little group of each q-point.

        gv : shape=(qpoints, bands, 3)
        qpoints : shape=(qpoints, 3)

        """
        assert self._symmetry is not None
        projectors = np.array(
            [
                get_little_group_projector(
                    q,
                    self._reciprocal_ops,
                    self._reciprocal_ops_cart,
                    tolerance=self._symmetry.tolerance,
                )
                for q in qpoints
            ]
        )
        return gv @ projectors.transpose(0, 2, 1)

    def _handle_deprecated_perturbation(
        self,
        perturbation: Sequence[float] | NDArray[np.double] | None,
        degeneracy_lifting_direction: Sequence[float] | NDArray[np.double] | None,
    ) -> Sequence[float] | NDArray[np.double] | None:
        """Return degeneracy_lifting_direction given by either argument of run.

        REMOVE-AT-V5: perturbation is removed, and so is this method.

        """
        if perturbation is None:
            return degeneracy_lifting_direction
        if degeneracy_lifting_direction is not None:
            raise ValueError(
                "perturbation and degeneracy_lifting_direction cannot be given "
                "together."
            )
        warnings.warn(
            "perturbation is deprecated. Use degeneracy_lifting_direction.",
            DeprecationWarning,
            stacklevel=3,
        )
        return perturbation

    def _get_lifting_direction(
        self,
        degeneracy_lifting_direction: Sequence[float] | NDArray[np.double] | None,
    ) -> NDArray[np.double]:
        """Return the Cartesian unit vector along which degeneracy is lifted.

        degeneracy_lifting_direction :
            Direction in reduced coordinates of the reciprocal lattice. With
            None, an arbitrary direction that breaks the symmetry is used.

        """
        if degeneracy_lifting_direction is None:
            direction = np.array([1, 2, 3], dtype="double")
        else:
            direction = np.dot(self._reciprocal_lattice, degeneracy_lifting_direction)
        return direction / np.linalg.norm(direction)
