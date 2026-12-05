# SPDX-License-Identifier: BSD-3-Clause
"""Calculate group velocity matrix."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from phonopy.harmonic.derivative_dynmat import DerivativeOfDynamicalMatrix
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, get_phonons_at_qpoints
from phonopy.phonon.degeneracy import lift_degeneracy
from phonopy.phonon.group_velocity import (
    get_dynamical_matrix_derivatives,
    get_little_group_projector,
)
from phonopy.physical_units import get_physical_units


class VelocityMatrix:
    """Class to calculate group velocities matrices of phonons.

     v_qjj' = 1/(2*sqrt(omega_qj*omega_qj')) * <e(q,j)|dD/dq|e(q,j')>

    Within a set of degenerate bands, the velocity matrix depends on the
    choice of the eigenvectors, which is left to the caller: the eigenvectors
    are given to ``run``, or are those of the eigensolver.  Sums of
    V^a_jj' conj(V^b_jj') over j and j' in sets of degenerate bands do not
    depend on the choice.

    Attributes
    ----------
    velocity_matrices : ndarray

    """

    def __init__(
        self,
        dynamical_matrix: DynamicalMatrix,
        q_length: float | None = None,
        rotations_cartesian: NDArray[np.double] | None = None,
        reciprocal_operations: NDArray[np.int64] | None = None,
        frequency_factor_to_THz: float | None = None,
        cutoff_frequency: float = 1e-4,
    ) -> None:
        """Init method.

        Parameters
        ----------
        dynamical_matrix : DynamicalMatrix
            Dynamical matrix class instance.
        q_length : float, optional
            See ``GroupVelocity``.
        rotations_cartesian : ndarray, optional
            Deprecated.  Used only by the deprecated ``group_velocities``.
        reciprocal_operations : ndarray, optional
            Deprecated.  Used only by the deprecated ``group_velocities``.
        frequency_factor_to_THz : float, optional
            See ``GroupVelocity``.
        cutoff_frequency : float, optional
            Rows and columns of bands with frequencies at or below this value
            are set zero.

        """
        self._dynmat = dynamical_matrix
        self._ddm: DerivativeOfDynamicalMatrix | None = None
        self.q_length = q_length
        if frequency_factor_to_THz is None:
            self._factor = get_physical_units().DefaultToTHz
        else:
            self._factor = frequency_factor_to_THz
        self._cutoff_frequency = cutoff_frequency

        # REMOVE-AT-V5: rotations_cartesian and reciprocal_operations.
        if rotations_cartesian is not None or reciprocal_operations is not None:
            warnings.warn(
                "rotations_cartesian and reciprocal_operations of VelocityMatrix "
                "are deprecated. Project group velocities by "
                "get_little_group_projector in phonopy.phonon.group_velocity.",
                DeprecationWarning,
                stacklevel=2,
            )
        self._reciprocal_operations = reciprocal_operations
        self._rotations_cartesian = rotations_cartesian
        self._q_points: NDArray[np.double] | None = None

        self._velocity_matrices: NDArray[np.cdouble] | None = None

    def run(
        self,
        q_points: Sequence[Sequence[float]]
        | Sequence[NDArray[np.double]]
        | NDArray[np.double],
        perturbation: Sequence[float] | NDArray[np.double] | None = None,
        degeneracy_lifting_direction: Sequence[float]
        | NDArray[np.double]
        | None = None,
        *,
        frequencies: NDArray[np.double] | None = None,
        eigenvectors: NDArray[np.cdouble] | None = None,
    ) -> None:
        """Run group velocity matrix calculate at q-points.

        Calculated group velocities are stored in
        self._velocity_matrices.

        Parameters
        ----------
        q_points : array-like
            List of q-points such as [[0, 0, 0], [0.1, 0.2, 0.3], ...].
        perturbation : array-like, optional
            Deprecated.
        degeneracy_lifting_direction : array-like, optional
            Deprecated.  Direction in reduced coordinates of the reciprocal
            lattice along which the eigenvectors of degenerate bands are
            rotated as in ``GroupVelocity.run``.  Without it, the eigenvectors
            are not rotated.
        frequencies : ndarray, optional
            Frequencies in THz at the q-points, given together with
            ``eigenvectors``.  Without them, the dynamical matrices at the
            q-points are diagonalized.
            shape=(num_qpoints, num_band), dtype='double'
        eigenvectors : ndarray, optional
            Eigenvectors in columns of the dynamical matrices at the
            q-points, given together with ``frequencies``.
            shape=(num_qpoints, num_band, num_band), dtype='cdouble'

        """
        # REMOVE-AT-V5: perturbation and degeneracy_lifting_direction.
        if perturbation is not None or degeneracy_lifting_direction is not None:
            if perturbation is not None and degeneracy_lifting_direction is not None:
                raise ValueError(
                    "perturbation and degeneracy_lifting_direction cannot be "
                    "given together."
                )
            warnings.warn(
                "perturbation and degeneracy_lifting_direction of "
                "VelocityMatrix.run are deprecated. Give eigenvectors in the "
                "basis of choice.",
                DeprecationWarning,
                stacklevel=2,
            )
            if degeneracy_lifting_direction is None:
                degeneracy_lifting_direction = perturbation
            assert degeneracy_lifting_direction is not None
            lifting_direction = np.linalg.inv(self._dynmat.primitive.cell) @ np.asarray(
                degeneracy_lifting_direction, dtype="double"
            )
            lifting_direction /= np.linalg.norm(lifting_direction)
        else:
            lifting_direction = None

        if (frequencies is None) != (eigenvectors is None):
            raise ValueError("frequencies and eigenvectors must be given together.")

        _q_points = np.asarray(q_points, dtype="double")
        self._q_points = _q_points
        if len(_q_points) == 0:
            self._velocity_matrices = np.array([], dtype="cdouble")
            return

        if frequencies is None or eigenvectors is None:
            freqs, _eigvecs = get_phonons_at_qpoints(
                self._dynmat, _q_points, self._factor
            )
            assert _eigvecs is not None
            eigvecs = _eigvecs
        else:
            freqs = np.asarray(frequencies, dtype="double")
            eigvecs = np.asarray(eigenvectors, dtype="cdouble")
            num_band = len(self._dynmat.primitive) * 3
            if freqs.shape != (len(_q_points), num_band) or eigvecs.shape != (
                len(_q_points),
                num_band,
                num_band,
            ):
                raise ValueError(
                    "Shapes of frequencies and eigenvectors do not match the "
                    "q-points and the number of bands."
                )
        dD_lifting, dD_cart = get_dynamical_matrix_derivatives(
            self._dynmat,
            _q_points,
            q_length=self._q_length,
            derivative=self._ddm,
            lifting_direction=lifting_direction,
        )
        if dD_lifting is None:
            vm = [
                self._calculate_velocity_matrix_at_q(f, e, dD)
                for f, e, dD in zip(freqs, eigvecs, dD_cart, strict=True)
            ]
        else:
            # REMOVE-AT-V5: the deprecated lifting of degeneracy.
            vm = [
                self._calculate_velocity_matrix_at_q(
                    f, lift_degeneracy(f, e, dD_l)[1], dD
                )
                for f, e, dD_l, dD in zip(
                    freqs, eigvecs, dD_lifting, dD_cart, strict=True
                )
            ]
        self._velocity_matrices = np.array(vm, dtype="cdouble", order="C")

    @property
    def q_length(self) -> float | None:
        """Setter and getter of q_length.

        None selects the analytical derivative of the dynamical matrix.
        ``DerivativeOfDynamicalMatrix`` is created when it is selected for
        the first time and is kept for later use.

        """
        return self._q_length

    @q_length.setter
    def q_length(self, q_length: float | None) -> None:
        self._q_length = q_length
        if q_length is None and self._ddm is None:
            self._ddm = DerivativeOfDynamicalMatrix(
                self._dynmat, lang=self._dynmat.lang
            )

    @property
    def velocity_matrices(self) -> NDArray[np.cdouble] | None:
        """Return group velocity matrices.

        Returns
        -------
        velocity_matrices : ndarray
            shape=(q-points, 3, num_band, num_band), order='C'
            dtype=complex that is "c%d" % (np.dtype('double').itemsize * 2)

        """
        return self._velocity_matrices

    @property
    def group_velocities(self) -> NDArray[np.double] | None:
        """Return group velocities.

        Deprecated.  The real parts of the diagonal elements of the velocity
        matrices are projected by ``get_little_group_projector``.  For
        degenerate bands, they depend on the basis of the eigenvectors.

        REMOVE-AT-V5: this property is removed.

        """
        warnings.warn(
            "VelocityMatrix.group_velocities is deprecated. Use GroupVelocity, "
            "or project the diagonal of velocity_matrices in the basis of "
            "choice by get_little_group_projector in phonopy.phonon.group_velocity.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._velocity_matrices is None or self._q_points is None:
            return None
        if len(self._q_points) == 0:
            return np.array([], dtype="double")
        if self._reciprocal_operations is None or self._rotations_cartesian is None:
            raise RuntimeError(
                "group_velocities requires rotations_cartesian and "
                "reciprocal_operations."
            )
        return np.array(
            [
                np.einsum("aii->ia", vm_at_q).real
                @ get_little_group_projector(
                    q, self._reciprocal_operations, self._rotations_cartesian
                ).T
                for vm_at_q, q in zip(
                    self._velocity_matrices, self._q_points, strict=True
                )
            ],
            dtype="double",
            order="C",
        )

    def _calculate_velocity_matrix_at_q(
        self,
        freqs: NDArray[np.double],
        eigvecs: NDArray[np.cdouble],
        dD_cart: NDArray[np.cdouble],
    ) -> NDArray[np.cdouble]:
        """Return velocity matrices at a q-point.

        dD_cart is that of ``get_dynamical_matrix_derivatives`` at this
        q-point.

        """
        mask = freqs > self._cutoff_frequency
        scale = np.zeros_like(freqs)
        scale[mask] = 1 / np.sqrt(2 * freqs[mask])
        scaled_eigvecs = eigvecs * scale

        vm = np.zeros((3,) + eigvecs.shape, dtype="cdouble", order="C")
        for i, dD in enumerate(dD_cart):
            vm[i] = scaled_eigvecs.T.conj() @ dD @ scaled_eigvecs

        return self._hermitian_velocity_matrix(vm) * self._factor**2

    def _hermitian_velocity_matrix(
        self, vm: NDArray[np.cdouble]
    ) -> NDArray[np.cdouble]:
        vm = (vm + vm.transpose(0, 2, 1).conj()) / 2
        return vm
