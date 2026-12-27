# SPDX-License-Identifier: BSD-3-Clause
"""API of mode Grueneisen parameter calculation."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from phonopy.api_phonopy import Phonopy
from phonopy.gruneisen.band_structure import GruneisenBandStructure
from phonopy.gruneisen.mesh import GruneisenMesh
from phonopy.harmonic.dynamical_matrix import DynamicalMatrix


class PhonopyGruneisen:
    """Class to calculate mode Grueneisen parameters."""

    def __init__(
        self,
        phonon: Phonopy,
        phonon_plus: Phonopy,
        phonon_minus: Phonopy,
        delta_strain: float | None = None,
    ) -> None:
        """Init method.

        Parameters
        ----------
        phonon, phonon_plus, phonon_minus : Phonopy
            Phonopy instances of the same crystal with different volumes,
            V_0, V_0 + dV, V_0 - dV.
        delta_strain : float, optional
            Default is None, which gives dV / V_0.

        """
        self._phonon = phonon
        self._phonon_plus = phonon_plus
        self._phonon_minus = phonon_minus
        self._delta_strain = delta_strain

        self._mesh: GruneisenMesh | None = None
        self._band_structure: GruneisenBandStructure | None = None

    @property
    def phonon(self) -> Phonopy:
        """Return Phonopy class instance at dV=0."""
        return self._phonon

    @property
    def mesh(self) -> GruneisenMesh | None:
        """Return the result of ``run_mesh``, or None before it is run."""
        return self._mesh

    @property
    def band_structure(self) -> GruneisenBandStructure | None:
        """Return the result of ``run_band_structure``, or None before it is run."""
        return self._band_structure

    def get_phonon(self) -> Phonopy:
        """Return the ``phonon`` property.

        .. deprecated::
            Use the ``phonon`` property instead.

        """
        # REMOVE-AT-V6
        warnings.warn(
            "PhonopyGruneisen.get_phonon() is deprecated and will be removed in "
            "phonopy v6.0. Use the phonon property instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.phonon

    def run_mesh(
        self,
        mesh: Sequence[int] | NDArray[np.int64],
        shift: Sequence[float] | NDArray[np.double] | None = None,
        is_time_reversal: bool = True,
        is_gamma_center: bool = False,
        is_mesh_symmetry: bool = True,
    ) -> GruneisenMesh:
        """Calculate mode Grueneisen parameters on a sampling mesh.

        Parameters
        ----------
        mesh : array_like
            Mesh numbers along the reciprocal basis vectors.
            shape=(3,), dtype='int64'
        shift : array_like, optional
            Shifts of the mesh along the reciprocal basis vectors with respect to
            neighboring grid points. 0.5 gives a half-grid shift.
            shape=(3,), dtype='double'. Default is None (no additional shift).
        is_time_reversal : bool, optional
            Whether time reversal symmetry is used to reduce the q-points.
            Default is True.
        is_gamma_center : bool, optional
            Whether the mesh is centered at the Gamma point. Default is False.
        is_mesh_symmetry : bool, optional
            Whether crystal symmetry is used to reduce the q-points. Default is
            True.

        Returns
        -------
        GruneisenMesh
            Its attributes are ``qpoints``, ``weights``, ``frequencies``,
            ``eigenvectors``, ``gruneisen``, and so on. The same object is also
            accessible through the ``mesh`` property.

        """
        dynmat, dynmat_plus, dynmat_minus = self._get_dynamical_matrices()
        # The symmetry of phonon_minus is used, because a strained crystal can
        # have lower symmetry than the crystal at dV=0.
        self._mesh = GruneisenMesh(
            dynmat,
            dynmat_plus,
            dynmat_minus,
            mesh,
            delta_strain=self._delta_strain,
            shift=shift,
            is_time_reversal=is_time_reversal,
            is_gamma_center=is_gamma_center,
            is_mesh_symmetry=is_mesh_symmetry,
            primitive_symmetry=self._phonon_minus.primitive_symmetry,
            factor=self._phonon.unit_conversion_factor,
        )
        return self._mesh

    def set_mesh(
        self,
        mesh: Sequence[int] | NDArray[np.int64],
        shift: Sequence[float] | NDArray[np.double] | None = None,
        is_time_reversal: bool = True,
        is_gamma_center: bool = False,
        is_mesh_symmetry: bool = True,
    ) -> bool:
        """Set sampling mesh.

        .. deprecated::
            Use ``run_mesh`` instead, which raises RuntimeError when force
            constants are not set.

        """
        # REMOVE-AT-V6
        warnings.warn(
            "PhonopyGruneisen.set_mesh() is deprecated and will be removed in "
            "phonopy v6.0. Use run_mesh() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        for phonon in (self._phonon, self._phonon_plus, self._phonon_minus):
            if phonon.dynamical_matrix is None:
                print("Warning: Dynamical matrix has not yet built.")
                return False

        self.run_mesh(
            mesh,
            shift=shift,
            is_time_reversal=is_time_reversal,
            is_gamma_center=is_gamma_center,
            is_mesh_symmetry=is_mesh_symmetry,
        )
        return True

    def get_mesh(
        self,
    ) -> (
        tuple[
            NDArray[np.double],
            NDArray[np.int64],
            NDArray[np.double],
            NDArray[np.cdouble],
            NDArray[np.double],
        ]
        | None
    ):
        """Return mode Grueneisen parameters calculated on sampling mesh.

        .. deprecated::
            Use the attributes of the object that ``run_mesh`` returns.

        """
        # REMOVE-AT-V6
        warnings.warn(
            "PhonopyGruneisen.get_mesh() is deprecated and will be removed in "
            "phonopy v6.0. Use the attributes of the mesh property instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self._mesh is None:
            return None
        else:
            return (
                self._mesh.qpoints,
                self._mesh.weights,
                self._mesh.frequencies,
                self._mesh.eigenvectors,
                self._mesh.gruneisen,
            )

    def write_yaml_mesh(
        self, filename: str | os.PathLike = "gruneisen_mesh.yaml"
    ) -> None:
        """Write mesh sampling calculation results to file in yaml."""
        if self._mesh is None:
            raise RuntimeError("Mesh has not been set.")
        self._mesh.write_yaml(filename=filename)

    def write_hdf5_mesh(
        self, filename: str | os.PathLike = "gruneisen_mesh.hdf5"
    ) -> None:
        """Write mesh sampling calculation results to file in hdf5."""
        if self._mesh is None:
            raise RuntimeError("Mesh has not been set.")

        self._mesh.write_hdf5(filename=filename)

    def plot_mesh(
        self,
        cutoff_frequency: float | None = None,
        color_scheme: str | None = None,
        marker: str = "o",
        markersize: float | None = None,
    ) -> Any:
        """Return pyplot of mesh sampling calculation results."""
        import matplotlib.pyplot as plt

        if self._mesh is None:
            raise RuntimeError("Mesh has not been set.")

        fig, ax = plt.subplots()
        ax.xaxis.set_ticks_position("both")
        ax.yaxis.set_ticks_position("both")
        ax.xaxis.set_tick_params(which="both", direction="in")
        ax.yaxis.set_tick_params(which="both", direction="in")
        self._mesh.plot(
            plt,
            cutoff_frequency=cutoff_frequency,
            color_scheme=color_scheme,
            marker=marker,
            markersize=markersize,
        )
        return plt

    def run_band_structure(
        self,
        paths: Sequence[Sequence[Sequence[float]]] | Sequence[NDArray[np.double]],
    ) -> GruneisenBandStructure:
        """Calculate mode Grueneisen parameters along band paths.

        Parameters
        ----------
        paths : list of array_like
            Sets of q-points of the band paths. The number of q-points can differ
            between paths. The shape of each array is ``(qpoints, 3)``.

        Returns
        -------
        GruneisenBandStructure
            Its attributes are ``qpoints``, ``distances``, ``frequencies``,
            ``eigenvectors``, ``gruneisen``, and so on, each of which is a list
            with one array for each path. The same object is also accessible
            through the ``band_structure`` property.

        """
        dynmat, dynmat_plus, dynmat_minus = self._get_dynamical_matrices()
        self._band_structure = GruneisenBandStructure(
            paths,
            dynmat,
            dynmat_plus,
            dynmat_minus,
            delta_strain=self._delta_strain,
            factor=self._phonon.unit_conversion_factor,
        )
        return self._band_structure

    def set_band_structure(
        self,
        bands: Sequence[Sequence[Sequence[float]]] | Sequence[NDArray[np.double]],
    ) -> None:
        """Set band structure paths.

        .. deprecated::
            Use ``run_band_structure`` instead.

        """
        # REMOVE-AT-V6
        warnings.warn(
            "PhonopyGruneisen.set_band_structure() is deprecated and will be "
            "removed in phonopy v6.0. Use run_band_structure() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.run_band_structure(bands)

    def get_band_structure(
        self,
    ) -> tuple[
        list[NDArray[np.double]],
        list[NDArray[np.double]],
        list[NDArray[np.double]],
        list[NDArray[np.cdouble]],
        list[NDArray[np.double]],
    ]:
        """Return band structure calculation results.

        .. deprecated::
            Use the attributes of the object that ``run_band_structure`` returns.

        """
        # REMOVE-AT-V6
        warnings.warn(
            "PhonopyGruneisen.get_band_structure() is deprecated and will be "
            "removed in phonopy v6.0. Use the attributes of the band_structure "
            "property instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._assert_band_structure()
        assert self._band_structure is not None

        band = self._band_structure
        return (
            band.qpoints,
            band.distances,
            band.frequencies,
            band.eigenvectors,
            band.gruneisen,
        )

    def write_yaml_band_structure(
        self, filename: str | os.PathLike = "gruneisen_band.yaml"
    ) -> None:
        """Write band structure calculation results to file in yaml."""
        self._assert_band_structure()
        assert self._band_structure is not None
        self._band_structure.write_yaml(filename=filename)

    def plot_band_structure(
        self, epsilon: float | None = 1e-4, color_scheme: str | None = None
    ) -> Any:
        """Return pyplot of band structure calculation results."""
        import matplotlib.pyplot as plt

        self._assert_band_structure()
        assert self._band_structure is not None

        fig, axarr = plt.subplots(2, 1)
        for ax in axarr:
            ax.xaxis.set_ticks_position("both")
            ax.yaxis.set_ticks_position("both")
            ax.xaxis.set_tick_params(which="both", direction="in")
            ax.yaxis.set_tick_params(which="both", direction="in")
        self._band_structure.plot(axarr, epsilon=epsilon, color_scheme=color_scheme)
        return plt

    def _get_dynamical_matrices(
        self,
    ) -> tuple[DynamicalMatrix, DynamicalMatrix, DynamicalMatrix]:
        """Return dynamical matrices at dV=0, +dV, and -dV."""
        dynmat = self._phonon.dynamical_matrix
        dynmat_plus = self._phonon_plus.dynamical_matrix
        dynmat_minus = self._phonon_minus.dynamical_matrix
        if dynmat is None or dynmat_plus is None or dynmat_minus is None:
            raise RuntimeError("Dynamical matrix has not yet built.")
        return dynmat, dynmat_plus, dynmat_minus

    def _assert_band_structure(self) -> None:
        if self._band_structure is None:
            raise RuntimeError("Band structure has not been set.")
