# SPDX-License-Identifier: BSD-3-Clause
"""Phonon band structure module."""

from __future__ import annotations

import gzip
import lzma
import os
from collections.abc import Sequence
from typing import IO, Any, Literal, TypedDict

import h5py
import numpy as np
import yaml
from numpy.typing import NDArray

from phonopy.harmonic.dynamical_matrix import DynamicalMatrix, DynamicalMatrixNAC
from phonopy.phonon.group_velocity import GroupVelocity
from phonopy.phonon.symmetry_adapted_modes import (
    diagonalize_dynamical_matrices_by_symmetry,
    is_symmetry_adapted_available,
)
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.symmetry import Symmetry


class BandStructureDict(TypedDict):
    """Return type of Phonopy.get_band_structure_dict."""

    qpoints: list[NDArray[np.double]]
    distances: list[NDArray[np.double]]
    frequencies: list[NDArray[np.double]] | None
    eigenvectors: list[NDArray[np.cdouble]] | None
    group_velocities: list[NDArray[np.double]] | None


class BandPlot:
    """Band structure plotting class.

    This class adds band structure plots to Matplotlib axes.

    Attributes
    ----------
    xscale : float
        This is used to scale the plot shape to be nicer. The value
        can be computed using set_xscale as default, which is simply:

            xscale = max_freq / max_dist * 1.5

    """

    def __init__(self, axs: Any):
        """Init method.

        Parameters
        ----------
        axs : Matplotlib axes of ImageGrid, optional
            axs = ImageGrid(fig, 111, nrows_ncols=(1, n), ...)

        """
        self._axs = axs
        self._xscale: float | None = None
        self._decorated = False

    @property
    def xscale(self) -> float:
        """Return xscale."""
        if self._xscale is None:
            raise RuntimeError("Run plot() or set_xscale_from_data() first.")
        return self._xscale

    @xscale.setter
    def xscale(self, value: float):
        """Set xscale."""
        self._xscale = value

    def plot(
        self,
        distances: list[NDArray[np.double]],
        frequencies: list[NDArray[np.double]],
        path_connections: list[bool],
        fmt: str | None = None,
        label: str | None = None,
    ) -> None:
        """Plot one band structure.

        If ``labels`` is given, decoration such as horizontal line at freq=0,
        x-label, y-label, and tics are set, which should be done only once.

        distances : list of ndarray
            Distances in reciprocal space.
            See the detail in docstring of Phonopy.get_band_structure_dict.
        frequencies : list of ndarray
            Phonon frequencies.
            See the detail in docstring of Phonopy.get_band_structure_dict.
        path_connections : list of ndarray
            This describes band segments are connected or not.
            See the detail in docstring of Phonopy.run_band_structure.
        fmt : str, optional
            Matplotlib format strings. Default is None, which is equivalent to
            'r-'.
        label : str, optional
            Label attached to band structure.

        """
        if fmt is None:
            _fmt = "r-"
        else:
            _fmt = fmt

        if self._xscale is None:
            self.set_xscale_from_data(frequencies, distances)
        assert self._xscale is not None

        count = 0
        distances_scaled = [d * self._xscale for d in distances]
        for i, (d, f, c) in enumerate(
            zip(distances_scaled, frequencies, path_connections, strict=True)
        ):
            ax = self._axs[count]
            if i == 0 and label is not None:
                curves = ax.plot(d, f, _fmt, linewidth=1)
                curves[0].set_label(label)
                ax.legend()
            else:
                ax.plot(d, f, _fmt, linewidth=1)
            if not c:
                count += 1

    def set_xscale_from_data(
        self,
        frequencies: Sequence[NDArray[np.double]],
        distances: Sequence[NDArray[np.double]],
    ) -> None:
        """Set xscale from data."""
        max_freq = max([np.max(fq) for fq in frequencies])
        max_dist = distances[-1][-1]
        self._xscale = max_freq / max_dist * 1.5

    def decorate(
        self,
        labels: Sequence[str] | None,
        path_connections: Sequence[bool],
        frequencies: Sequence[NDArray[np.double]],
        distances: Sequence[NDArray[np.double]],
        ylabel: str | None = None,
    ) -> None:
        """Decorate plots.

        Parameters
        ----------
        labels : List of str, optional
            Labels of special points.
            See the detail in docstring of Phonopy.run_band_structure.

        """
        if self._decorated:
            raise RuntimeError("Already BandPlot instance is decorated.")
        else:
            self._decorated = True

        if self._xscale is None:
            self.set_xscale_from_data(frequencies, distances)
        assert self._xscale is not None

        distances_scaled = [d * self._xscale for d in distances]

        # T T T F F -> [[0, 3], [4, 4]]
        lefts = [0]
        rights = []
        for i, c in enumerate(path_connections):
            if not c:
                lefts.append(i + 1)
                rights.append(i)
        lefts.pop(-1)
        seg_indices = [
            list(range(lft, rgt + 1)) for lft, rgt in zip(lefts, rights, strict=True)
        ]
        special_points = []
        for indices in seg_indices:
            pts = [distances_scaled[i][0] for i in indices]
            pts.append(distances_scaled[indices[-1]][-1])
            special_points.append(pts)

        if ylabel is not None:
            self._axs[0].set_ylabel(ylabel)
        else:
            self._axs[0].set_ylabel("Frequency")
        l_count = 0
        for ax, spts in zip(self._axs, special_points, strict=True):
            ax.xaxis.set_ticks_position("both")
            ax.yaxis.set_ticks_position("both")
            ax.xaxis.set_tick_params(which="both", direction="in")
            ax.yaxis.set_tick_params(which="both", direction="in")
            ax.set_xlim(spts[0], spts[-1])
            ax.set_xticks(spts)
            if labels is None:
                ax.set_xticklabels(
                    [
                        "",
                    ]
                    * len(spts)
                )
            else:
                ax.set_xticklabels(labels[l_count : (l_count + len(spts))])
                l_count += len(spts)
            ax.plot(
                [spts[0], spts[-1]], [0, 0], linestyle=":", linewidth=0.5, color="b"
            )


class BandStructure:
    """Class for phonons of q-poitns along reciprocal space paths.

    Note
    ----
    Numbers of qpoints on paths can be different, therefore qpoints of
    paths are stored in a list.

    Attributes
    ----------
    distances: list of ndarray
        Distances in reciprocal space made by summing up distances of
        neighboring q-points except for end points. This is useful to plot
        the band structure diagram.
        Each ndarray corresponding to each q-path has
            dtype='double'
            shape=(qpoints on a path, )
    qpoitns: list of ndarray
        q-points along reciprocal space paths.
        Each ndarray corresponding to each q-path has
            dtype='double'
            shape=(qpoints on a path, 3)
    frequencies: list of ndarray
        Phonon frequencies. Imaginary frequencies are represented by negative
        real numbers.
        Each ndarray corresponding to each q-path has
            dtype='double'
            shape=(qpoints, bands)
    eigenvectors: list of ndarray
        Phonon eigenvectors. See the data structure at np.linalg.eigh.
        Each ndarray corresponding to each q-path has
            dtype=complex of "c%d" % (np.dtype('double').itemsize * 2)
            shape=(qpoints, bands, bands)
            order='C'
    group_velocities: list of ndarray
        Phonon group velocities.
        Each ndarray corresponding to each q-path has
            dtype='double'
            shape=(qpoints, bands, 3)
    degenerate_ids: list of ndarray or None
        Degenerate sets found by symmetry: each band has the smallest band
        index of its set.  None when is_symmetry_adapted is not used.
        Each ndarray corresponding to each q-path has
            dtype='int64'
            shape=(qpoints, bands)
    path_connections : List of bool, optional
        This gives whether each path is connected to the next path or not,
        i.e., if False, there is a jump of q-points. Number of elements is
        the same at that of paths. Default is None.
    labels : List of str, optional
        This is only used in graphical plot of band structure and gives
        labels of end points of each path. The number of labels is equal
        to (2 - np.array(path_connections)).sum().
        For non-legacy plot, for example:

            band_paths = [
                [[0, 0, 0], [0.5, 0.5, 0.5]],
                [[0.5, 0.5, 0], [0, 0, 0], [0.5, 0.25, 0.75]],
            ]
            labels = ["G", "L", "X", "G", "W"]
            path_connections = [False, True, False]
                G -> L  False
                X -> G  True
                G -> W  False (last one has to be False)

    """

    def __init__(
        self,
        paths: Sequence[NDArray[np.double]] | Sequence[Sequence[float]],
        dynamical_matrix: DynamicalMatrix,
        with_eigenvectors: bool = False,
        is_band_connection: bool = False,
        group_velocity: GroupVelocity | None = None,
        path_connections: Sequence[bool] | None = None,
        labels: Sequence[str] | None = None,
        is_legacy_plot: bool = False,
        factor: float | None = None,
        primitive_symmetry: Symmetry | None = None,
        is_symmetry_adapted: bool = False,
    ):
        """Init method.

        Parameters
        ----------
        paths : List of array_like
            Sets of qpoints that can be passed to phonopy.set_band_structure().
            Numbers of qpoints can be different.
            shape of each array_like : (qpoints, 3)
        dynamical_matrix : DynamicalMatrix or DynamicalMatrixNAC
            Dynamical matrix calculator.
        with_eigenvectors : bool, optional
            Flag whether eigenvectors are calculated or not. Default is False.
        is_band_connection : bool, optional
            Flag whether each band is connected or not. This is achieved by
            comparing similarity of eigenvectors of neghboring points. Sometimes
            this fails. Default is False.
        group_velocity : GroupVelocity, optional
            Group velocity calculator. Default is None.
        path_connections : List of bool, optional
            This is only used in graphical plot of band structure and gives
            whether each path is connected to the next path or not,
            i.e., if False, there is a jump of q-points. Number of elements is
            the same at that of paths. Default is None.
        labels : List of str, optional
            This is only used in graphical plot of band structure and gives
            labels of end points of each path. The number of labels is equal
            to (2 - np.array(path_connections)).sum().
        is_legacy_plot: bool, optional
            This makes the old style band structure plot. Default is False.
        primitive_symmetry : Symmetry, optional
            Symmetry of the primitive cell, needed with
            ``is_symmetry_adapted``.  Default is None.
        is_symmetry_adapted : bool, optional
            Diagonalize the dynamical matrices on each path by
            ``diagonalize_dynamical_matrices_by_symmetry`` and give the
            degenerate sets in ``degenerate_ids``.  With band connection,
            the ids follow the reordered bands, so that a set need not be
            consecutive.  Not used, with a warning, when
            ``is_symmetry_adapted_available`` returns False.  Default is
            False.

        """
        if is_symmetry_adapted and primitive_symmetry is None:
            raise ValueError("is_symmetry_adapted needs primitive_symmetry.")
        self._dynamical_matrix = dynamical_matrix
        self._cell = dynamical_matrix.primitive
        self._rec_lattice = np.array(
            np.linalg.inv(self._cell.cell), dtype="double", order="C"
        )  # column vecs
        self._supercell = dynamical_matrix.supercell
        if factor is None:
            self._factor = get_physical_units().DefaultToTHz
        else:
            self._factor = factor
        self._with_eigenvectors = with_eigenvectors
        self._is_band_connection = is_band_connection
        if is_band_connection:
            self._with_eigenvectors = True
        self._group_velocity = group_velocity

        self._paths = [np.array(path, dtype="double") for path in paths]
        self._is_legacy_plot = is_legacy_plot
        self._labels = None
        self._path_connections: list[bool]
        if self._is_legacy_plot:
            if labels is not None and len(labels) == len(self._paths) + 1:
                self._labels = list(labels)
        else:
            if path_connections is None:
                self._path_connections = [
                    True,
                ] * len(self._paths)
                self._path_connections[-1] = False
            else:
                self._path_connections = list(path_connections)
            if (
                labels is not None
                and len(labels) == (2 - np.array(self._path_connections)).sum()
            ):
                self._labels = list(labels)
        self._distances: list[NDArray[np.double]]
        self._distance: float = 0.0
        self._special_points: list[float] = [0.0]
        self._eigenvalues: list[NDArray[np.cdouble]]
        self._eigenvectors: list[NDArray[np.cdouble]] | None = None
        self._frequencies: list[NDArray[np.double]]
        self._group_velocities: list[NDArray[np.double]] | None = None
        self._primitive_symmetry = primitive_symmetry
        self._is_symmetry_adapted = False
        if is_symmetry_adapted:
            assert primitive_symmetry is not None
            self._is_symmetry_adapted = is_symmetry_adapted_available(
                dynamical_matrix, primitive_symmetry
            )
        self._degenerate_ids: list[NDArray[np.int64]] | None = None
        self._set_band()

    @property
    def distances(self) -> list[NDArray[np.double]]:
        """Return distances of band segments."""
        return self._distances

    @property
    def qpoints(self) -> list[NDArray[np.double]]:
        """Return qpoints of band segments."""
        return self._paths

    @property
    def eigenvectors(self) -> list[NDArray[np.cdouble]] | None:
        """Return phonon eigenvectors of band segments.

        None when the band structure was computed without
        eigenvectors.

        """
        return self._eigenvectors

    @property
    def frequencies(self) -> list[NDArray[np.double]]:
        """Return phonon frequencies of band segments."""
        return self._frequencies

    @property
    def group_velocities(self) -> list[NDArray[np.double]] | None:
        """Return phonon group velocities of band segments.

        None when the band structure was computed without group
        velocities.

        """
        return self._group_velocities

    @property
    def degenerate_ids(self) -> list[NDArray[np.int64]] | None:
        """Return degenerate sets found by symmetry on each path, or None.

        Each band has the smallest band index of its set.  None when
        is_symmetry_adapted is not used.

        """
        return self._degenerate_ids

    @property
    def labels(self) -> list[str] | None:
        """Return special point symbols."""
        return self._labels

    @property
    def path_connections(self) -> list[bool]:
        """Return band segment connections."""
        return self._path_connections

    @property
    def is_legacy_plot(self) -> bool:
        """Identify legacy plot or not."""
        return self._is_legacy_plot

    def plot(self, ax: Any) -> None:
        """Plot band structure.

        Parameters
        ----------
        ax : matplotlib.pyplot.axis

        """
        if self._is_legacy_plot:
            self._plot_legacy(ax)
        else:
            self._plot(ax)

    def _plot(self, axs: Any) -> None:
        if self._is_band_connection:
            fmt = "-"
        else:
            fmt = None
        band_plot(
            axs,
            self._frequencies,
            self._distances,
            self._path_connections,
            self._labels,
            fmt=fmt,
        )

    def _plot_legacy(self, axs: Any) -> None:
        _plot_legacy(
            axs,
            self._distances,
            self._frequencies,
            self._labels,
            self._special_points,
            self._is_band_connection,
        )

    def write_hdf5(
        self,
        comment: dict | None = None,
        filename: str | os.PathLike = "band.hdf5",
        compression: Literal["gzip", "lzf"] | int | None = None,
    ) -> None:
        """Write band structure in hdf5 format.

        When the number of sampling points in each segment is not uniform,
        the largest number is used to define the dataset shape. Smaller
        segments are padded with zeros. The number of valid points is stored
        in 'segment_nqpoint'.

        """

        def pad_array(array: Sequence[NDArray], nq: int) -> list[NDArray]:
            ret = []
            shape = array[0].shape[1:]
            for vals in array:
                vals_padded = np.zeros((nq,) + shape, dtype=vals.dtype)
                vals_padded[: len(vals)] = vals
                ret.append(vals_padded)
            return ret

        nq_paths = [len(qpoints) for qpoints in self._paths]
        if len(set(nq_paths)) == 1:
            paths = self._paths
            distances = self._distances
            frequencies = self._frequencies
            eigenvectors = self._eigenvectors
            group_velocities = self._group_velocities
        else:
            nq = max(nq_paths)
            paths = pad_array(self._paths, nq)
            distances = pad_array(self._distances, nq)
            frequencies = pad_array(self._frequencies, nq)
            if self._eigenvectors is None:
                eigenvectors = None
            else:
                eigenvectors = pad_array(self._eigenvectors, nq)
            if self._group_velocities is None:
                group_velocities = None
            else:
                group_velocities = pad_array(self._group_velocities, nq)

        with h5py.File(filename, "w") as w:
            w.create_dataset("nqpoint", data=[np.sum(nq_paths)])
            w.create_dataset("segment_nqpoint", data=nq_paths)
            w.create_dataset("reciprocal_lattice", data=self._rec_lattice.T)
            w.create_dataset("lattice", data=self._cell.cell)
            w.create_dataset("natom", data=len(self._cell))
            w.create_dataset("coordinates", data=self._cell.scaled_positions)
            w.create_dataset("symbols", data=self._cell.symbols)
            w.create_dataset("numbers", data=self._cell.numbers)
            w.create_dataset("masses", data=self._cell.masses)
            if self._cell.magnetic_moments is not None:
                w.create_dataset("magnetic_moments", data=self._cell.magnetic_moments)

            w.create_dataset("path", data=paths, compression=compression)
            w.create_dataset("distance", data=distances, compression=compression)
            w.create_dataset("frequency", data=frequencies, compression=compression)

            if self._eigenvectors is not None:
                w.create_dataset(
                    "eigenvector", data=eigenvectors, compression=compression
                )
            if self._group_velocities is not None:
                w.create_dataset(
                    "group_velocity",
                    data=group_velocities,
                    compression=compression,
                )
            if comment:
                for key in comment:
                    if key not in (
                        "path",
                        "distance",
                        "frequency",
                        "eigenvector",
                        "group_velocity",
                    ):
                        w.create_dataset(key, data=comment[key])

            path_labels = []
            if self._labels:
                if self._is_legacy_plot:
                    for i in range(len(self._paths)):
                        path_labels.append(
                            [
                                self._labels[i],
                                self._labels[i + 1],
                            ]
                        )
                else:
                    i = 0
                    for c in self._path_connections:
                        path_labels.append(
                            [
                                self._labels[i],
                                self._labels[i + 1],
                            ]
                        )
                        if c:
                            i += 1
                        else:
                            i += 2
            w.create_dataset("label", data=path_labels)

    def write_yaml(
        self,
        comment: dict | None = None,
        filename: str | os.PathLike | None = None,
        compression: Literal["gzip", "lzma"] | None = None,
    ) -> None:
        """Write band structure in yaml format.

        Parameters
        ----------
        comment : dict
            Data structure dumped in YAML and the dumped YAML text is put
            at the beginning of the file.
        filename : str
            Default filename is 'band.yaml' when compression=None.
            With compression, an extension of filename is added such as
            'band.yaml.xz'.
        compression : None, 'gzip', or 'lzma'
            None gives usual text file. 'gzip and 'lzma' compresse yaml
            text in respective compression methods.

        """
        if compression is None:
            _filename = filename if filename is not None else "band.yaml"
            with open(_filename, "w") as w:
                self._write_yaml(w, comment)
        elif compression == "gzip":
            _filename = filename if filename is not None else "band.yaml.gz"
            with gzip.open(_filename, "wt") as w:
                self._write_yaml(w, comment)
        elif compression == "lzma":
            _filename = filename if filename is not None else "band.yaml.xz"
            with lzma.open(_filename, "wt") as w:
                self._write_yaml(w, comment)

    def _write_yaml(self, w: IO[str], comment: dict | None) -> None:
        """Write band structure in yaml format.

        w is typed as IO[Any] because this method handles both text (open) and
        binary (gzip.open, lzma.open) file objects. IO[str] | IO[bytes] causes
        type errors on w.write() calls due to union narrowing, and gzip.GzipFile
        is not recognized as IO[bytes] by pyright. The gzip call site uses
        # type: ignore[arg-type] to suppress the GzipFile incompatibility.

        """
        natom = len(self._cell)
        nq_paths = []
        for qpoints in self._paths:
            nq_paths.append(len(qpoints))
        text = []
        if comment is not None:
            text.append(yaml.dump(comment, default_flow_style=False).rstrip())
        text.append("nqpoint: %-7d" % np.sum(nq_paths))
        text.append("npath: %-7d" % len(self._paths))
        text.append("segment_nqpoint:")
        text += ["- %d" % nq for nq in nq_paths]
        if self._labels:
            text.append("labels:")
            if self._is_legacy_plot:
                for i in range(len(self._paths)):
                    text.append(f"- [ '{self._labels[i]}', '{self._labels[i + 1]}' ]")
            else:
                i = 0
                for c in self._path_connections:
                    text.append(f"- [ '{self._labels[i]}', '{self._labels[i + 1]}' ]")
                    if c:
                        i += 1
                    else:
                        i += 2
        text.append("reciprocal_lattice:")
        for vec, axis in zip(self._rec_lattice.T, ("a*", "b*", "c*"), strict=True):
            text.append("- [ %12.8f, %12.8f, %12.8f ] # %2s" % (tuple(vec) + (axis,)))
        text.append("natom: %-7d" % (natom))
        text.append(str(self._cell))
        text.append("")
        text.append("phonon:")
        text.append("")
        self._write_lines(w, text)

        for i in range(len(self._paths)):
            qpoints = self._paths[i]
            distances = self._distances[i]
            frequencies = self._frequencies[i]
            if self._group_velocities is None:
                group_velocities = None
            else:
                group_velocities = self._group_velocities[i]
            if self._eigenvectors is None:
                eigenvectors = None
            else:
                eigenvectors = self._eigenvectors[i]

            text = self._get_q_segment_yaml(
                qpoints, distances, frequencies, eigenvectors, group_velocities
            )
            self._write_lines(w, text)

    def _get_q_segment_yaml(
        self,
        qpoints: NDArray[np.double],
        distances: NDArray[np.double],
        frequencies: NDArray[np.double],
        eigenvectors: NDArray[np.cdouble] | None,
        group_velocities: NDArray[np.double] | None,
    ) -> list[str]:
        natom = len(self._cell)
        text = []
        for j in range(len(qpoints)):
            q = qpoints[j]
            text.append("- q-position: [ %12.7f, %12.7f, %12.7f ]" % tuple(q))
            text.append("  distance: %12.7f" % distances[j])
            text.append("  band:")
            for k, freq in enumerate(frequencies[j]):
                text.append("  - # %d" % (k + 1))
                text.append("    frequency: %15.10f" % freq)

                if group_velocities is not None:
                    gv = group_velocities[j, k]
                    text.append(
                        "    group_velocity: [ %13.7f, %13.7f, %13.7f ]" % tuple(gv)
                    )

                if eigenvectors is not None:
                    text.append("    eigenvector:")
                    for ll in range(natom):
                        text.append("    - # atom %d" % (ll + 1))
                        for m in (0, 1, 2):
                            text.append(
                                "      - [ %17.14f, %17.14f ]"
                                % (
                                    eigenvectors[j, ll * 3 + m, k].real,
                                    eigenvectors[j, ll * 3 + m, k].imag,
                                )
                            )
            text.append("")
        text.append("")

        return text

    def _write_lines(self, w: IO[str], lines: list[str]) -> None:
        text = "\n".join(lines)
        w.write(text)

    def _set_initial_point(self, qpoint: NDArray[np.double]) -> None:
        self._lastq = qpoint.copy()

    def _shift_point(self, qpoint: NDArray[np.double]) -> None:
        self._distance += float(
            np.linalg.norm(
                np.dot(qpoint - self._lastq, np.linalg.inv(self._cell.cell).T)
            )
        )
        self._lastq = qpoint.copy()

    def _set_band(self) -> None:
        eigvals = []
        eigvecs = []
        group_velocities = []
        distances = []
        degenerate_ids = []

        for path in self._paths:
            self._set_initial_point(path[0])

            (
                distances_on_path,
                eigvals_on_path,
                eigvecs_on_path,
                gv_on_path,
                ids_on_path,
            ) = self._solve_dm_on_path(path)

            eigvals.append(np.array(eigvals_on_path, dtype="double"))
            if self._with_eigenvectors:
                eigvecs.append(np.array(eigvecs_on_path, dtype="cdouble"))
            if self._group_velocity is not None:
                group_velocities.append(np.array(gv_on_path, dtype="double"))
            if self._is_symmetry_adapted:
                degenerate_ids.append(np.array(ids_on_path, dtype="int64"))
            distances.append(np.array(distances_on_path, dtype="double"))
            self._special_points.append(self._distance)

        self._eigenvalues = eigvals
        if self._with_eigenvectors:
            self._eigenvectors = eigvecs
        if self._group_velocity is not None:
            self._group_velocities = group_velocities
        if self._is_symmetry_adapted:
            self._degenerate_ids = degenerate_ids
        self._distances = distances

        self._set_frequencies()

    def _solve_dm_on_path(
        self, path: NDArray[np.double]
    ) -> tuple[
        list[float],
        list[NDArray[np.double]],
        list[NDArray[np.cdouble]],
        list[NDArray[np.double]],
        list[NDArray[np.int64]],
    ]:
        distances_on_path: list[float] = []
        eigvals_on_path: list[NDArray[np.double]] = []
        eigvecs_on_path: list[NDArray[np.cdouble]] = []
        gv_on_path: list[NDArray[np.double]] = []
        ids_on_path: list[NDArray[np.int64]] = []
        prev_eigvecs: NDArray[np.cdouble] | None = None
        band_order: Sequence[int] = range(0)
        gv: NDArray[np.double] | None = None
        q_direction: NDArray[np.double] | None = None

        if self._group_velocity is not None:
            self._group_velocity.run(path)
            gv = self._group_velocity.group_velocities

        if isinstance(self._dynamical_matrix, DynamicalMatrixNAC):
            # A cross product close to 0 indicates a path crossing or ending at Gamma
            rec_lat = np.linalg.inv(self._dynamical_matrix.primitive.cell)
            dist_from_Gamma = np.linalg.norm(
                np.cross(rec_lat @ path[0], rec_lat @ path[-1])
            )
            if dist_from_Gamma < DynamicalMatrixNAC.Q_DIRECTION_TOLERANCE:
                q_direction = path[0] - path[-1]

        dynamical_matrices = []
        for q in path:
            self._shift_point(q)
            distances_on_path.append(self._distance)

            if isinstance(self._dynamical_matrix, DynamicalMatrixNAC):
                self._dynamical_matrix.run(q, q_direction=q_direction)
            else:
                self._dynamical_matrix.run(q)
            dynamical_matrices.append(self._dynamical_matrix.dynamical_matrix)

        eigvals_list, eigvecs_list, ids_list = self._diagonalize_on_path(
            np.array(dynamical_matrices, dtype="cdouble"), path, q_direction
        )

        for i, eigvals in enumerate(eigvals_list):
            eigvecs = eigvecs_list[i] if eigvecs_list is not None else None
            if self._is_band_connection:
                assert eigvecs is not None
                if i == 0:
                    band_order = range(len(eigvals))
                else:
                    assert prev_eigvecs is not None
                    band_order = estimate_band_connection(
                        prev_eigvecs, eigvecs, band_order
                    )
                eigvals_on_path.append(eigvals[band_order])
                eigvecs_on_path.append((eigvecs.T)[band_order].T)
                if ids_list is not None:
                    ids_on_path.append(
                        _get_reordered_degenerate_ids(ids_list[i], band_order)
                    )

                if self._group_velocity is not None:
                    assert gv is not None
                    gv_on_path.append(gv[i][band_order])
                prev_eigvecs = eigvecs
            else:
                eigvals_on_path.append(eigvals)
                if self._with_eigenvectors:
                    assert eigvecs is not None
                    eigvecs_on_path.append(eigvecs)
                if ids_list is not None:
                    ids_on_path.append(ids_list[i])
                if self._group_velocity is not None:
                    assert gv is not None
                    gv_on_path.append(gv[i])

        return (
            distances_on_path,
            eigvals_on_path,
            eigvecs_on_path,
            gv_on_path,
            ids_on_path,
        )

    def _diagonalize_on_path(
        self,
        dynamical_matrices: NDArray[np.cdouble],
        path: NDArray[np.double],
        q_direction: NDArray[np.double] | None,
    ) -> tuple[
        list[NDArray[np.double]],
        list[NDArray[np.cdouble]] | None,
        NDArray[np.int64] | None,
    ]:
        """Return eigenvalues, eigenvectors and degenerate ids on a path.

        Without is_symmetry_adapted, each dynamical matrix is diagonalized by
        numpy.linalg.eigh (eigvalsh without eigenvectors), and the ids are
        None.

        """
        eigvecs_list: list[NDArray[np.cdouble]] | None
        ids: NDArray[np.int64] | None = None
        if self._is_symmetry_adapted:
            assert self._primitive_symmetry is not None
            vals, vecs, ids = diagonalize_dynamical_matrices_by_symmetry(
                dynamical_matrices,
                path,
                self._cell,
                self._primitive_symmetry,
                with_time_reversal=True,
                nac_q_direction=q_direction,
                lang="Rust",
            )
            eigvals_list = list(vals)
            eigvecs_list = list(vecs)
        elif self._with_eigenvectors:
            eigvals_list = []
            eigvecs_list = []
            for dm in dynamical_matrices:
                eigvals, eigvecs = np.linalg.eigh(dm)
                eigvals_list.append(eigvals.real)
                eigvecs_list.append(eigvecs)
        else:
            eigvals_list = [np.linalg.eigvalsh(dm).real for dm in dynamical_matrices]
            eigvecs_list = None
        return eigvals_list, eigvecs_list, ids

    def _set_frequencies(self) -> None:
        frequencies = []
        for eigs_path in self._eigenvalues:
            frequencies.append(
                np.sqrt(abs(eigs_path)) * np.sign(eigs_path) * self._factor
            )
        self._frequencies = frequencies


def estimate_band_connection(
    prev_eigvecs: NDArray[np.cdouble],
    eigvecs: NDArray[np.cdouble],
    prev_band_order: Sequence[int],
) -> list[int]:
    """Connect neighboring qpoints by eigenvector similarity."""
    metric = np.abs(np.dot(prev_eigvecs.conjugate().T, eigvecs))
    connection_order = []
    for overlaps in metric:
        maxval = 0
        maxindex = 0
        for i in reversed(range(len(metric))):
            val = overlaps[i]
            if i in connection_order:
                continue
            if val > maxval:
                maxval = val
                maxindex = i
        connection_order.append(maxindex)

    band_order = [connection_order[x] for x in prev_band_order]

    return band_order


def _get_reordered_degenerate_ids(
    degenerate_ids: NDArray[np.int64], band_order: Sequence[int]
) -> NDArray[np.int64]:
    """Return degenerate ids of the bands reordered by band_order.

    Band j of the new order is band band_order[j] of the old one, and its
    id is the smallest new index among the bands of its set.

    Parameters
    ----------
    degenerate_ids : ndarray
        Degenerate ids of the bands in the old order: each band has the
        smallest band index of its set.
        shape=(bands,), dtype='int64'
    band_order : Sequence[int]
        Old band indices in the new order.
        shape=(bands,)

    Returns
    -------
    ndarray
        Degenerate ids of the bands in the new order.  A set need not be
        consecutive.
        shape=(bands,), dtype='int64'

    """
    old_ids = degenerate_ids[list(band_order)]
    return np.array(
        [np.flatnonzero(old_ids == set_id)[0] for set_id in old_ids], dtype="int64"
    )


def get_band_qpoints_and_path_connections(
    band_paths: Sequence[Sequence[Sequence[float]]]
    | Sequence[Sequence[NDArray[np.double]]],
    npoints: int = 51,
    rec_lattice: NDArray[np.double] | None = None,
) -> tuple[list[NDArray[np.double]], list[bool]]:
    """Return qpoints and connections of paths."""
    path_connections = []
    for paths in band_paths:
        path_connections += [
            True,
        ] * (len(paths) - 2)
        path_connections.append(False)
    return (
        get_band_qpoints(band_paths, npoints=npoints, rec_lattice=rec_lattice),
        path_connections,
    )


def get_band_qpoints(
    band_paths: Sequence[Sequence[Sequence[float]]]
    | Sequence[Sequence[NDArray[np.double]]],
    npoints: int = 51,
    rec_lattice: Sequence[Sequence[float]] | NDArray[np.double] | None = None,
) -> list[NDArray[np.double]]:
    """Generate qpoints for band structure path.

    Note
    ----

    Behavior changes with and without rec_lattice given.

    Parameters
    ----------
    band_paths: list of array_likes
        Sets of end points of paths
        dtype='double'
        shape=(sets of paths, paths, 3)

        example:
            [[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5]],
             [[0.5, 0.25, 0.75], [0, 0, 0]]]

    npoints: int, optional
        Number of q-points in each path including end points. Default is 51.

    rec_lattice: array_like, optional
        When given, q-points are sampled in a similar interval. The longest
        path length divided by npoints including end points is used as the
        reference interval. Reciprocal basis vectors given in column vectors.
        dtype='double'
        shape=(3, 3)

    """
    npts = _get_npts(band_paths, npoints, rec_lattice)
    qpoints_of_paths = []
    c = 0
    for band_path in band_paths:
        nd = len(band_path)
        for i in range(nd - 1):
            delta = np.subtract(band_path[i + 1], band_path[i]) / (npts[c] - 1)
            qpoints = [delta * j for j in range(npts[c])]
            qpoints_of_paths.append(np.array(qpoints) + band_path[i])
            c += 1

    return qpoints_of_paths


def get_band_qpoints_by_seekpath(
    primitive: PhonopyAtoms,
    npoints: int,
    is_const_interval: bool = False,
) -> tuple[list, list[str], list[bool]]:
    """q-points along BZ high symmetry paths are generated using seekpath.

    Parameters
    ----------
    primitive : PhonopyAtoms
        Primitive cell.
    npoints : int
        Number of q-points sampled along a path including end points.
    is_const_interval : bool, optional
        When True, q-points are sampled in a similar interval. The longest
        path length divided by npoints including end points is used as the
        reference interval. Default is False.

    Returns
    -------
    bands : List of ndarray
        Sets of qpoints that can be passed to phonopy.set_band_structure().
        shape of each ndarray : (npoints, 3)
    labels : List of pairs of str
        Symbols of end points of paths.
    connections : List of bool
        This gives one path is connected to the next path, i.e., if False,
        there is a jump of q-points. Number of elements is the same at
        that of paths.

    """
    try:
        import seekpath
    except ImportError as exc:
        raise ModuleNotFoundError("You need to install seekpath.") from exc

    band_path = seekpath.get_path(primitive.totuple())
    point_coords = band_path["point_coords"]
    qpoints_of_paths = []
    if is_const_interval:
        reclat = np.array(np.linalg.inv(primitive.cell), dtype="double", order="C")
    else:
        reclat = None
    band_paths = [
        [point_coords[path[0]], point_coords[path[1]]] for path in band_path["path"]
    ]
    npts = _get_npts(band_paths, npoints, reclat)
    for c, path in enumerate(band_path["path"]):
        q_s = np.array(point_coords[path[0]])
        q_e = np.array(point_coords[path[1]])
        band = [q_s + (q_e - q_s) / (npts[c] - 1) * i for i in range(npts[c])]
        qpoints_of_paths.append(band)
    labels, path_connections = _get_labels(band_path["path"])

    return qpoints_of_paths, labels, path_connections


def band_plot(
    axs: Any,
    frequencies: list[NDArray[np.double]],
    distances: list[NDArray[np.double]],
    path_connections: list[bool],
    labels: list[str] | None,
    fmt: str | None = "r-",
) -> None:
    """Return band structure plot."""
    bp = BandPlot(axs)
    bp.decorate(labels, path_connections, frequencies, distances)
    bp.plot(distances, frequencies, path_connections, fmt=fmt)


def _plot_legacy(
    ax: Any,
    all_distances: list[NDArray[np.double]],
    all_frequencies: list[NDArray[np.double]],
    labels: list[str] | None,
    special_points: list[float],
    is_band_connection: bool,
) -> None:
    """Plot band structure in legacy style."""
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.xaxis.set_tick_params(which="both", direction="in")
    ax.yaxis.set_tick_params(which="both", direction="in")

    for distances, frequencies in zip(all_distances, all_frequencies, strict=True):
        for freqs in frequencies.T:
            if is_band_connection:
                ax.plot(distances, freqs, "-")
            else:
                ax.plot(distances, freqs, "r-")

    ax.set_ylabel("Frequency")
    ax.set_xlabel("Wave vector")

    if labels and len(labels) == len(special_points):
        ax.set_xticks(special_points)
        ax.set_xticklabels(labels)
    else:
        ax.set_xticks(special_points)
        ax.set_xticklabels(
            [
                "",
            ]
            * len(special_points)
        )

    ax.set_xlim(0, all_distances[-1][-1])
    ax.axhline(y=0, linestyle=":", linewidth=0.5, color="b")


def _get_npts(
    band_paths: Sequence[Sequence[Sequence[float]]]
    | Sequence[Sequence[NDArray[np.double]]],
    npoints: int,
    rec_lattice: Sequence[Sequence[float]] | NDArray[np.double] | None,
) -> list[int]:
    """Return numbers of qpoints of band segments."""
    npts: list[int]
    if rec_lattice is not None:
        path_lengths = []
        for band_path in band_paths:
            nd = len(band_path)
            for i in range(nd - 1):
                vector = np.subtract(band_path[i + 1], band_path[i])
                length = np.linalg.norm(np.dot(rec_lattice, vector))
                path_lengths.append(length)
        max_length = max(path_lengths)
        npts = [int(np.rint(pl / max_length * npoints)) for pl in path_lengths]
    else:
        npts = [npoints] * int(np.sum([len(paths) for paths in band_paths]))

    for i, npt in enumerate(npts):
        if npt < 2:
            npts[i] = 2

    return npts


def _get_labels(
    pairs_of_symbols: Sequence[Sequence[str]],
) -> tuple[list[str], list[bool]]:
    path_connections = []
    labels = []

    for i, pairs in enumerate(pairs_of_symbols[:-1]):
        if pairs[1] != pairs_of_symbols[i + 1][0]:
            path_connections.append(False)
            labels += list(pairs)
        else:
            path_connections.append(True)
            labels.append(pairs[0])
    path_connections.append(False)
    labels += list(pairs_of_symbols[-1])

    for i, ll in enumerate(labels):
        if "GAMMA" in ll:
            labels[i] = "$" + ll.replace("GAMMA", r"\Gamma") + "$"
        elif "SIGMA" in ll:
            labels[i] = "$" + ll.replace("SIGMA", r"\Sigma") + "$"
        elif "DELTA" in ll:
            labels[i] = "$" + ll.replace("DELTA", r"\Delta") + "$"
        elif "LAMBDA" in ll:
            labels[i] = "$" + ll.replace("LAMBDA", r"\Lambda") + "$"
        else:
            labels[i] = r"$\mathrm{%s}$" % ll

    return labels, path_connections
