# SPDX-License-Identifier: BSD-3-Clause
"""Calculation of density of states."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from phonopy.phonon.mesh import Mesh
from phonopy.phonon.spectrum import TetrahedronDOSAccumulator
from phonopy.utils import similarity_transformation


class TotalDosDict(TypedDict):
    """Return type of Phonopy.get_total_dos_dict."""

    frequency_points: NDArray[np.double]
    total_dos: NDArray[np.double]


class ProjectedDosDict(TypedDict):
    """Return type of Phonopy.get_projected_dos_dict."""

    frequency_points: NDArray[np.double]
    projected_dos: NDArray[np.double] | None


class NormalDistribution:
    """Class to represent normal distribution."""

    def __init__(self, sigma: float) -> None:
        """Init method."""
        self._sigma = sigma

    def calc(self, x: NDArray[np.double]) -> NDArray[np.double]:
        """Return normal distribution."""
        return (
            1.0
            / np.sqrt(2 * np.pi)
            / self._sigma
            * np.exp(-(x**2) / 2.0 / self._sigma**2)
        )


class CauchyDistribution:
    """Class to represent Cauchy distribution."""

    def __init__(self, gamma: float) -> None:
        """Init method."""
        self._gamma = gamma

    def calc(self, x: NDArray[np.double]) -> NDArray[np.double]:
        """Return Cauchy distribution."""
        return self._gamma / np.pi / (x**2 + self._gamma**2)


class Dos:
    """Base class to calculate density of states."""

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        mesh_object : Mesh
            Mesh object. IterMesh object cannot be used currently since
            pre-computed frequencies and weights are used.
        sigma : float, optional
            Sigma for smearing method. When set, the smearing method is
            used regardless of ``use_tetrahedron_method``.
        smearing_function : {"Normal", "Cauchy"}, optional
            Distribution used by the smearing method.  "Normal" is a normal
            distribution and "Cauchy" is a Cauchy (Lorentzian) distribution.
            Default is "Normal".
        lang : {"C", "Rust"}, optional
            Backend selector for the tetrahedron-method kernels.  Default
            is "C".

        """
        self._mesh_object = mesh_object
        self._frequencies = mesh_object.frequencies
        self._weights = mesh_object.weights
        # A given sigma selects the smearing method; the tetrahedron
        # method applies only without sigma.
        self._use_tetrahedron_method = use_tetrahedron_method and sigma is None
        self._frequency_points: NDArray[np.double]
        self._smearing_function: NormalDistribution | CauchyDistribution
        self._sigma = sigma
        self._lang: Literal["C", "Rust"] = lang

        if self._use_tetrahedron_method:
            self.set_draw_area()
        else:
            sigma_value = self.set_draw_area()
            self._sigma = sigma_value
            if smearing_function == "Cauchy":
                self._smearing_function = CauchyDistribution(sigma_value)
            else:
                self._smearing_function = NormalDistribution(sigma_value)

    @property
    def frequency_points(self) -> NDArray[np.double]:
        """Return frequency points."""
        return self._frequency_points

    def set_draw_area(
        self,
        freq_min: float | None = None,
        freq_max: float | None = None,
        freq_pitch: float | None = None,
    ) -> float:
        """Set frequency points."""
        f_min = self._frequencies.min()
        f_max = self._frequencies.max()

        sigma = self._sigma
        if sigma is None:
            sigma = (f_max - f_min) / 100.0

        if freq_min is None:
            f_min -= sigma * 10
        else:
            f_min = freq_min

        if freq_max is None:
            f_max += sigma * 10
        else:
            f_max = freq_max

        if freq_pitch is None:
            f_delta = (f_max - f_min) / 200.0
        else:
            f_delta = freq_pitch
        self._frequency_points = np.arange(
            f_min, f_max + f_delta * 0.1, f_delta, dtype="double"
        )

        return sigma


class TotalDos(Dos):
    """Class to calculate total DOS."""

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
        symmetrize_tetrahedra: bool = False,  # CHANGE-AT-V5: default True
    ) -> None:
        """Init method.

        Parameters
        ----------
        mesh_object, sigma, use_tetrahedron_method, smearing_function, lang :
            See ``Dos``.
        symmetrize_tetrahedra : bool, optional
            Average the tetrahedron weights over the point group. The sum over
            the irreducible q-points then gives the same DOS as the sum over
            all q-points. This has no effect on the smearing method, and is
            not available with ``lang="C"``. Default is False.

        """
        super().__init__(
            mesh_object,
            sigma=sigma,
            use_tetrahedron_method=use_tetrahedron_method,
            smearing_function=smearing_function,
            lang=lang,
        )
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        self._dos: NDArray[np.double] | None = None
        self._freq_Debye: float | None = None
        self._Debye_fit_coef = None

    def run(self) -> None:
        """Calculate total DOS."""
        if self._use_tetrahedron_method:
            self._run_tetrahedron_method_dos()
        else:
            self._dos = np.array(
                [self._get_density_of_states_at_freq(f) for f in self._frequency_points]
            )

    @property
    def dos(self) -> NDArray[np.double] | None:
        """Return total DOS."""
        return self._dos

    @property
    def debye_frequency(self) -> float | None:
        """Return a kind of Debye frequency."""
        return self._freq_Debye

    def run_debye_frequency(self, freq_max_fit: float | None = None) -> None:
        """Calculate a kind of Debye frequency."""
        try:
            from scipy.optimize import curve_fit
        except ImportError as exc:
            raise ModuleNotFoundError("You need to install python-scipy.") from exc

        if self._dos is None:
            raise RuntimeError("Run total DOS calculation first.")

        num_atoms = len(self._mesh_object.primitive)

        def Debye_dos(freq, a):
            return a * freq**2

        freq_min = self._frequency_points.min()
        freq_max = self._frequency_points.max()

        if freq_max_fit is None:
            N_fit = int(len(self._frequency_points) / 4.0)  # Hard coded
        else:
            N_fit = int(
                freq_max_fit / (freq_max - freq_min) * len(self._frequency_points)
            )
        popt, pcov = curve_fit(
            Debye_dos, self._frequency_points[0:N_fit], self._dos[0:N_fit]
        )
        a2 = popt[0]
        self._freq_Debye = (3 * 3 * num_atoms / a2) ** (1.0 / 3)
        self._Debye_fit_coef = a2

    def plot(
        self,
        ax,
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
        flip_xy: bool = False,
    ) -> None:
        """Plot total DOS."""
        if self._dos is None:
            raise RuntimeError("Run total DOS calculation first.")

        if flip_xy:
            _xlabel = "Density of states"
            _ylabel = "Frequency"
        else:
            _xlabel = "Frequency"
            _ylabel = "Density of states"

        if xlabel is not None:
            _xlabel = xlabel
        if ylabel is not None:
            _ylabel = ylabel

        plot_total_dos(
            ax,
            self._frequency_points,
            self._dos,
            freq_Debye=self._freq_Debye,
            Debye_fit_coef=self._Debye_fit_coef,
            xlabel=_xlabel,
            ylabel=_ylabel,
            draw_grid=draw_grid,
            flip_xy=flip_xy,
        )

    def write(self, filename: str | os.PathLike = "total_dos.dat") -> None:
        """Write total DOS to total_dos.dat."""
        if self._dos is None:
            raise RuntimeError("Run total DOS calculation first.")

        if self._use_tetrahedron_method:
            comment = "Tetrahedron method"
        else:
            comment = "Sigma = %f" % self._sigma

        write_total_dos(
            self._frequency_points, self._dos, comment=comment, filename=filename
        )

    def _run_tetrahedron_method_dos(self) -> None:
        res = TetrahedronDOSAccumulator(
            self._mesh_object.frequencies,
            self._mesh_object.bz_grid,
            ir_grid_points=self._mesh_object.ir_grid_points,
            ir_grid_weights=self._mesh_object.weights,
            ir_grid_map=self._mesh_object.grid_mapping_table,
            sampling_points=self._frequency_points,
            lang=self._lang,
            symmetrize_tetrahedra=self._symmetrize_tetrahedra,
        ).result
        # res.density shape: (1, n_sampling, 1) for plain DOS.
        self._dos = res.density[0, :, 0]

    def _get_density_of_states_at_freq(self, f: float) -> np.double:
        return np.sum(
            np.dot(self._weights, self._smearing_function.calc(self._frequencies - f))
        ) / np.sum(self._weights)


class ProjectedDos(Dos):
    """Class to calculate projected DOS.

    Attributes
    ----------
    projected_dos : ndarray
        Projected DOS.
        shape=(pdos, frequency_points), dtype="double"
        The first dimension depends on init argument of `xyz_projection`.
        With it True, the length is the number of atoms times 3, otherwise
        the number of atoms.

    Notes
    -----
    The mesh can have only the irreducible q-points. Let a symmetry operation of
    the crystal with the Cartesian rotation R send atom i onto atom a. The part
    e_i of an eigenvector at q for atom i gives that at Rq for atom a by R e_i
    times a phase factor. The squared projection onto a unit vector d is therefore

        |d . e_a(Rq)|^2 = |(R^T d) . e_i(q)|^2,

    in which the phase factor vanishes. The average of the right-hand side over
    the operations that reduce the mesh to the irreducible q-points is the average
    of the squared projection over the q-points equivalent to q.

    """

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        direction: Sequence[float] | NDArray[np.double] | None = None,
        xyz_projection: bool = False,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
        symmetrize_tetrahedra: bool = False,  # CHANGE-AT-V5: default True
    ) -> None:
        """Init method.

        Parameters
        ----------
        mesh_object : Mesh
            Mesh object with eigenvectors, at the irreducible q-points or at
            all q-points. The squared projections are averaged over the
            symmetry operations used to find the irreducible q-points. When
            ``mesh_object`` was created with ``is_mesh_symmetry=False``, only
            the identity is used.
        sigma, use_tetrahedron_method, smearing_function, lang :
            See ``Dos``.
        direction : array_like, optional
            Projection direction in Cartesian coordinates. Default is None (no
            projection).
        xyz_projection : bool, optional
            Whether to project along Cartesian directions. Default is False.
        symmetrize_tetrahedra : bool, optional
            See ``TotalDos``. This has no effect when ``mesh_object`` was
            created with ``is_mesh_symmetry=False``. Default is False.

        """
        super().__init__(
            mesh_object,
            sigma=sigma,
            use_tetrahedron_method=use_tetrahedron_method,
            smearing_function=smearing_function,
            lang=lang,
        )
        self._symmetrize_tetrahedra = symmetrize_tetrahedra
        self._projected_dos = None
        self._eigvecs2 = self._get_squared_projections(direction, xyz_projection)

    @property
    def projected_dos(self) -> NDArray[np.double] | None:
        """Return projected DOS."""
        return self._projected_dos

    def run(self) -> None:
        """Calculate projected DOS."""
        if self._use_tetrahedron_method:
            self._run_tetrahedron_method_dos()
        else:
            if self._frequency_points is None:
                raise RuntimeError("Run projected DOS calculation first.")
            self._run_smearing_method()

    def plot(
        self,
        ax,
        indices: Sequence[Sequence[int]] | None,
        legend: Sequence[str] | None = None,
        legend_prop: dict | None = None,
        legend_frameon: bool = True,
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
        flip_xy: bool = False,
    ) -> None:
        """Plot projected DOS."""
        if self._projected_dos is None:
            raise RuntimeError("Run projected DOS calculation first.")

        if flip_xy:
            _xlabel = "Partial density of states"
            _ylabel = "Frequency"
        else:
            _xlabel = "Frequency"
            _ylabel = "Partial density of states"

        if xlabel is not None:
            _xlabel = xlabel
        if ylabel is not None:
            _ylabel = ylabel

        plot_projected_dos(
            ax,
            self._frequency_points,
            self._projected_dos,
            indices=indices,
            legend=legend,
            legend_prop=legend_prop,
            legend_frameon=legend_frameon,
            xlabel=_xlabel,
            ylabel=_ylabel,
            draw_grid=draw_grid,
            flip_xy=flip_xy,
        )

    def write(self, filename: str | os.PathLike = "projected_dos.dat") -> None:
        """Write projected DOS to projected_dos.dat."""
        if self._frequency_points is None or self._projected_dos is None:
            raise RuntimeError("Run projected DOS calculation first.")

        if self._use_tetrahedron_method:
            comment = "Tetrahedron method"
        else:
            comment = "Sigma = %f" % self._sigma

        write_projected_dos(
            self._frequency_points,
            self._projected_dos,
            comment=comment,
            filename=filename,
        )

    def _get_squared_projections(
        self,
        direction: Sequence[float] | NDArray[np.double] | None,
        xyz_projection: bool,
    ) -> NDArray[np.double]:
        """Return squared projections averaged over the equivalent q-points.

        A squared projection |d . e|^2 is the quadratic form e^dagger B e with
        B = d d^T. The sum over the three Cartesian directions is that with
        B = 1. With the site mixture that keeps the atoms of each species, the
        weight x_a of atom a scales the projection linearly,
        |sqrt(x_a) e|^2 = x_a |e|^2.

        Returns
        -------
        ndarray
            shape=(ir_grid_points, pdos, bands), dtype='double'

        """
        eigvecs = self._mesh_object.eigenvectors
        if eigvecs is None:
            raise ValueError("Mesh object does not have eigenvectors.")

        if xyz_projection:
            forms = np.array([np.diag(row) for row in np.eye(3)])
        elif direction is None:
            forms = np.eye(3).reshape(1, 3, 3)
        else:
            d = np.asarray(direction, dtype="double")
            d = d / np.linalg.norm(d)
            forms = np.outer(d, d).reshape(1, 3, 3)

        num_q, _, num_band = eigvecs.shape
        num_atom = len(self._mesh_object.primitive)
        num_form = len(forms)
        # Operation k sends atom i onto atom permutations[k, i].
        rotations, permutations = self._get_mesh_symmetry_operations(num_atom)
        averaged_forms = np.zeros((num_atom, num_atom, num_form, 3, 3), dtype="double")
        for rotation, permutation in zip(rotations, permutations, strict=True):
            averaged_forms[permutation, np.arange(num_atom)] += (
                rotation.T @ forms @ rotation
            ) / len(rotations)

        # Split the component axis [x1,y1,z1,x2,y2,z2,...] into (atom, xyz).
        ev = eigvecs.reshape(num_q, num_atom, 3, num_band)
        projections = np.zeros((num_q, num_atom, num_form, num_band), dtype="double")
        for i in range(num_atom):
            ev2 = np.einsum("qjm,qkm->qjkm", ev[:, i].conj(), ev[:, i]).real
            for a in np.unique(permutations[:, i]):
                projections[:, a] += np.einsum(
                    "njk,qjkm->qnm", averaged_forms[a, i], ev2
                )

        weights = self._mesh_object.primitive.mixture_weights
        if weights is not None:
            projections *= weights[None, :, None, None]
        return projections.reshape(num_q, num_atom * num_form, num_band)

    def _get_mesh_symmetry_operations(
        self, num_atom: int
    ) -> tuple[NDArray[np.double], NDArray[np.int64]]:
        """Return the operations that reduce the mesh to the irreducible q-points.

        These are the operations of the crystal that the grid uses. Only the
        identity is used with ``is_mesh_symmetry=False`` and when the mesh does
        not have the symmetry of the crystal.

        ``BZGrid.rotations_cartesian`` also has -R for each rotation R when time
        reversal is used. These are not included here, because R and -R give the
        same squared projections, and -R has no permutation of the atoms when it
        is not an operation of the crystal.

        Returns
        -------
        rotations : ndarray
            Rotations in Cartesian coordinates.
            shape=(operations, 3, 3), dtype='double'
        permutations : ndarray
            Operation k sends atom i onto atom permutations[k, i].
            shape=(operations, atoms), dtype='int64'

        """
        symmetry = self._mesh_object.primitive_symmetry
        lattice = self._mesh_object.primitive.cell.T
        rotations = np.array(
            [
                similarity_transformation(lattice, r)
                for r in self._mesh_object.bz_grid.grid_symmetry_dataset.rotations
            ],
            dtype="double",
        )
        if symmetry is None or len(rotations) == 1:
            permutations = np.arange(num_atom, dtype="int64").reshape(1, -1)
        else:
            permutations = symmetry.atomic_permutations
        return rotations, permutations

    def _run_smearing_method(self) -> None:
        assert self._frequency_points is not None
        num_pdos = self._eigvecs2.shape[1]
        num_freqs = len(self._frequency_points)
        self._projected_dos = np.zeros((num_pdos, num_freqs), dtype="double")
        weights = self._weights / float(np.sum(self._weights))
        for i, freq in enumerate(self._frequency_points):
            amplitudes = self._smearing_function.calc(self._frequencies - freq)
            for j in range(self._projected_dos.shape[0]):
                self._projected_dos[j, i] = np.dot(
                    weights, self._eigvecs2[:, j, :] * amplitudes
                ).sum()

    def _run_tetrahedron_method_dos(self) -> None:
        # eigvecs2 shape: (n_ir, num_pdos, n_band) -> (1, n_ir, n_band,
        # num_pdos) for TetrahedronDOSAccumulator.
        mode_property = self._eigvecs2.transpose(0, 2, 1)[None]
        res = TetrahedronDOSAccumulator(
            self._mesh_object.frequencies,
            self._mesh_object.bz_grid,
            mode_property=mode_property,
            ir_grid_points=self._mesh_object.ir_grid_points,
            ir_grid_weights=self._mesh_object.weights,
            ir_grid_map=self._mesh_object.grid_mapping_table,
            sampling_points=self._frequency_points,
            lang=self._lang,
            symmetrize_tetrahedra=self._symmetrize_tetrahedra,
        ).result
        # res.density shape: (1, n_sampling, num_pdos) -> (num_pdos, n_sampling).
        self._projected_dos = res.density[0].T


def write_total_dos(
    frequency_points: NDArray[np.double],
    total_dos: NDArray[np.double],
    comment: str | None = None,
    filename: str | os.PathLike = "total_dos.dat",
) -> None:
    """Write total_dos.dat."""
    with open(filename, "w") as fp:
        if comment is not None:
            fp.write("# %s\n" % comment)

        for freq, dos in zip(frequency_points, total_dos, strict=True):
            fp.write("%20.10f%20.10f\n" % (freq, dos))


def write_projected_dos(
    frequency_points: NDArray[np.double],
    projected_dos: NDArray[np.double],
    comment: str | None = None,
    filename: str | os.PathLike = "projected_dos.dat",
) -> None:
    """Write projected_dos.dat."""
    with open(filename, "w") as fp:
        if comment is not None:
            fp.write("# %s\n" % comment)

        for freq, pdos in zip(frequency_points, projected_dos.T, strict=True):
            fp.write("%20.10f" % freq)
            fp.write(("%20.10f" * len(pdos)) % tuple(pdos))
            fp.write("\n")


def plot_total_dos(
    ax,
    frequency_points: NDArray[np.double],
    total_dos: NDArray[np.double],
    freq_Debye: float | None = None,
    Debye_fit_coef: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    draw_grid: bool = True,
    flip_xy: bool = False,
    linestyle: str = "solid",
    color: str = "red",
    linewidth: float = 1.0,
    linestyle_Debye: str = "solid",
    color_Debye: str = "blue",
) -> None:
    """Plot total DOS."""
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.xaxis.set_tick_params(which="both", direction="in")
    ax.yaxis.set_tick_params(which="both", direction="in")

    if freq_Debye is not None:
        freq_pitch = frequency_points[1] - frequency_points[0]
        num_points = int(freq_Debye / freq_pitch)
        freqs = np.linspace(0, freq_Debye, num_points + 1)

    if flip_xy:
        ax.plot(
            total_dos,
            frequency_points,
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
        )
        if freq_Debye is not None and Debye_fit_coef is not None:
            ax.plot(
                np.append(Debye_fit_coef * freqs**2, 0),
                np.append(freqs, freq_Debye),
                linestyle=linestyle_Debye,
                color=color_Debye,
                linewidth=1,
            )
    else:
        ax.plot(
            frequency_points,
            total_dos,
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
        )
        if freq_Debye is not None and Debye_fit_coef is not None:
            ax.plot(
                np.append(freqs, freq_Debye),
                np.append(Debye_fit_coef * freqs**2, 0),
                linestyle=linestyle_Debye,
                color=color_Debye,
                linewidth=1,
            )

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    ax.grid(draw_grid)


def plot_projected_dos(
    ax,
    frequency_points: NDArray[np.double],
    projected_dos: NDArray[np.double],
    indices: Sequence[Sequence[int]] | None = None,
    legend: Sequence[str] | None = None,
    legend_prop: dict | None = None,
    legend_frameon: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
    draw_grid: bool = True,
    flip_xy: bool = False,
) -> None:
    """Plot projected DOS."""
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.xaxis.set_tick_params(which="both", direction="in")
    ax.yaxis.set_tick_params(which="both", direction="in")

    plots = []
    num_pdos = len(projected_dos)

    if indices is None:
        indices = []
        for i in range(num_pdos):
            indices.append([i])

    for set_for_sum in indices:
        pdos_sum = np.zeros_like(frequency_points)
        for i in set_for_sum:
            if i > num_pdos - 1:
                print("Index number '%d' is specified," % (i + 1))
                print("but it is not allowed to be larger than the number of atoms.")
                raise ValueError
            if i < 0:
                print(
                    "Index number '%d' is specified, but it must be positive." % (i + 1)
                )
                raise ValueError
            pdos_sum += projected_dos[i]
        if flip_xy:
            plots.append(ax.plot(pdos_sum, frequency_points, linewidth=1))
        else:
            plots.append(ax.plot(frequency_points, pdos_sum, linewidth=1))

    if legend is not None:
        ax.legend(legend, prop=legend_prop, frameon=legend_frameon)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    ax.grid(draw_grid)


def get_dos_frequency_range(
    freqs: NDArray[np.double], dos: NDArray[np.double]
) -> tuple[float, float]:
    """Return reasonable frequency range."""
    i_min = 0
    i_max = 1000

    for i, (_, d) in enumerate(zip(freqs, dos, strict=True)):
        if d > 1e-5:
            i_min = i
            break

    for i, (_, d) in enumerate(zip(freqs[::-1], dos[::-1], strict=True)):
        if d > 1e-5:
            i_max = len(freqs) - 1 - i
            break

    f_min = freqs[i_min]
    if f_min > 0:
        f_min = 0

    f_max = freqs[i_max]
    f_max += (f_max - f_min) * 0.05

    return f_min, f_max
