# SPDX-License-Identifier: BSD-3-Clause
"""Dynamical matrix classes."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Sequence
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from phonopy._lang import log_dispatch, resolve_lang
from phonopy.harmonic.dipole_dipole import (
    EXP_CUTOFF,
    get_dipole_dipole,
    get_dipole_dipole_q0,
    get_symmetric_part,
)
from phonopy.harmonic.dynmat_to_fc import DynmatToForceConstants
from phonopy.harmonic.force_constants import get_fc_index_maps
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive, sparse_to_dense_svecs


class _NacParamsBase(TypedDict):
    """Required keys of NacParams."""

    born: NDArray[np.double]
    dielectric: NDArray[np.double]


class NacParams(_NacParamsBase, total=False):
    """Parameters of non-analytical term correction.

    Keys
    ----
    born : ndarray
        Born effective charge tensors in Cartesian coordinates, in the
        order of atoms of the primitive cell.
        shape=(primitive cell atoms, 3, 3), dtype='double'
    dielectric : ndarray
        High-frequency dielectric constant tensor in Cartesian
        coordinates. shape=(3, 3), dtype='double'
    factor : float, optional
        Unit conversion factor of the non-analytical term. When
        omitted, the value for the calculator interface is used.
    method : str, optional
        NAC method, either 'gonze' (Gonze-Lee, default) or 'wang'.
    G_cutoff : float, optional
        Cutoff distance of the reciprocal-space sum of the Gonze-Lee
        method, without the factor of 2 pi. The wave vectors q+G of the
        sum are inside an ellipsoid whose shape is given by the
        dielectric constant, and G_cutoff is the radius of the sphere
        that has the same volume as the ellipsoid. When omitted,
        determined so that the sum has about 300 terms. G_cutoff is
        used only to determine Lambda, and it is ignored when Lambda is
        given.
    Lambda : float, optional
        Parameter that divides the dipole-dipole interaction of the
        Gonze-Lee method into the reciprocal-space sum and the
        real-space sum. It determines the numbers of terms of the two
        sums, and the results do not depend on it. When omitted,
        determined from G_cutoff and the dielectric constant.

    """

    factor: float
    method: Literal["gonze", "wang"]
    G_cutoff: float
    Lambda: float


class DynamicalMatrix:
    """Dynamical matrix base class.

    When primitive and supercell lattices are L_p and L_s, respectively,
    frame F is defined by
    L_p = dot(F, L_s), then L_s = dot(F^-1, L_p).
    where lattice matrix is defined by axies a,b,c in Cartesian:
        [ a1 a2 a3 ]
    L = [ b1 b2 b3 ]
        [ c1 c2 c3 ]

    Phase difference in primitive cell unit
    between atoms 1 and 2 in supercell is calculated by, e.g.,
    1j * dot((x_s(2) - x_s(1)), F^-1) * 2pi
    where x_s is reduced atomic coordinate in supercell unit.

    Attributes
    ----------
    primitive: Primitive
        Primitive cell instance. Note that Primitive is inherited from
        PhonopyAtoms.
    supercell: PhonopyAtoms.
        Supercell instance.
    force_constants: ndarray
        Supercell force constants. Full and compact shapes of arrays are
        supported.
        dtype='double'
        shape=(supercell atoms, supercell atoms, 3, 3) for full array
        shape=(primitive atoms, supercell atoms, 3, 3) for compact array
    dynatmical_matrix: ndarray
        Dynamical matrix at specified q.
        dtype="cdouble"
        shape=(primitive atoms * 3, primitive atoms * 3)

    """

    # Non analytical term correction
    _nac = False

    def __init__(
        self,
        supercell: PhonopyAtoms,
        primitive: Primitive,
        force_constants: Sequence[Sequence[float]] | NDArray[np.double],
        decimals: int | None = None,
        hermitianize: bool = True,
        use_openmp: bool = False,
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        supercell : PhonopyAtoms.
            Supercell.
        primitive : Primitive
            Primitive cell.
        force_constants : np.ndarray
            Supercell force constants. Full and compact shapes of arrays are
            supported. shape=(supercell atoms, supercell atoms, 3, 3) for full
            FC. shape=(primitive atoms, supercell atoms, 3, 3) for compact FC.
            dtype='double'
        decimals : int, optional, default=None
            Number of decimals. Use like dm.round(decimals).
        hermitianize : bool, optional, default=True
            Hermitianize dynamical matrix if True, i.e., applying DM = (DM +
            DM^H) / 2.
        use_openmp : bool, optional, default=False
            Use OpenMP in calculate dynamical matrix.
        lang : Literal["C", "Rust"], optional, default="Rust"
            Backend implementation for compute-heavy kernels. "Rust" selects
            the phonors backend and "C" the C extension.

        """
        self._scell = supercell
        self._pcell = primitive
        self._decimals = decimals
        self._hermitianize = hermitianize
        self._use_openmp = use_openmp
        self._lang: Literal["C", "Rust"] = resolve_lang(lang)
        self._dynamical_matrix: NDArray[np.cdouble] | None = None
        self._force_constants = np.asarray(force_constants, dtype="double", order="C")

        self._p2s_map = np.array(self._pcell.p2s_map, dtype="int64")
        self._s2p_map = np.array(self._pcell.s2p_map, dtype="int64")
        p2p_map = self._pcell.p2p_map
        self._s2pp_map = np.array(
            [p2p_map[self._s2p_map[i]] for i in range(len(self._s2p_map))],
            dtype="int64",
        )
        svecs, multi = self._pcell.get_smallest_vectors()
        if self._pcell.store_dense_svecs:
            self._svecs = svecs
            self._multi = multi
        else:
            self._svecs, self._multi = sparse_to_dense_svecs(svecs, multi)

    def is_nac(self) -> bool:
        """Return bool if NAC is considered or not."""
        # REMOVE-AT-V5
        warnings.warn(
            "is_nac() is deprecated. Use isinstance(dm, DynamicalMatrixNAC) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._nac

    @property
    def decimals(self) -> int | None:
        """Return number of decimals of dynamical matrix values."""
        return self._decimals

    @property
    def supercell(self) -> PhonopyAtoms:
        """Return supercell."""
        return self._scell

    @property
    def primitive(self) -> Primitive:
        """Return primitive cell."""
        return self._pcell

    @property
    def normalization_masses(self) -> NDArray[np.double]:
        """Atomic masses used to mass-normalize the dynamical matrix.

        For ordinary and merge-style mixture cells this equals
        ``primitive.masses``. For non-merge site-mixture cells (built by
        ``apply_site_mixture``) each mass M_i is scaled by its per-atom
        concentration weight x_i in (0, 1], giving the effective mass
        x_i * M_i. The dynamical matrix block between atoms i and j is then
        normalized by 1 / sqrt(x_i M_i * x_j M_j) instead of
        1 / sqrt(M_i M_j). The reported masses (``primitive.masses``) and
        the force constants stay unchanged; only the dynamical matrix and
        its derivative see the scaled mass.
        shape=(natom,), dtype='double'.

        Note that this concentration-weighted mass scaling is only one
        possible modeling choice for site mixtures; other conventions
        (e.g. unscaled masses, or a different effective-mass definition)
        are equally defensible. Because the scaling changes the
        eigenvectors, it couples to every eigenvector-derived quantity,
        e.g. the projected (atom-projected) DOS and group velocities, not
        just the eigenfrequencies. Changing the convention here therefore
        changes those downstream results as well.

        """
        weights = self._pcell.mixture_weights
        if weights is None:
            return self._pcell.masses
        return self._pcell.masses * weights

    @property
    def force_constants(self) -> NDArray[np.double]:
        """Return supercell force constants."""
        return self._force_constants

    @property
    def dynamical_matrix(self) -> NDArray[np.cdouble] | None:
        """Return dynamcial matrix calculated at q.

        Returns
        -------
        ndarray
            shape=(natom * 3, natom *3)
            dtype="cdouble"

        """
        if self._dynamical_matrix is None:
            return None
        if self._decimals is None:
            return self._dynamical_matrix
        else:
            return self._dynamical_matrix.round(decimals=self._decimals)

    @property
    def use_openmp(self) -> bool:
        """Return activate OpenMP or not."""
        return self._use_openmp

    @property
    def lang(self) -> Literal["C", "Rust"]:
        """Return the selected backend implementation."""
        return self._lang

    def run(
        self,
        q: Sequence[float] | NDArray[np.double],
    ) -> None:
        """Run dynamical matrix calculation at a q-point.

        q : array_like
            q-point in fractional coordinates without 2pi.
            shape=(3,), dtype='double'

        """
        self._run_without_NAC(np.array(q, dtype="double"))

    def _run_without_NAC(self, q: NDArray[np.double]) -> None:
        """Run dynamical matrix calculation at a q-point without NAC."""
        self._dynamical_matrix = get_dynamical_matrices_at_qpoints(
            self,
            q,
            is_nac=False,
            hermitianize=self._hermitianize,
            lang=self._lang,
        )

    def _run_py_dynamical_matrix(
        self,
        q: NDArray[np.double],
        hermitianize: bool = True,
        force_constants: NDArray[np.double] | None = None,
    ) -> NDArray[np.cdouble]:
        """Python implementation of building dynamical matrix at one q-point.

        This works with both full and compact force constants, but only
        for the non-NAC case. It is the per-q reference kernel reused by
        the batched ``get_dynamical_matrices_at_qpoints_py`` backend.

        When ``force_constants`` is given, it is used instead of the supercell
        force constants of this instance.

        """
        fc = self._force_constants if force_constants is None else force_constants
        svecs = self._svecs
        multi = self._multi
        num_atom = len(self._pcell)
        dm = np.zeros((3 * num_atom, 3 * num_atom), dtype="cdouble", order="C")
        mass = self.normalization_masses
        fc_p2s, fc_s2p = get_fc_index_maps(fc, self._pcell)

        for i, fc_i in enumerate(fc_p2s):
            fc_elem = fc[fc_i]
            for j, fc_j in enumerate(fc_p2s):
                sqrt_mm = np.sqrt(mass[i] * mass[j])
                dm_local = np.zeros((3, 3), dtype="cdouble", order="C")
                # Sum in lattice points
                for k in range(len(self._scell)):
                    if fc_j == fc_s2p[k]:
                        m, adrs = multi[k][i]
                        svecs_at = svecs[adrs : adrs + m]
                        phase = []
                        for ll in range(m):
                            vec = svecs_at[ll]
                            phase.append(np.vdot(vec, q) * 2j * np.pi)
                        phase_factor = np.exp(phase).sum()
                        dm_local += fc_elem[k] * phase_factor / sqrt_mm / m

                dm[(i * 3) : (i * 3 + 3), (j * 3) : (j * 3 + 3)] += dm_local

        if hermitianize:
            # Impose Hermitian condition
            return (dm + dm.conj().transpose()) / 2  # type: ignore
        return dm


class DynamicalMatrixNAC(DynamicalMatrix):
    """Dynamical matrix with NAC base class."""

    _method = None
    _nac = True
    Q_DIRECTION_TOLERANCE = 1e-5

    def __init__(
        self,
        supercell: PhonopyAtoms,
        primitive: Primitive,
        force_constants: Sequence[Sequence[float]] | NDArray[np.double],
        decimals: int | None = None,
        hermitianize: bool = True,
        log_level: int = 0,
        use_openmp: bool = False,
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        supercell : PhonopyAtoms
            Supercell.
        primitive : Primitive
            Primitive cell.
        force_constants : NDArray[np.double]
            Supercell force constants. Full and compact shapes of arrays are
            supported.
            shape=(supercell atoms, supercell atoms, 3, 3) for full FC.
            shape=(primitive atoms, supercell atoms, 3, 3) for compact FC.
            dtype='double'
        decimals : int, optional, default=None
            Number of decimals. Use like dm.round(decimals).
        log_level : int, optional, default=0
            Log level.
        use_openmp : bool, optional, default=False
            Use OpenMP in calculate dynamical matrix.
        lang : Literal["C", "Rust"], optional, default="Rust"
            Backend implementation for compute-heavy kernels.

        """
        super().__init__(
            supercell,
            primitive,
            force_constants,
            decimals=decimals,
            hermitianize=hermitianize,
            use_openmp=use_openmp,
            lang=lang,
        )
        self._log_level = log_level
        self._rec_lat = np.array(
            np.linalg.inv(self._pcell.cell), dtype="double", order="C"
        )  # column vectors

    def run(
        self,
        q: Sequence[float] | NDArray[np.double],
        q_direction: Sequence[float] | NDArray[np.double] | None = None,
    ):
        """Calculate dynamical matrix at q-point.

        q : array_like
            q-point in fractional coordinates without 2pi.
            shape=(3,), dtype='double'
        q_direction : array_like
            q-point direction from Gamma-point in fractional coordinates of
            reciprocal basis vectors. The result does not depend on its length,
            but NAC is not applied when the length in Cartesian coordinates is
            smaller than Q_DIRECTION_TOLERANCE.
            shape=(3,), dtype='double'

        """
        _q = np.array(q, dtype="double")
        if q_direction is None:
            _q_direction = None
            q_norm = np.linalg.norm(self._rec_lat @ _q)
        else:
            _q_direction = np.array(q_direction, dtype="double")
            q_norm = np.linalg.norm(self._rec_lat @ _q_direction)

        if q_norm < self.Q_DIRECTION_TOLERANCE:
            self._run_without_NAC(_q)
            return False

        self._compute_dynamical_matrix(_q, _q_direction)

    @property
    def born(self) -> NDArray[np.double]:
        """Return Born effective charge."""
        return self._born

    @property
    def nac_factor(self) -> float:
        """Return NAC unit conversion factor."""
        return self._unit_conversion * 4.0 * np.pi / self._pcell.volume

    @property
    def dielectric_constant(self) -> NDArray[np.double]:
        """Return dielectric constant."""
        return self._dielectric

    @property
    def nac_method(self) -> str:
        """Return NAC method name."""
        assert self._method is not None
        return self._method

    @property
    def nac_params(self) -> NacParams:
        """Return NAC basic parameters."""
        return {
            "born": self.born,
            "factor": self.nac_factor,
            "dielectric": self.dielectric_constant,
        }

    @nac_params.setter
    def nac_params(self, nac_params: NacParams) -> None:
        """Set NAC parameters."""
        self._set_nac_params(nac_params)

    @property
    def log_level(self) -> int:
        """Return log level."""
        return self._log_level

    def show_nac_message(self) -> None:
        """Show NAC message.

        This must be implemented in derived classes.

        """
        raise NotImplementedError()

    def _set_nac_params(self, nac_params: NacParams) -> None:
        raise NotImplementedError()

    def _set_basic_nac_params(self, nac_params: NacParams) -> None:
        """Set basic NAC parameters."""
        self._born = np.array(nac_params["born"], dtype="double", order="C")
        self._unit_conversion = nac_params["factor"]
        self._dielectric = np.array(nac_params["dielectric"], dtype="double", order="C")

    def _compute_dynamical_matrix(
        self,
        q_red: NDArray[np.double],
        q_direction: NDArray[np.double] | None,
    ) -> None:
        """Calculate dynamical matrix with NAC at a q-point.

        The NAC method is chosen in ``get_dynamical_matrices_at_qpoints`` by the
        class of this instance.

        """
        self._dynamical_matrix = get_dynamical_matrices_at_qpoints(
            self,
            q_red,
            q_direction,
            hermitianize=self._hermitianize,
            lang=self._lang,
        )


class DynamicalMatrixGL(DynamicalMatrixNAC):
    """Non analytical term correction (NAC) by Gonze and Lee.

    The dipole-dipole part of the dynamical matrix is the sum of a
    reciprocal-space sum and a real-space sum. It is calculated by phonors also
    when lang="C" is given, because the C extension, which is deprecated, does
    not have the real-space sum. The property lang is then "Rust".

    """

    _method = "gonze"

    def __init__(
        self,
        supercell: PhonopyAtoms,
        primitive: Primitive,
        force_constants: NDArray[np.double],
        nac_params: NacParams | None = None,
        num_G_points: int | None = None,  # For Gonze NAC
        with_full_terms: bool | None = None,  # REMOVE-AT-V5
        decimals: int | None = None,
        hermitianize: bool = True,
        log_level: int = 0,
        use_openmp: bool = False,
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        supercell : Supercell
            Supercell.
        primitive : Primitive
            Primitive cell.
        force_constants : NDArray[np.double]
            Supercell force constants. Full and compact shapes of arrays are
            supported.
            shape=(supercell atoms, supercell atoms, 3, 3) for full FC.
            shape=(primitive atoms, supercell atoms, 3, 3) for compact FC.
            dtype='double'
        num_G_points : int, optional, default=None
            Approximate number of terms of the reciprocal-space sum, from which
            G_cutoff is determined when nac_params has neither G_cutoff nor
            Lambda. None gives 300.
        with_full_terms : bool, optional
            Deprecated and ignored. The real-space sum is always included.
        decimals : int, optional, default=None
            Number of decimals. Use like dm.round(decimals).
        log_levelc : int, optional, default=0
            Log level.
        use_openmp : bool, optional, default=False
            Use OpenMP in calculate dynamical matrix.
        lang : Literal["C", "Rust"], optional, default="Rust"
            "C" is accepted for compatibility, and it is the same as "Rust".

        """
        # REMOVE-AT-V5: with_full_terms
        if with_full_terms is not None:
            warnings.warn(
                "with_full_terms is deprecated and ignored. The real-space sum of "
                "the Gonze-Lee NAC is always included. with_full_terms will be "
                "removed in phonopy v5.0.",
                DeprecationWarning,
                stacklevel=2,
            )

        super().__init__(
            supercell,
            primitive,
            force_constants,
            decimals=decimals,
            hermitianize=hermitianize,
            log_level=log_level,
            use_openmp=use_openmp,
            lang="Rust",
        )

        # For the method by Gonze et al.
        self._Gonze_force_constants: NDArray[np.double] | None = None
        if num_G_points is None:
            self._num_G_points = 300
        else:
            self._num_G_points = num_G_points
        self._G_cutoff: float
        self._Lambda: float
        self._dd_q0: NDArray[np.cdouble]

        if nac_params is not None:
            self.nac_params = nac_params

    @property
    def Gonze_nac_dataset(
        self,
    ) -> tuple[
        NDArray[np.double],
        NDArray[np.cdouble],
        float,
        None,
        float,
    ]:
        """Return Gonze-Lee NAC dataset.

        Returns
        -------
        tuple
            Short-range force constants, dd_q0, G_cutoff, None, and Lambda.
            dd_q0 is given by ``phonors.recip_dipole_dipole_q0``. The fourth
            element was the list of the reciprocal lattice vectors. It is None,
            because the kernels of phonors select the vectors for each q-point
            from Lambda. The short-range force constants and dd_q0 have to be
            used with the kernels of phonors, which include the real-space sum.

        """
        if self._Gonze_force_constants is None:
            raise ValueError(
                "Gonze-Lee NAC dataset is not prepared. "
                "Run make_Gonze_nac_dataset() first."
            )
        return (
            self._Gonze_force_constants,
            self._dd_q0,
            self._G_cutoff,
            None,
            self._Lambda,
        )

    @property
    def short_range_force_constants(self) -> NDArray[np.double] | None:
        """Getter and setter of short-range force constants.

        Initial short range force constants are computed at
        make_Gonze_nac_dataset.

        """
        return self._Gonze_force_constants

    @short_range_force_constants.setter
    def short_range_force_constants(
        self, short_range_force_constants: NDArray[np.double]
    ) -> None:
        """Set short-range force constants."""
        self._Gonze_force_constants = short_range_force_constants

    def make_Gonze_nac_dataset(self) -> None:
        """Prepare Gonze-Lee force constants.

        The dipole-dipole part is subtracted from the dynamical matrices of the
        supercell force constants at the commensurate points, and the results
        are transformed to the short-range force constants.

        """
        self._run_recip_dipole_dipole_q0()

        fc_shape = self._force_constants.shape
        d2f = DynmatToForceConstants(
            self._pcell,
            self._scell,
            is_full_fc=(fc_shape[0] == fc_shape[1]),
            use_openmp=self._use_openmp,
            lang=self._lang,
        )
        d2f.dynamical_matrices = self._get_short_range_dynamical_matrices(
            d2f.commensurate_points
        )
        d2f.run()
        self._Gonze_force_constants = d2f.force_constants

    def show_nac_message(self) -> None:
        """Show message on Gonze-Lee NAC method."""
        num_G = 4 * np.pi / 3 * self._G_cutoff**3 * self._pcell.volume
        print("Use NAC by Gonze et al.")
        print("  PRB 50, 13035(R) (1994), PRB 55, 10355 (1997)")
        print(
            "  G-cutoff distance: %4.2f, Number of G-points: about %d, "
            "Lambda: %4.2f" % (self._G_cutoff, round(num_G), self._Lambda)
        )

    def _set_nac_params(self, nac_params: NacParams) -> None:
        """Set and prepare NAC parameters.

        This is called via DynamicalMatrixNAC.nac_params.

        Lambda divides the dipole-dipole interaction into the reciprocal-space
        sum and the real-space sum.  The results do not depend on Lambda.  A
        larger Lambda increases the number of terms of the reciprocal-space sum
        and decreases that of the real-space sum.

        With B(Q) = Q.eps.Q, the wave vectors Q = q+G for which
        exp(-B(Q) / (4 * Lambda^2)) is larger than 1e-16 are included in the
        reciprocal-space sum.  The other terms are negligible in double
        precision.  These wave vectors are inside the ellipsoid
        B(Q) < 4 * Lambda^2 * ln(1e16).  Its volume is equal to that of the
        sphere with the radius G_cutoff when

            4 * Lambda^2 * ln(1e16) = det(eps)^(1/3) * G_cutoff^2.

        By default, Lambda is determined from G_cutoff by this equation, and the
        number of terms is independent of the anisotropy of eps.  When Lambda is
        given, G_cutoff is determined from Lambda.

        """
        self._set_basic_nac_params(nac_params)
        det_eps = np.linalg.det(get_symmetric_part(self._dielectric))
        G_cutoff_per_Lambda = np.sqrt(-4 * np.log(EXP_CUTOFF) / np.cbrt(det_eps))
        if "Lambda" in nac_params:
            self._Lambda = nac_params["Lambda"]
            self._G_cutoff = float(self._Lambda * G_cutoff_per_Lambda)
        else:
            if "G_cutoff" in nac_params:
                self._G_cutoff = nac_params["G_cutoff"]
            else:
                self._G_cutoff = (
                    3 * self._num_G_points / (4 * np.pi) / self._pcell.volume
                ) ** (1.0 / 3)
            self._Lambda = float(self._G_cutoff / G_cutoff_per_Lambda)

    def _run_py_compute_dynamical_matrix(
        self,
        q_red: NDArray[np.double],
        q_direction: NDArray[np.double] | None,
    ) -> None:
        """Pure-numpy reference Gonze-Lee-NAC builder.

        Kept as the readable counterpart to the Rust kernel
        ``dynamical_matrices_at_qpoints_gonze``.  Not on the production path --
        ``_compute_dynamical_matrix`` always dispatches through
        ``get_dynamical_matrices_at_qpoints``.

        The dynamical matrix is the sum of that of the short-range force
        constants and the dipole-dipole part divided by the square roots of the
        masses.  The short-range force constants are those calculated by
        ``make_Gonze_nac_dataset``, for which phonors is used.

        """
        if self._Gonze_force_constants is None:
            self.make_Gonze_nac_dataset()
        dm_short_range = self._run_py_dynamical_matrix(
            q_red,
            hermitianize=self._hermitianize,
            force_constants=self._Gonze_force_constants,
        )

        crystal = (
            self._born,
            self._dielectric,
            self._rec_lat,
            self._pcell.positions,
        )
        if q_direction is None:
            q_direction_cart = None
        else:
            q_direction_cart = self._rec_lat @ q_direction
        dd = get_dipole_dipole(
            get_dipole_dipole_q0(*crystal, self._Lambda),
            self._rec_lat @ q_red,
            *crystal,
            self.nac_factor,
            self._Lambda,
            q_direction_cart=q_direction_cart,
        )
        sqrt_masses = np.repeat(np.sqrt(self.normalization_masses), 3)
        self._dynamical_matrix = dm_short_range + dd.reshape(
            dm_short_range.shape
        ) / np.outer(sqrt_masses, sqrt_masses)

    def _get_short_range_dynamical_matrices(
        self, qpoints: NDArray[np.double]
    ) -> NDArray[np.cdouble]:
        """Return D^FC(q) - D^DD(q).

        D^FC is calculated from the supercell force constants, and D^DD is the
        dipole-dipole part.  The kernel of phonors returns the sum of the
        dynamical matrix of the given force constants and the dipole-dipole part
        multiplied by the given NAC factor.  With the negative of the NAC factor,
        the dipole-dipole part is subtracted.

        """
        import phonors  # type: ignore[import-untyped]

        log_dispatch("Rust", "DynamicalMatrixGL._get_short_range_dynamical_matrices")

        _qpoints = np.array(qpoints, dtype="double", order="C")
        num_band = len(self._pcell) * 3
        dynmats = np.zeros(
            (len(_qpoints), num_band, num_band), dtype="cdouble", order="C"
        )
        fc_p2s, fc_s2p = get_fc_index_maps(self._force_constants, self._pcell)
        phonors.dynamical_matrices_at_qpoints_gonze(
            dynmats,
            _qpoints,
            self._force_constants,
            self._svecs,
            self._multi,
            self.normalization_masses,
            fc_p2s,
            fc_s2p,
            self._born,
            self._dielectric,
            self._rec_lat,
            self._pcell.positions,
            self._dd_q0,
            -self.nac_factor,
            self._Lambda,
            None,
            self._hermitianize,
        )
        return dynmats

    def _run_recip_dipole_dipole_q0(self) -> None:
        """Calculate the correction of the dipole-dipole part at q=0.

        This is the Hermitian part of the sum of the 3x3 blocks of the
        dipole-dipole part at q=0 over the second atom.  It is subtracted from
        the diagonal blocks at every q.  When the sum is Hermitian, the uniform
        displacement of all atoms then gives no force.  The correction is
        independent of q and computed only once.

        """
        import phonors  # type: ignore[import-untyped]

        log_dispatch("Rust", "DynamicalMatrixGL._run_recip_dipole_dipole_q0")

        self._dd_q0 = np.zeros((len(self._pcell), 3, 3), dtype="cdouble", order="C")
        phonors.recip_dipole_dipole_q0(
            self._dd_q0,
            self._born,
            self._dielectric,
            self._rec_lat,
            self._pcell.positions,
            self._Lambda,
        )


class DynamicalMatrixWang(DynamicalMatrixNAC):
    """Non analytical term correction (NAC) by Wang et al."""

    _method = "wang"

    def __init__(
        self,
        supercell: PhonopyAtoms,
        primitive: Primitive,
        force_constants: NDArray[np.double],
        nac_params: NacParams | None = None,
        decimals: int | None = None,
        hermitianize: bool = True,
        log_level: int = 0,
        use_openmp: bool = False,
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        supercell : PhonopyAtoms
            Supercell.
        primitive : Primitive
            Primitive cell.
        force_constants : NDArray[np.double]
            Supercell force constants. Full and compact shapes of arrays are
            supported.
            shape=(supercell atoms, supercell atoms, 3, 3) for full FC.
            shape=(primitive atoms, supercell atoms, 3, 3) for compact FC.
            dtype='double'
        decimals : int, optional, default=None
            Number of decimals. Use like dm.round(decimals).
        log_levelc : int, optional, default=0
            Log level.
        use_openmp : bool, optional, default=False
            Use OpenMP in calculate dynamical matrix.
        lang : Literal["C", "Rust"], optional, default="Rust"
            Backend implementation for compute-heavy kernels.

        """
        super().__init__(
            supercell,
            primitive,
            force_constants,
            decimals=decimals,
            hermitianize=hermitianize,
            log_level=log_level,
            use_openmp=use_openmp,
            lang=lang,
        )

        if nac_params is not None:
            self.nac_params = nac_params

    def show_nac_message(self) -> None:
        """Show Wang et al.'s paper reference."""
        if self._log_level:
            print("NAC by Wang et al., J. Phys. Condens. Matter 22, 202201 (2010)")

    def _set_nac_params(self, nac_params: NacParams) -> None:
        """Set NAC parameters.

        This is called via DynamicalMatrixNAC.nac_params.

        """
        self._set_basic_nac_params(nac_params)

    def _run_py_compute_dynamical_matrix(
        self,
        q_red: NDArray[np.double],
        q_direction: NDArray[np.double] | None,
    ) -> None:
        """Pure-numpy reference Wang-NAC builder.

        Kept as the readable counterpart to the C / Rust kernels.  Not on
        the production path -- ``_compute_dynamical_matrix`` always
        dispatches through ``get_dynamical_matrices_at_qpoints``.

        ``q_direction`` is used only at the Gamma point.

        """
        q_cart = self._rec_lat @ q_red
        is_q_gamma = np.linalg.norm(q_cart) < self.Q_DIRECTION_TOLERANCE
        if is_q_gamma and q_direction is not None:
            q_cart = self._rec_lat @ q_direction

        constant = self._get_constant_factor(
            q_cart, self._dielectric, self._pcell.volume, self._unit_conversion
        )
        num_atom = len(self._pcell)
        fc_backup = self._force_constants.copy()
        nac_q = self._get_charge_sum(num_atom, q_cart, self._born) * constant
        self._run_py_Wang_force_constants(self._force_constants, nac_q)
        self._run_without_NAC(q_red)
        self._force_constants = fc_backup

    def _get_charge_sum(
        self,
        num_atom: int,
        q: NDArray[np.double],
        born: NDArray[np.double],
    ) -> NDArray[np.double]:
        nac_q = np.zeros((num_atom, num_atom, 3, 3), dtype="double", order="C")
        if self._lang == "Rust":
            log_dispatch("Rust", "DynamicalMatrixWang._get_charge_sum")
            import phonors  # type: ignore[import-untyped]

            phonors.charge_sum(
                nac_q, 1.0, np.ascontiguousarray(q, dtype="double"), born
            )
        else:
            log_dispatch("Python", "DynamicalMatrixWang._get_charge_sum")
            A = np.dot(q, born)
            for i in range(num_atom):
                for j in range(num_atom):
                    nac_q[i, j] = np.outer(A[i], A[j])
        return nac_q

    def _get_constant_factor(
        self,
        q: NDArray[np.double],
        dielectric: NDArray[np.double],
        volume: float,
        unit_conversion: float,
    ) -> float:
        return (
            unit_conversion * 4.0 * np.pi / volume / np.dot(q.T, np.dot(dielectric, q))
        )

    def _run_py_Wang_force_constants(
        self, fc: NDArray[np.double], nac_q: NDArray[np.double]
    ) -> None:
        N = len(self._scell) // len(self._pcell)
        for s1 in range(len(self._scell)):
            # This if-statement is the trick.
            # In constructing dynamical matrix in phonopy
            # fc of left indices with s1 == self._s2p_map[ s1 ] are
            # only used.
            if s1 != self._s2p_map[s1]:
                continue
            p1 = self._s2pp_map[s1]
            for s2 in range(len(self._scell)):
                p2 = self._s2pp_map[s2]
                fc[s1, s2] += nac_q[p1, p2] / N


def get_dynamical_matrix(
    fc2: NDArray[np.double],
    supercell: PhonopyAtoms,
    primitive: Primitive,
    nac_params: NacParams | None = None,
    frequency_scale_factor: float | None = None,
    decimals: int | None = None,
    hermitianize: bool = True,
    log_level: int = 0,
    use_openmp: bool = False,
    lang: Literal["C", "Rust"] = "Rust",
) -> DynamicalMatrix | DynamicalMatrixGL | DynamicalMatrixWang:
    """Return dynamical matrix.

    The instance of a class inherited from DynamicalMatrix will be returned
    depending on parameters.

    """
    if frequency_scale_factor is None:
        _fc2 = fc2
    else:
        _fc2 = fc2 * frequency_scale_factor**2

    if nac_params is None:
        dm = DynamicalMatrix(
            supercell,
            primitive,
            _fc2,
            decimals=decimals,
            hermitianize=hermitianize,
            use_openmp=use_openmp,
            lang=lang,
        )
    else:
        if "method" not in nac_params:
            method = "gonze"
        else:
            method = nac_params["method"]

        DM_cls: type[DynamicalMatrixGL] | type[DynamicalMatrixWang]
        if method == "wang":
            DM_cls = DynamicalMatrixWang
        else:
            DM_cls = DynamicalMatrixGL
        dm = DM_cls(
            supercell,
            primitive,
            _fc2,
            decimals=decimals,
            hermitianize=hermitianize,
            log_level=log_level,
            use_openmp=use_openmp,
            lang=lang,
        )
        dm.nac_params = nac_params
    return dm


def get_dynamical_matrices_at_qpoints(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    nac_q_direction: NDArray[np.double] | None = None,
    is_nac: bool | None = None,
    hermitianize: bool = True,
    lang: Literal["C", "Rust", "Python"] | None = None,
) -> NDArray[np.cdouble]:
    """Build dynamical matrices at the given q-points.

    Dispatches to the C or Rust backend based on ``dm.lang`` (or the
    explicit ``lang`` override).  When many q-points need to be
    processed, prefer this batched entry over one-q-at-a-time builds
    so the preparation steps are amortized.

    A pure-Python backend is available via ``lang="Python"`` for the
    non-NAC case only.  It is a NumPy reference path that needs neither
    the C extension nor ``phonors``; it is not selected by ``dm.lang``
    and must be requested explicitly.

    Parameters
    ----------
    dm : DynamicalMatrix
        DynamicalMatrix instance.
    qpoints : array_like
        q-points in crystallographic coordinates. shape=(n_qpoints, 3)
        for batched build, or shape=(3,) for a single q-point (in which
        case the leading axis is squeezed from the return value).
        dtype='double', order='C'
    nac_q_direction : array_like, optional
        Direction of q from Gamma point given in reduced coordinates.
        This is used for q->[0,0,0] where the approaching direction is
        known, e.g., band-structure calculation. With the Gonze-Lee NAC, this
        is used also when q is another reciprocal lattice vector. Default is
        None.
    is_nac : bool, optional
        True if NAC is considered. Default is None. If None, it is
        determined from ``isinstance(dm, DynamicalMatrixNAC)``.
    hermitianize : bool, optional
        Apply Hermitian symmetrization to each q-point block. Default
        is True.
    lang : {"C", "Rust", "Python"}, optional
        Backend override.  When None (default), the value is inherited
        from ``dm.lang``.  ``"Python"`` selects the pure-NumPy reference
        backend (non-NAC only) and is never produced by ``dm.lang``.

    Returns
    -------
    ndarray
        Stacked dynamical matrices.  Shape ``(n_qpoints, num_band,
        num_band)`` when ``qpoints`` is 2-D, or ``(num_band, num_band)``
        when ``qpoints`` is 1-D.  ``dtype='cdouble'``.

    """
    _lang = lang if lang is not None else dm.lang
    if _lang == "Python":
        return get_dynamical_matrices_at_qpoints_py(
            dm,
            qpoints,
            nac_q_direction=nac_q_direction,
            is_nac=is_nac,
            hermitianize=hermitianize,
        )
    if _lang == "Rust":
        return get_dynamical_matrices_at_qpoints_rust(
            dm,
            qpoints,
            nac_q_direction=nac_q_direction,
            is_nac=is_nac,
            hermitianize=hermitianize,
        )
    return get_dynamical_matrices_at_qpoints_c(
        dm,
        qpoints,
        nac_q_direction=nac_q_direction,
        is_nac=is_nac,
        hermitianize=hermitianize,
    )


# REMOVE-AT-V5
def get_dynamical_matrices_at_qpoints_c(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    nac_q_direction: NDArray[np.double] | None = None,
    is_nac: bool | None = None,
    hermitianize: bool = True,
) -> NDArray[np.cdouble]:
    """C backend for ``get_dynamical_matrices_at_qpoints``.

    The Rust backend is called for the Gonze-Lee NAC, because the C kernel does
    not have the real-space sum of the dipole-dipole part.

    """
    if isinstance(dm, DynamicalMatrixGL) and (is_nac is None or is_nac):
        return get_dynamical_matrices_at_qpoints_rust(
            dm,
            qpoints,
            nac_q_direction=nac_q_direction,
            is_nac=is_nac,
            hermitianize=hermitianize,
        )

    import phonopy._phonopy as phonoc  # type: ignore

    log_dispatch("C", "get_dynamical_matrices_at_qpoints_c")

    args = _prepare_dynmat_qpoints_args(dm, qpoints, nac_q_direction, is_nac)
    dynmat = np.zeros(
        (args.qpoints.shape[0], args.num_band, args.num_band),
        dtype="cdouble",
        order="C",
    )
    phonoc.dynamical_matrices_with_dd_openmp_over_qpoints(
        dynmat.view(dtype="double"),
        args.qpoints,
        args.fc,
        args.svecs,
        args.multi,
        args.positions,
        args.masses,
        args.s2p,
        args.p2s,
        args.nac_q_direction,
        args.born,
        args.dielectric,
        args.rec_lattice,
        args.nac_factor,
        args.dd_q0,
        np.zeros((1, 3), dtype="double", order="C"),  # G_list, not used
        args.Lambda,
        args.is_nac * 1,
        args.is_nac_q_zero * 1,
        args.use_Wang_NAC * 1,
        hermitianize * 1,
    )
    return dynmat[0] if args.qpoints_ndim == 1 else dynmat


def get_dynamical_matrices_at_qpoints_rust(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    nac_q_direction: NDArray[np.double] | None = None,
    is_nac: bool | None = None,
    hermitianize: bool = True,
) -> NDArray[np.cdouble]:
    """Rust backend for ``get_dynamical_matrices_at_qpoints``."""
    import phonors  # type: ignore[import-untyped]

    log_dispatch("Rust", "get_dynamical_matrices_at_qpoints_rust")

    args = _prepare_dynmat_qpoints_args(dm, qpoints, nac_q_direction, is_nac)
    dynmat = np.zeros(
        (args.qpoints.shape[0], args.num_band, args.num_band),
        dtype="cdouble",
        order="C",
    )
    if args.is_nac and not args.use_Wang_NAC:
        phonors.dynamical_matrices_at_qpoints_gonze(
            dynmat,
            args.qpoints,
            args.fc,
            args.svecs,
            args.multi,
            args.masses,
            args.p2s,
            args.s2p,
            args.born,
            args.dielectric,
            args.rec_lattice,
            args.positions,
            args.dd_q0,
            args.nac_factor,
            args.Lambda,
            args.nac_q_direction if not args.is_nac_q_zero else None,
            hermitianize,
        )
    else:
        phonors.dynamical_matrices_at_qpoints(
            dynmat,
            args.qpoints,
            args.fc,
            args.svecs,
            args.multi,
            args.masses,
            args.p2s,
            args.s2p,
            args.born if args.use_Wang_NAC else None,
            args.dielectric if args.use_Wang_NAC else None,
            args.rec_lattice if args.use_Wang_NAC else None,
            args.nac_q_direction
            if (args.use_Wang_NAC and not args.is_nac_q_zero)
            else None,
            args.nac_factor,
            hermitianize,
        )
    return dynmat[0] if args.qpoints_ndim == 1 else dynmat


def get_dynamical_matrices_at_qpoints_py(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    nac_q_direction: NDArray[np.double] | None = None,
    is_nac: bool | None = None,
    hermitianize: bool = True,
) -> NDArray[np.cdouble]:
    """Pure-Python (NumPy) backend for ``get_dynamical_matrices_at_qpoints``.

    This reference path needs neither the C extension nor ``phonors``.
    It supports the non-NAC case only; a NAC input raises
    ``NotImplementedError``.  Each q-point is delegated to the per-q
    kernel ``DynamicalMatrix._run_py_dynamical_matrix``, which handles
    both full and compact force constants.

    """
    log_dispatch("Python", "get_dynamical_matrices_at_qpoints_py")

    _is_nac = isinstance(dm, DynamicalMatrixNAC) if is_nac is None else is_nac
    if _is_nac:
        raise NotImplementedError(
            "The Python backend of get_dynamical_matrices_at_qpoints supports "
            "the non-NAC case only."
        )

    _qpoints = np.array(qpoints, dtype="double", order="C")
    qpoints_ndim = _qpoints.ndim
    _qpoints = _qpoints.reshape(-1, 3)

    dynmat = np.array(
        [dm._run_py_dynamical_matrix(q, hermitianize=hermitianize) for q in _qpoints]
    )
    return dynmat[0] if qpoints_ndim == 1 else dynmat


def diagonalize_dynamical_matrices(
    dynmat: NDArray[np.cdouble],
    with_eigenvectors: bool = True,
    lang: Literal["C", "Python", "Rust"] = "Rust",  # REMOVE-AT-V5 "C"
) -> tuple[NDArray[np.double], NDArray[np.cdouble] | None]:
    """Diagonalize a batch of Hermitian dynamical matrices.

    Numerically a drop-in for ``numpy.linalg.eigh`` / ``numpy.linalg.eigvalsh``
    over a stack of Hermitian matrices.  Returns raw eigenvalues (ascending
    per q-point) and, when requested, eigenvectors stored as columns
    (``eigenvectors[q, component, band]``), matching ``numpy.linalg.eigh``.
    The ``sqrt`` / sign / unit conversion to phonon frequencies is left to
    the caller.

    With lang="Rust", the batched Rust kernel ``phonors.eigvalsh_batch``
    is used (single-threaded per matrix, parallel over q-points);
    otherwise NumPy is used.

    Parameters
    ----------
    dynmat : ndarray
        Stacked Hermitian dynamical matrices.
        shape=(n_qpoints, num_band, num_band), dtype='cdouble', order='C'
    with_eigenvectors : bool, optional
        Return eigenvectors in addition to eigenvalues. Default is True.
    lang : {"C", "Python", "Rust"}, optional
        ``"Rust"`` selects ``phonors.eigvalsh_batch`` and ``"Python"``
        the NumPy path.  ``"C"`` also selects the NumPy path, as there is
        no C implementation; it is kept for compatibility.  Default is
        ``"Rust"``.

    Returns
    -------
    eigenvalues : ndarray
        shape=(n_qpoints, num_band), dtype='double'.  Ascending per q-point.
    eigenvectors : ndarray or None
        shape=(n_qpoints, num_band, num_band), dtype='cdouble', order='C'
        when ``with_eigenvectors`` is True; otherwise None.

    """
    if lang == "Rust":
        return _diagonalize_dynamical_matrices_rust(dynmat, with_eigenvectors)
    return _diagonalize_dynamical_matrices_np(dynmat, with_eigenvectors)


def _diagonalize_dynamical_matrices_rust(
    dynmat: NDArray[np.cdouble],
    with_eigenvectors: bool,
) -> tuple[NDArray[np.double], NDArray[np.cdouble] | None]:
    """Rust backend for ``diagonalize_dynamical_matrices``."""
    import phonors  # type: ignore[import-untyped]

    log_dispatch("Rust", "diagonalize_dynamical_matrices_rust")

    dynmat = np.ascontiguousarray(dynmat, dtype="cdouble")
    n_qpoints, num_band = dynmat.shape[0], dynmat.shape[1]
    eigenvalues = np.zeros((n_qpoints, num_band), dtype="double", order="C")
    if not with_eigenvectors:
        # Values-only kernel skips the eigenvector computation and buffer.
        phonors.eigvalsh_values_batch(dynmat, eigenvalues)
        return eigenvalues, None
    eigenvectors = np.zeros((n_qpoints, num_band, num_band), dtype="cdouble", order="C")
    phonors.eigvalsh_batch(dynmat, eigenvalues, eigenvectors)
    return eigenvalues, eigenvectors


def _diagonalize_dynamical_matrices_np(
    dynmat: NDArray[np.cdouble],
    with_eigenvectors: bool,
) -> tuple[NDArray[np.double], NDArray[np.cdouble] | None]:
    """NumPy backend for ``diagonalize_dynamical_matrices``."""
    log_dispatch("Python", "diagonalize_dynamical_matrices_np")

    if with_eigenvectors:
        eigenvalues, eigenvectors = np.linalg.eigh(dynmat)
        return (
            np.ascontiguousarray(eigenvalues.real, dtype="double"),
            np.ascontiguousarray(eigenvectors, dtype="cdouble"),
        )
    eigenvalues = np.linalg.eigvalsh(dynmat)
    return np.ascontiguousarray(eigenvalues.real, dtype="double"), None


def get_phonons_at_qpoints(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    frequency_factor_to_THz: float,
    nac_q_direction: NDArray[np.double] | None = None,
    with_eigenvectors: bool = True,
    lang: Literal["C", "Rust"] | None = None,
) -> tuple[NDArray[np.double], NDArray[np.cdouble] | None]:
    """Return phonon frequencies and eigenvectors at q-points.

    Dynamical matrices at all q-points are built by
    ``get_dynamical_matrices_at_qpoints`` and diagonalized at once by
    ``diagonalize_dynamical_matrices``.  The eigenvalues are converted to
    frequencies by sqrt(|eigenvalue|) * sign(eigenvalue) *
    frequency_factor_to_THz.

    Parameters
    ----------
    dm : DynamicalMatrix
        DynamicalMatrix instance.
    qpoints : ndarray
        q-points in reduced coordinates.  shape=(n_qpoints, 3)
    frequency_factor_to_THz : float
        Factor that converts sqrt of eigenvalues to frequencies in THz.
    nac_q_direction : ndarray, optional
        See ``get_dynamical_matrices_at_qpoints``.
    with_eigenvectors : bool, optional
        Return eigenvectors in addition to frequencies.  Default is True.
    lang : {"C", "Rust"}, optional
        Backend of both building and diagonalizing.  When None (default),
        ``dm.lang`` is used.

    Returns
    -------
    frequencies : ndarray
        Frequencies in THz.  Imaginary frequencies are given as negative
        values.  shape=(n_qpoints, num_band), dtype='double'
    eigenvectors : ndarray or None
        Eigenvectors in columns.
        shape=(n_qpoints, num_band, num_band), dtype='cdouble', order='C'
        when ``with_eigenvectors`` is True; otherwise None.

    """
    _lang = lang if lang is not None else dm.lang
    dynmats = get_dynamical_matrices_at_qpoints(
        dm, qpoints, nac_q_direction=nac_q_direction, lang=_lang
    )
    eigenvalues, eigenvectors = diagonalize_dynamical_matrices(
        dynmats, with_eigenvectors=with_eigenvectors, lang=_lang
    )
    frequencies = (
        np.sqrt(np.abs(eigenvalues)) * np.sign(eigenvalues) * frequency_factor_to_THz
    )
    return frequencies, eigenvectors


@dataclasses.dataclass
class _DynmatQpointsArgs:
    qpoints: NDArray[np.double]
    qpoints_ndim: int
    fc: NDArray[np.double]
    svecs: NDArray[np.double]
    multi: NDArray[np.int64]
    masses: NDArray[np.double]
    rec_lattice: NDArray[np.double]
    positions: NDArray[np.double]
    born: NDArray[np.double]
    nac_factor: float
    dielectric: NDArray[np.double]
    nac_q_direction: NDArray[np.double]
    is_nac_q_zero: bool
    is_nac: bool
    use_Wang_NAC: bool
    dd_q0: NDArray[np.double]
    Lambda: float
    p2s: NDArray[np.int64]
    s2p: NDArray[np.int64]
    num_band: int


def _prepare_dynmat_qpoints_args(
    dm: DynamicalMatrix | DynamicalMatrixWang | DynamicalMatrixGL,
    qpoints: NDArray[np.double],
    nac_q_direction: NDArray[np.double] | None,
    is_nac: bool | None,
) -> _DynmatQpointsArgs:
    """Build the shared argument bundle consumed by both backends.

    Handles q-points reshaping, NAC mode detection (no NAC / Wang / Gonze),
    Gonze short-range fc retrieval, p2s/s2p mapping, and the dummy
    arrays that the C kernel signature requires when NAC is off.

    """
    if (
        isinstance(qpoints, np.ndarray)
        and qpoints.dtype == np.dtype("double")
        and qpoints.flags.aligned
        and qpoints.flags.owndata
        and qpoints.flags.c_contiguous
    ):
        _qpoints = qpoints
    else:
        _qpoints = np.array(qpoints, dtype="double", order="C")
    qpoints_ndim = _qpoints.ndim
    _qpoints = _qpoints.reshape(-1, 3)

    if is_nac is None:
        _is_nac = isinstance(dm, DynamicalMatrixNAC)
    else:
        _is_nac = is_nac

    (
        svecs,
        multi,
        masses,
        rec_lattice,
        positions,
        born,
        nac_factor,
        dielectric,
    ) = _extract_params(dm)

    use_Wang_NAC = False
    if _is_nac:
        if isinstance(dm, DynamicalMatrixGL):
            if dm.short_range_force_constants is None:
                dm.make_Gonze_nac_dataset()
            assert dm.short_range_force_constants is not None
            fc = dm.short_range_force_constants
            dd_q0 = dm._dd_q0
            Lambda = dm._Lambda
        elif isinstance(dm, DynamicalMatrixWang):
            use_Wang_NAC = True
            dd_q0 = np.zeros((len(positions), 3, 3), dtype="double", order="C")
            Lambda = 0.0
            fc = dm.force_constants
        else:  # pragma: no cover - DynamicalMatrixNAC base, never instantiated
            dd_q0 = np.zeros((len(positions), 3, 3), dtype="double", order="C")
            Lambda = 0.0
            fc = dm.force_constants
    else:
        dd_q0 = np.zeros((len(positions), 3, 3), dtype="double", order="C")
        Lambda = 0.0
        fc = dm.force_constants

    if nac_q_direction is None:
        is_nac_q_zero = True
        _nac_q_direction = np.zeros(3, dtype="double")
    else:
        is_nac_q_zero = False
        _nac_q_direction = np.array(nac_q_direction, dtype="double")

    p2s, s2p = get_fc_index_maps(fc, dm.primitive)

    return _DynmatQpointsArgs(
        qpoints=_qpoints,
        qpoints_ndim=qpoints_ndim,
        fc=fc,
        svecs=svecs,
        multi=multi,
        masses=masses,
        rec_lattice=rec_lattice,
        positions=positions,
        born=born,
        nac_factor=nac_factor,
        dielectric=dielectric,
        nac_q_direction=_nac_q_direction,
        is_nac_q_zero=is_nac_q_zero,
        is_nac=_is_nac,
        use_Wang_NAC=use_Wang_NAC,
        dd_q0=dd_q0,
        Lambda=Lambda,
        p2s=p2s,
        s2p=s2p,
        num_band=len(p2s) * 3,
    )


def _extract_params(
    dm: DynamicalMatrix | DynamicalMatrixNAC,
) -> tuple[
    NDArray[np.double],
    NDArray[np.int64],
    NDArray[np.double],
    NDArray[np.double],
    NDArray[np.double],
    NDArray[np.double],
    float,
    NDArray[np.double],
]:
    svecs, multi = dm.primitive.get_smallest_vectors()
    if dm.primitive.store_dense_svecs:
        _svecs = svecs
        _multi = multi
    else:
        _svecs, _multi = sparse_to_dense_svecs(svecs, multi)

    masses = dm.normalization_masses
    rec_lattice = np.array(np.linalg.inv(dm.primitive.cell), dtype="double", order="C")
    positions = dm.primitive.positions
    if isinstance(dm, DynamicalMatrixNAC):
        born = dm.born
        nac_factor = float(dm.nac_factor)
        dielectric = dm.dielectric_constant
    else:
        born = np.zeros(9)  # dummy variable
        nac_factor = 0.0  # dummy variable
        dielectric = np.zeros(9)  # dummy variable

    return (
        _svecs,
        _multi,
        masses,
        rec_lattice,
        positions,
        born,
        nac_factor,
        dielectric,
    )
