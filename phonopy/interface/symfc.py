# SPDX-License-Identifier: BSD-3-Clause
"""Symfc force constants calculator interface."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from phonopy.harmonic.force_constants import (
    compact_fc_to_full_fc,
    full_fc_to_compact_fc,
)
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive
from phonopy.structure.symmetry import Symmetry


class SymfcFCSolver:
    """Interface to symfc."""

    def __init__(
        self,
        supercell: PhonopyAtoms,
        displacements: NDArray[np.double] | None = None,
        forces: NDArray[np.double] | None = None,
        symmetry: Symmetry | None = None,
        options: dict[str, Any] | None = None,
        log_level: int = 0,
    ) -> None:
        """Init method.

        Parameters
        ----------
        supercell : PhonopyAtoms
            Supercell.
        displacements : np.ndarray, optional
            Displacements. Default is None.
        forces : np.ndarray, optional.
            Forces. Default is None.
        symmetry : Symmetry, optional
            Symmetry of supercell. Default is None.
        options : dict, optional
            Options for symfc. Default is None, which gives {}.
        log_level : int, optional
            Log level. Default is 0.

        Notes
        -----
        ``is_compact_fc`` is not stored on the instance; pass it to
        ``run`` or ``solve`` per call.

        """
        if options is None:
            self._options = {}
        else:
            self._options = options

        self._supercell = supercell
        self._symmetry = symmetry
        self._log_level = log_level
        self._orders: Sequence[int] | None = None  # set by run / solve

        import symfc  # type: ignore[import-untyped]

        self._symfc: symfc.Symfc

        self._initialize(
            displacements=displacements,
            forces=forces,
        )

    @property
    def supercell(self) -> PhonopyAtoms:
        """Return supercell."""
        return self._supercell

    @property
    def force_constants(self) -> dict[int, NDArray[np.double]]:
        """Return force constants.

        Returns
        -------
        dict[int, np.ndarray]
            Force constants with order as key.

        """
        if self._orders is None or not self._symfc:
            raise RuntimeError("Run SymfcFCSolver.run() first.")
        return self._symfc.force_constants

    def run(self, orders: Sequence[int], is_compact_fc: bool = False) -> None:
        """Run symfc (compute basis set and solve in one call)."""
        self.begin_run_log(orders)
        self._orders = orders
        try:
            self._symfc.run(
                orders=orders,
                is_compact_fc=is_compact_fc,
                penalty=self._options.get("penalty"),
            )
        except scipy.linalg.LinAlgError as exc:
            exc.add_note(self._penalty_hint())
            raise
        self.end_run_log()

    def solve(self, orders: Sequence[int], is_compact_fc: bool = False) -> None:
        """Solve force constants given a pre-computed basis set.

        Use this together with ``compute_basis_set(orders=...)`` when the
        caller needs to inspect ``p2s_map`` or other basis-set-derived
        data between the two phases.

        """
        self._orders = orders
        try:
            self._symfc.solve(
                orders=orders,
                is_compact_fc=is_compact_fc,
                penalty=self._options.get("penalty"),
            )
        except scipy.linalg.LinAlgError as exc:
            exc.add_note(self._penalty_hint())
            raise

    def _penalty_hint(self) -> str:
        """Return the note added to LinAlgError of symfc.

        symfc raises scipy.linalg.LinAlgError when X^T X of the normal
        equation of the least-squares fit is not positive definite, and its
        message suggests adding supercells or a penalty.  run() and solve()
        add this note to the exception and raise it again.  The note puts
        adding supercells first, because the force constants obtained with a
        penalty depend on its value, and says how the penalty is given
        through phonopy.

        """
        penalty = self._options.get("penalty")
        if penalty is None:
            return (
                "The remedy is to add supercells with displacements to the "
                "dataset. A penalty, whose use is not encouraged in general, "
                'is set by "penalty = <value>" in FC_CALCULATOR_OPTIONS '
                "(--fc-calc-opt, or fc_calculator_options in the Python API)."
            )
        return (
            f"The equation was not solved with penalty = {penalty} given in "
            "FC_CALCULATOR_OPTIONS. The remedy is to add supercells with "
            "displacements to the dataset."
        )

    def begin_run_log(self, orders: Sequence[int]) -> None:
        """Print the symfc-start banner (no-op when log_level is 0)."""
        if not self._log_level:
            return
        print(
            "--------------------------------"
            " Symfc start "
            "-------------------------------"
        )
        self.show_credit()
        print(f"Computing {orders} order force constants.", flush=True)
        if self._options:
            print("Parameters:")
            for key, val in self._options.items():
                print(f"  {key}: {val}", flush=True)

    def end_run_log(self) -> None:
        """Print the symfc-end banner (no-op when log_level is 0)."""
        if not self._log_level:
            return
        if self._log_level == 1:
            print("Increase log-level to watch detailed symfc log.")
        print(
            "---------------------------------"
            " Symfc end "
            "--------------------------------"
        )

    @property
    def version(self) -> str:
        """Return symfc version."""
        import symfc

        return symfc.__version__

    @property
    def p2s_map(self) -> NDArray[np.int64] | None:
        """Return indices of translationally independent atoms."""
        return self._symfc.p2s_map

    @property
    def basis_set(self) -> dict[int, Any]:
        """Return basis set."""
        return self._symfc.basis_set

    def show_credit(self) -> None:
        """Show credit."""
        print(f"Symfc version {self.version} (https://github.com/symfc/symfc)")
        print("Citation: A. Seko and A. Togo, Phys. Rev. B, 110, 214302 (2024)")

    def estimate_basis_size(
        self,
        max_order: int | None = None,
        orders: list[int] | None = None,
    ) -> dict[int, int]:
        """Estimate basis size."""
        basis_sizes = self._symfc.estimate_basis_size(
            orders=orders, max_order=max_order
        )
        return basis_sizes

    def estimate_numbers_of_supercells(
        self,
        max_order: int | None = None,
        orders: list[int] | None = None,
    ) -> dict[int, int]:
        """Estimate numbers of supercells."""
        basis_sizes = self.estimate_basis_size(max_order=max_order, orders=orders)
        n_scells = {}
        for order, basis_size in basis_sizes.items():
            n_scells[order] = math.ceil(basis_size / len(self._symfc.supercell) / 3)
        return n_scells

    def compute_basis_set(
        self,
        max_order: int | None = None,
        orders: list[int] | None = None,
    ) -> dict[int, Any]:
        """Run basis set calculations and return basis sets.

        Parameters
        ----------
        max_order : int
            Maximum fc order.
        orders: list
            Orders of force constants.

        Returns
        -------
        dict[FCBasisSetBase]
            Basis sets. Keys are orders.

        """
        self._symfc.compute_basis_set(max_order=max_order, orders=orders)
        return self._symfc.basis_set

    def get_nonzero_atomic_indices_fc3(self) -> NDArray[np.bool_] | None:
        """Get nonzero atomic indices for fc3.

        Returns
        -------
        np.ndarray | None
            3D array of shape (N, N, N) where N is the number of atoms in the
            supercell. Each element is True if the corresponding atomic
            indices are nonzero in the third-order force constants, otherwise
            False. If there is no cutoff for fc3, return None.

        """
        if 3 not in self.basis_set:
            raise ValueError("Run compute_basis_set(orders=[3]) first.")

        fc_cutoff = self.basis_set[3].fc_cutoff
        if fc_cutoff is None:
            return None

        fc3_nonzero_elems = fc_cutoff.nonzero_atomic_indices_fc3()
        N = len(self._supercell)
        assert len(fc3_nonzero_elems) == N**3
        return fc3_nonzero_elems.reshape((N, N, N))

    @property
    def options(self) -> dict[str, Any]:
        """Return options."""
        return self._options

    def _initialize(
        self,
        displacements: NDArray[np.double] | None = None,
        forces: NDArray[np.double] | None = None,
    ) -> None:
        """Calculate force constants."""
        try:
            from symfc import Symfc  # type: ignore[import-untyped]
            from symfc.utils.utils import SymfcAtoms  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ModuleNotFoundError("Symfc python module was not found.") from exc

        # Mixed-species (site-mixture) supercells have no per-site atomic
        # number, so ``cell.numbers`` raises. Symfc only uses these as
        # opaque integer type labels for symmetry, which is exactly what
        # ``species_ids`` already encodes.
        if self._supercell.has_mixtures:
            numbers = self._supercell.species_ids
        else:
            numbers = self._supercell.numbers
        symfc_supercell = SymfcAtoms(
            cell=self._supercell.cell,
            scaled_positions=self._supercell.scaled_positions,
            numbers=numbers,
        )
        # Symfc finds the atomic permutations of the given operations with
        # its symprec, so the tolerance used to find the operations has to
        # be passed with them.
        symmetry_kwargs: dict[str, Any] = {}
        if self._symmetry is not None:
            symmetry_kwargs["spacegroup_operations"] = (
                self._symmetry.symmetry_operations
            )
            symmetry_kwargs["symprec"] = self._symmetry.tolerance

        self._symfc = Symfc(
            symfc_supercell,
            cutoff=self._options.get("cutoff"),
            use_mkl=self._options.get("use_mkl", False),
            log_level=self._log_level - 1 if self._log_level else 0,
            **symmetry_kwargs,
        )
        if displacements is not None and forces is not None:
            self._symfc.displacements = displacements
            self._symfc.forces = forces


_SYMFC_FLOAT_OPTIONS = ("cutoff", "memsize", "penalty")
_SYMFC_OPTIONS = (*_SYMFC_FLOAT_OPTIONS, "use_mkl")


def parse_symfc_options(
    options: str | dict[str, Any] | None, order: int, raise_on_invalid: bool = False
) -> dict[str, Any]:
    """Parse symfc options.

    Parameters
    ----------
    options : str or dict or None
        Options for symfc.  A dict is returned as it is.
    order : int
        Order of force constants.  cutoff and memsize are stored for this
        order.
    raise_on_invalid : bool, optional
        When True, an option that is not written as "key = value", an unknown
        key, and a value that cannot be read raise ValueError.  When False,
        such options are skipped, with a warning for a value that cannot be
        read.  Use True where the string is given only to symfc.  phono3py
        reads cutoff and memsize also from strings written for other force
        constants calculators, which needs False.  Default is False.

    Returns
    -------
    dict

    Notes
    -----
    Options in str are separated by commas, e.g.,

        "cutoff = 10.0, penalty = 1e-6"

    Recognized keys are cutoff, memsize and penalty (float) and use_mkl
    (true or false).  cutoff and memsize are stored per order of force
    constants, and penalty is passed to the symfc solver, which then solves
    (X^T X + penalty * I) c = X^T y.

    """
    if options is None:
        return {}
    if isinstance(options, dict):
        return options
    if not isinstance(options, str):
        raise TypeError(f"options must be str or dict, not {type(options)}.")

    options_dict: dict[str, Any] = {}
    for option in options.split(","):
        if option.strip() == "":
            continue
        if "=" not in option:
            if raise_on_invalid:
                raise ValueError(
                    f'symfc option "{option.strip()}" is not written as "key = value".'
                )
            continue
        key, val = [v.strip().lower() for v in option.split("=", 1)]
        if key not in _SYMFC_OPTIONS:
            if raise_on_invalid:
                raise ValueError(
                    f'Unknown symfc option "{key}". Recognized options are '
                    f"{', '.join(_SYMFC_OPTIONS)}."
                )
            continue
        if key in _SYMFC_FLOAT_OPTIONS:
            try:
                value = float(val)
            except ValueError as exc:
                if raise_on_invalid:
                    raise ValueError(
                        f'Value of symfc option "{key}" must be float, not "{val}".'
                    ) from exc
                print(f"Warning: {key.capitalize()} value must be float.")
                continue
            if key == "penalty":
                options_dict[key] = value
            else:
                options_dict[key] = {order: value}
        elif key == "use_mkl":
            if val == "true":
                options_dict[key] = True
            elif val == "false":
                options_dict[key] = False
            elif raise_on_invalid:
                raise ValueError(
                    f'Value of symfc option "use_mkl" must be true or false, '
                    f'not "{val}".'
                )
    return options_dict


def estimate_symfc_memory_usage(
    supercell: PhonopyAtoms,
    symmetry: Symmetry,
    order: int,
    cutoff: float | None = None,
    batch_size: int = 100,
) -> tuple[float, float]:
    """Estimate memory usage to run symfc for fc with cutoff.

    Total memory usage is memsize + memsize2. These are separated because
    they behave differently with respect to cutoff distance.

    batch_size is hardcoded to 100 because it is so in symfc.

    """
    if order not in [2, 3]:
        raise ValueError("order must be 2 or 3.")

    symfc_solver = SymfcFCSolver(
        supercell, symmetry=symmetry, options={"cutoff": {order: cutoff}}
    )
    basis_size = symfc_solver.estimate_basis_size(orders=[order])[order]
    memsize = basis_size**2 * 3 * 8 / 10**9
    memsize2 = len(supercell) * 3 * batch_size * basis_size * 8 / 10**9
    return memsize, memsize2


def estimate_symfc_cutoff_from_memsize(
    supercell: PhonopyAtoms,
    primitive: Primitive,
    symmetry: Symmetry,
    order: int,
    max_memsize: float | None = None,
    verbose: bool = False,
) -> float | None:
    """Estimate cutoff from max memory size."""
    vecs, _ = primitive.get_smallest_vectors()
    dists = (
        np.unique(np.round(np.linalg.norm(vecs @ primitive.cell, axis=-1), decimals=1))
        + 0.1
    )
    for i, cutoff in enumerate(dists[1:]):
        memsize, memsize2 = estimate_symfc_memory_usage(
            supercell,
            symmetry,
            order,
            cutoff=float(cutoff),
        )
        if max_memsize and memsize + memsize2 > max_memsize:
            return float(dists[i])

        if verbose:
            print(
                f"{cutoff:5.1f}  {memsize + memsize2:6.2f} GB "
                f"({memsize:.2f}+{memsize2:.2f})",
                flush=True,
            )

    return None


def update_symfc_cutoff_by_memsize(
    options: dict[str, Any],
    supercell: PhonopyAtoms,
    primitive: Primitive,
    symmetry: Symmetry,
    verbose: bool = False,
) -> None:
    """Update cutoff in options following max memsize.

    Note
    ----
    This function modifies the options dictionary in place.

    """
    cutoff = options.get("cutoff")
    if "memsize" not in options:
        return

    if cutoff is None:
        cutoff = {}
    for key, val in options["memsize"].items():
        if verbose:
            print(f"Estimate symfc cutoff for fc{key} by memsize of {val} GB")
        if key in (2, 3, 4):
            _cutoff = estimate_symfc_cutoff_from_memsize(
                supercell,
                primitive,
                symmetry,
                key,
                max_memsize=val,
                verbose=verbose,
            )
            if _cutoff is None:
                if verbose:
                    print(
                        "Specified memsize covers "
                        "all supercell force constants elements."
                    )
            else:
                cutoff.update({key: _cutoff})
        else:
            raise ValueError("order must be 2, 3, or 4.")
    if not cutoff:
        cutoff = None
    options["cutoff"] = cutoff
    del options["memsize"]


def symmetrize_by_projector(
    supercell: PhonopyAtoms,
    fc: NDArray[np.double],
    order: int,
    primitive: Primitive | None = None,
    options: dict[str, Any] | None = None,
    log_level: int = 0,
    show_credit: bool = False,
    symmetry: Symmetry | None = None,
) -> NDArray[np.double]:
    """Symmetrize force constants by projector method.

    Parameters
    ----------
    supercell : PhonopyAtoms
        Supercell.
    fc : np.ndarray
        Force constants to be symmetrized.
    order : int
        Order of force constants.
    primitive : Primitive, optional
        Primitive cell. If provided, it is used to check if the force constants
        are consistent with the primitive cell.
    options : dict, optional
        Options for symfc.
    log_level : int, optional
        Log level for symfc. Default is 0, which means no log.
    show_credit : bool, optional
        Whether to show credit information of symfc. Default is False.
    symmetry : Symmetry, optional
        Symmetry of supercell. The projector imposes the symmetry operations
        of this object and their tolerance is passed to symfc. Pass it to
        use the operations found by phonopy, which depend on magnetic
        moments, ``is_symmetry`` and the tolerance. Default is None, and
        then symfc searches the space group from the atomic positions and
        numbers only, with its default tolerance.

    """
    symfc = SymfcFCSolver(
        supercell, symmetry=symmetry, options=options, log_level=log_level
    )
    if show_credit and log_level:
        symfc.show_credit()
    symfc.compute_basis_set(orders=[order])
    basis_set = symfc.basis_set[order]
    if fc.shape[0] == fc.shape[1]:
        compmat = basis_set.compression_matrix.tocsc()
    else:
        if primitive is None:
            raise ValueError("Primitive cell must be provided for compact fc.")
        assert symfc.p2s_map is not None
        if (
            len(primitive.p2s_map) != len(symfc.p2s_map)
            or (primitive.p2s_map != symfc.p2s_map).any()
        ):
            # phonopy and symfc disagree on the primitive cell.  The
            # compact projection cannot be applied directly because the
            # input ``fc`` is laid out for phonopy's primitive while
            # ``compact_compression_matrix`` is built for symfc's.  Expand
            # to full FC, run the full-FC projection, then re-compact in
            # phonopy's view.
            full_fc = compact_fc_to_full_fc(primitive, fc)
            full_fc = symmetrize_by_projector(
                supercell,
                full_fc,
                order,
                primitive=primitive,
                options=options,
                log_level=log_level,
                symmetry=symmetry,
            )
            return full_fc_to_compact_fc(primitive, full_fc)
        compmat = basis_set.compact_compression_matrix.tocsc()

    # P = C.B.B^T.C^T, Phi <- P.Phi
    fc_sym = fc.ravel() @ compmat
    fc_sym = basis_set.blocked_basis_set.T @ fc_sym.T
    fc_sym = basis_set.blocked_basis_set @ fc_sym
    fc_sym = compmat @ fc_sym
    if fc.shape[0] != fc.shape[1]:
        n_lp = len(basis_set.translation_permutations)
        fc_sym *= n_lp
    return fc_sym.reshape(fc.shape)
