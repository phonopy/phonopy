# SPDX-License-Identifier: BSD-3-Clause
"""Phonopy command line argument parser."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from collections.abc import Sequence

from phonopy.file_IO import is_file_phonopy_yaml
from phonopy.interface.calculator import (
    add_arguments_of_calculators,
    calculator_info,
)

_CALCULATOR_DESTS = frozenset(f"{name}_mode" for name in calculator_info)


class _SortedHelpFormatter(argparse.HelpFormatter):
    """Help formatter that orders options independently of definition order.

    The options are split across shared / init / run helper functions, so
    their definition order does not give a tidy ``--help`` listing. This
    formatter sorts the display instead: ``-h`` first, then the calculator
    interface flags (alphabetically), then the remaining options
    alphabetically.

    """

    def add_arguments(self, actions):
        """Sort actions before the base formatter lays them out."""

        def sort_key(action):
            is_help = action.dest == "help"
            is_calculator = action.dest in _CALCULATOR_DESTS
            opt = (action.option_strings or [""])[0].lstrip("-").lower()
            # (help first, calculators next, then the rest), each then by name.
            return (not is_help, not is_calculator, opt)

        super().add_arguments(sorted(actions, key=sort_key))


class DeprecatedAliasAction(argparse.Action):
    """Store the value of an option given by a deprecated name.

    The value is stored in ``dest`` in the same way as by the option with the
    current name. The deprecated name that was used is appended to
    ``namespace.deprecated_aliases``, so that the command can show a warning
    after parsing. The parsed values alone do not tell which name was used.

    With ``nargs=0``, ``const`` is stored, as by ``store_const`` or
    ``store_true``.

    """

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence | None,
        option_string: str | None = None,
    ) -> None:
        """Store the value and record the deprecated name."""
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)
        used = list(getattr(namespace, "deprecated_aliases", None) or [])
        used.append(option_string)
        namespace.deprecated_aliases = used


def add_deprecated_alias(
    parser: argparse.ArgumentParser, *option_strings: str, dest: str, **kwargs
) -> None:
    """Add a deprecated name of an option.

    The option is hidden from ``--help`` and stores its value in ``dest``,
    which has to be the ``dest`` of the option with the current name. Its
    default is ``argparse.SUPPRESS``, so that it does not overwrite the
    default of that option. The names that were used are listed in
    ``args.deprecated_aliases`` after parsing (see ``DeprecatedAliasAction``).

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to which the deprecated name is added.
    option_strings : str
        Deprecated names, e.g., ``"--mp"``.
    dest : str
        ``dest`` of the option with the current name.
    kwargs
        Passed to ``parser.add_argument``, e.g., ``nargs``, ``type`` and
        ``const``. Give ``nargs=0`` and ``const=True`` for a flag.

    """
    parser.add_argument(
        *option_strings,
        dest=dest,
        action=DeprecatedAliasAction,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
        **kwargs,
    )


# REMOVE-AT-V5
def fix_deprecated_option_names(argv: list[str]) -> list[str]:
    """Replace underscore in command option name by hyphen.

    Option names with underscores are deprecated and will not be accepted
    in phonopy v5.

    """
    deprecated = []
    for i, v in enumerate(argv[1:]):
        if v.startswith("-"):
            tag = v.split("=")[0]
            if "_" in tag:
                correct_tag = tag.replace("_", "-")
                deprecated.append(tag)
                argv[i + 1] = v.replace(tag, correct_tag)

    return deprecated


# REMOVE-AT-V5
def show_deprecated_option_warnings(deprecated: list[str]) -> None:
    """Show warning when underscore is included in command option name."""
    lines = [
        "Option names with underscores are deprecated and will not be",
        "accepted in phonopy v5. Replace the underscores by dashes:",
    ]
    for tag in deprecated:
        lines.append("'%s' has to be written as '%s'." % (tag, tag.replace("_", "-")))
    maxlen = max([len(line) for line in lines])
    print("*" * maxlen)
    print("\n".join(lines))
    print("*" * maxlen)
    print("")


def _add_shared_options(parser: argparse.ArgumentParser) -> None:
    """Add options accepted by both phonopy-init and phonopy."""
    _add_common_options(parser)
    _add_displacement_options(parser)
    _add_logging_options(parser)


def _add_cell_options(parser: argparse.ArgumentParser) -> None:
    """Add options that shape how the input cell is read."""
    parser.add_argument(
        "--pa",
        "--primitive-axis",
        "--primitive-axes",
        nargs="+",
        dest="primitive_axes",
        default=None,
        help="Same as PRIMITIVE_AXES tag",
    )
    parser.add_argument(
        "--tolerance",
        dest="symmetry_tolerance",
        type=float,
        default=None,
        help="Symmetry tolerance to search",
    )
    parser.add_argument(
        "--magmom",
        nargs="+",
        dest="magmoms",
        default=None,
        help="Same as MAGMOM tag",
    )


def _add_site_mixture_options(parser: argparse.ArgumentParser) -> None:
    """Add options of site mixture, which shape the input cell of a setup."""
    parser.add_argument(
        "--site-mixture",
        nargs="+",
        dest="site_mixture",
        default=None,
        help=(
            "[Experimental] Per-atom mixture weights in the order atoms "
            "appear in the input cell. Weights within each overlapping "
            "group of atoms must sum to 1.0. By default the overlapping "
            "atoms are merged into mixed-species sites (Virtual Crystal "
            "Approximation); pass --split-site-mixture to instead keep them "
            "as separate species-resolved atoms. Note that this is per-atom "
            "and distinct from the VASP INCAR VCA tag, which lists one "
            "weight per element row in POSCAR."
        ),
    )
    parser.add_argument(
        "--split-site-mixture",
        dest="split_site_mixture",
        action="store_true",
        default=None,
        help=(
            "[Experimental] With --site-mixture, keep overlapping atoms as "
            "separate species-resolved atoms instead of merging them into "
            "mixed-species sites."
        ),
    )


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    """Add options accepted by every command flavor."""
    _add_cell_options(parser)
    parser.add_argument(
        "--nosym",
        dest="is_nosym",
        action="store_true",
        default=None,
        help="Symmetry is not imposed.",
    )
    parser.add_argument(
        "--mass",
        nargs="+",
        dest="masses",
        default=None,
        help="Same as MASS tag",
    )
    parser.add_argument(
        "--mass-ase-iupac2016",
        dest="import_ase_masses_iupac2016",
        action="store_true",
        default=None,
        help="Import atomic weights from ASE according to IUPAC 2016",
    )
    parser.add_argument(
        "--hdf5",
        dest="is_hdf5",
        action="store_true",
        default=None,
        help="Use hdf5 for force constants",
    )
    parser.add_argument(
        "--hdf5-compression",
        dest="hdf5_compression",
        default=None,
        help='hdf5 compression filter (default: "gzip") and "none" for no compression',
    )
    parser.add_argument(
        "--include-fc",
        dest="include_fc",
        action="store_true",
        default=None,
        help="Include force constants in phonopy.yaml",
    )
    parser.add_argument(
        "--include-fs",
        dest="include_fs",
        action="store_true",
        default=None,
        help="Include force sets in phonopy.yaml",
    )
    parser.add_argument(
        "--include-disp",
        dest="include_disp",
        action="store_true",
        default=None,
        help="Include displacements in phonopy.yaml",
    )
    parser.add_argument(
        "--include-all",
        dest="include_all",
        action="store_true",
        default=None,
        help="Include all output file data in phonopy.yaml",
    )
    parser.add_argument(
        "--sp",
        "--save-params",
        dest="save_params",
        action="store_true",
        default=None,
        help="Save parameters that can run phonopy in phonopy_params.yaml.",
    )


def _add_displacement_options(parser: argparse.ArgumentParser) -> None:
    """Add options that shape displacement generation."""
    parser.add_argument(
        "-d",
        "--displacement",
        dest="is_displacement",
        action="store_true",
        default=None,
        help="Create supercells with displacements",
    )
    parser.add_argument(
        "--rd",
        "--random-displacements",
        dest="random_displacements",
        default=None,
        help='Number of supercells with random displacements or "auto".',
    )
    parser.add_argument(
        "--random-seed",
        dest="random_seed",
        type=int,
        default=None,
        help="Random seed by a 32 bit unsigned integer",
    )
    parser.add_argument(
        "--amplitude",
        dest="displacement_distance",
        type=float,
        default=None,
        help=(
            "Distance of displacements and also minimum distance of displacements "
            "in random displacements"
        ),
    )
    # REMOVE-AT-V5
    add_deprecated_alias(parser, "--amin", dest="displacement_distance", type=float)
    parser.add_argument(
        "--amax",
        dest="displacement_distance_max",
        type=float,
        default=None,
        help="Maximum distance of displacements in random displacements",
    )
    parser.add_argument(
        "--amax-per-atom",
        dest="displacement_distance_per_atom",
        action="store_true",
        default=None,
        help=(
            "With --amax, draw the random displacement distance per atom "
            "instead of per supercell, uniformly over [--amplitude, --amax), so "
            "every supercell spans the whole amplitude range"
        ),
    )
    parser.add_argument(
        "--rd-auto-factor",
        dest="rd_number_estimation_factor",
        type=float,
        default=None,
        help="Factor to estimate number of supercells with random displacements",
    )
    parser.add_argument(
        "--pm",
        dest="is_plusminus_displacements",
        action="store_true",
        default=None,
        help="Set plus minus displacements",
    )


def _add_logging_options(parser: argparse.ArgumentParser) -> None:
    """Add options that control the amount of output."""
    parser.add_argument(
        "-q",
        "--quiet",
        dest="quiet",
        action="store_true",
        default=None,
        help="Print out smallest information",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        default=None,
        help="Detailed information is shown.",
    )
    parser.add_argument(
        "--loglevel",
        dest="loglevel",
        type=int,
        default=None,
        help="Log level",
    )


def _add_init_options(parser: argparse.ArgumentParser) -> None:
    """Add options that only apply to phonopy-init."""
    add_arguments_of_calculators(parser, calculator_info)
    parser.add_argument(
        "-c",
        "--cell",
        dest="cell_filename",
        metavar="FILE",
        default=None,
        help="Read unit cell",
    )
    parser.add_argument(
        "--dim",
        nargs="+",
        dest="supercell_dimension",
        default=None,
        help="Same behavior as DIM tag",
    )
    parser.add_argument(
        "-f",
        "--force-sets",
        nargs="+",
        dest="create_force_sets",
        default=None,
        help="Create FORCE_SETS",
    )
    parser.add_argument(
        "--fz",
        "--force-sets-zero",
        nargs="+",
        dest="create_force_sets_zero",
        default=None,
        help=(
            "Create FORCE_SETS. disp.yaml in the current directory and "
            "vapsrun.xml's for VASP or case.scf(m) for Wien2k as arguments "
            "are required. The first argument is that of the perfect "
            "supercell to subtract residual forces"
        ),
    )
    parser.add_argument(
        "--fc",
        "--force-constants",
        metavar="FILE",
        dest="create_force_constants",
        default=None,
        help=(
            "Create FORCE_CONSTANTS from vaspurn.xml. "
            "vasprun.xml has to be passed as argument."
        ),
    )
    parser.add_argument(
        "--symmetry",
        dest="is_check_symmetry",
        action="store_true",
        default=None,
        help="Check crystal symmetry",
    )
    parser.add_argument(
        "--nodiag",
        dest="is_nodiag",
        action="store_true",
        default=None,
        help="Set displacements parallel to axes",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--trigonal",
        dest="is_trigonal_displacements",
        action="store_true",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--wien2k-p1",
        dest="is_wien2k_p1",
        action="store_true",
        default=None,
        help="Assume Wien2k structs with displacements are P1",
    )


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    """Add options that only apply to phonopy (phonon calculation)."""
    parser.add_argument(
        "--config",
        dest="conf_filename",
        metavar="FILE",
        default=None,
        help="Phonopy configuration file",
    )
    parser.add_argument(
        "--alm",
        dest="use_alm",
        action="store_true",
        default=None,
        help="Use ALM for generating force constants",
    )
    parser.add_argument(
        "--anime",
        nargs="+",
        dest="anime",
        default=None,
        help="Same as ANIME tag",
    )
    parser.add_argument(
        "--band",
        nargs="+",
        dest="band_paths",
        default=None,
        help="Same behavior as BAND tag",
    )
    parser.add_argument(
        "--band-connection",
        dest="is_band_connection",
        action="store_true",
        default=None,
        help="Treat band crossings",
    )
    parser.add_argument(
        "--band-const-interval",
        dest="is_band_const_interval",
        action="store_true",
        default=None,
        help="Band paths are sampled with similar interval.",
    )
    parser.add_argument(
        "--band-labels",
        nargs="+",
        dest="band_labels",
        default=None,
        help="Show labels at band segments",
    )
    parser.add_argument(
        "--band-format",
        dest="band_format",
        default=None,
        help="Band structure output file-format",
    )
    parser.add_argument(
        "--band-points",
        dest="band_points",
        type=int,
        default=None,
        help=(
            "Number of points calculated on a band segment in the band structure mode"
        ),
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--bi",
        "--band-indices",
        nargs="+",
        dest="band_indices",
        default=None,
        help=(
            "Band indices to be included to calculate thermal properties. "
            "Deprecated and will be removed in v5.0."
        ),
    )
    parser.add_argument(
        "--classical",
        dest="classical",
        action="store_true",
        default=None,
        help=("Compute thermodynamic properties using classical statistics."),
    )
    parser.add_argument(
        "--cutoff-freq",
        "--cutoff-frequency",
        dest="cutoff_frequency",
        type=float,
        default=None,
        help=("Thermal properties are not calculated below this cutoff frequency."),
    )
    parser.add_argument(
        "--cutoff-radius",
        dest="cutoff_radius",
        type=float,
        default=None,
        help="Out of cutoff radius, force constants are set zero.",
    )
    parser.add_argument(
        "--dm-decimals",
        dest="dynamical_matrix_decimals",
        default=None,
        type=int,
        help="Decimals of values of decimals",
    )
    parser.add_argument(
        "--dos",
        dest="is_dos_mode",
        action="store_true",
        default=None,
        help="Calculate (P)DOS",
    )
    parser.add_argument(
        "--eigvecs",
        "--eigenvectors",
        dest="is_eigenvectors",
        action="store_true",
        default=None,
        help="Output eigenvectors",
    )
    parser.add_argument(
        "--exclude-born",
        "--exclude-nac-params",
        dest="include_nac_params",
        action="store_false",
        default=None,
        help=("Exclude born effective charge and dielectric tensor in phonopy.yaml"),
    )
    parser.add_argument(
        "--factor",
        dest="frequency_conversion_factor",
        type=float,
        default=None,
        help="Frequency unit conversion factor",
    )
    parser.add_argument(
        "--fc-calc",
        "--fc-calculator",
        dest="fc_calculator",
        default=None,
        help=("Force constants calculator"),
    )
    parser.add_argument(
        "--fc-calc-opt",
        "--fc-calculator-options",
        dest="fc_calculator_options",
        default=None,
        help=(
            "Options for force constants calculator as comma separated "
            "string with the style of key = values"
        ),
    )
    parser.add_argument(
        "--fc-decimals",
        dest="force_constants_decimals",
        type=int,
        default=None,
        help="Decimals of values of force constants",
    )
    parser.add_argument(
        "--fc-format",
        dest="fc_format",
        default=None,
        help="Force constants input/output file-format",
    )
    parser.add_argument(
        "--fc-spg-symmetry",
        dest="fc_spg_symmetry",
        action="store_true",
        default=None,
        help="Enforce space group symmetry to force constants",
    )
    parser.add_argument(
        "--fits-debye-model",
        dest="fits_debye_model",
        action="store_true",
        default=None,
        help="Fits total DOS to a Debye model",
    )
    parser.add_argument(
        "--full-fc",
        dest="is_full_fc",
        action="store_true",
        default=None,
        help="Calculate full supercell force constants matrix",
    )
    parser.add_argument(
        "--fmax",
        dest="fmax",
        type=float,
        default=None,
        help="Maximum frequency used for DOS or moment calculation",
    )
    parser.add_argument(
        "--fmin",
        dest="fmin",
        type=float,
        default=None,
        help="Minimum frequency used for DOS or moment calculation",
    )
    parser.add_argument(
        "--fpitch",
        dest="fpitch",
        type=float,
        help="Frequency pitch used for DOS or moment calculation",
    )
    parser.add_argument(
        "--gc",
        "--gamma-center",
        dest="is_gamma_center",
        action="store_true",
        default=None,
        help="Set mesh as Gamma center",
    )
    parser.add_argument(
        "--gv",
        "--group-velocity",
        dest="is_group_velocity",
        action="store_true",
        default=None,
        help="Calculate group velocities at q-points",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--gv-delta-q",
        dest="gv_delta_q",
        type=float,
        default=None,
        help=(
            "Delta-q distance used for group velocity calculation by finite "
            "difference (deprecated)"
        ),
    )
    parser.add_argument(
        "--irreps",
        "--irreps-qpoint",
        nargs="+",
        dest="irreps_qpoint",
        default=None,
        help="A q-point where characters of irreps are calculated",
    )
    parser.add_argument(
        "--legend",
        dest="is_legend",
        action="store_true",
        default=None,
        help="Legend of plots is shown in thermal displacements",
    )
    parser.add_argument(
        "--legacy-plot",
        dest="is_legacy_plot",
        action="store_true",
        default=None,
        help="Legacy style band structure pl",
    )
    parser.add_argument(
        "--irreps-symmetry-adapted",
        dest="irreps_symmetry_adapted",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Same as IRREPS_SYMMETRY_ADAPTED tag",
    )
    parser.add_argument(
        "--lcg",
        "--little-cogroup",
        dest="is_little_cogroup",
        action="store_true",
        default=None,
        help=(
            "Show irreps of little co-group (or point-group of "
            "wave vector q) instead of little group"
        ),
    )
    parser.add_argument(
        "--mesh-format",
        dest="mesh_format",
        default=None,
        help="Mesh output file-format",
    )
    parser.add_argument(
        "--modulation",
        nargs="+",
        dest="modulation",
        default=None,
        help="Same as MODULATION tag",
    )
    parser.add_argument(
        "--mesh",
        nargs="+",
        dest="mesh_numbers",
        default=None,
        help="Same behavior as MESH tag",
    )
    # REMOVE-AT-V5
    add_deprecated_alias(parser, "--mp", dest="mesh_numbers", nargs="+")
    parser.add_argument(
        "--mlp-params",
        dest="mlp_params",
        default=None,
        help=(
            "Parameters for machine learning potentials as comma separated "
            "string with the style of key = values"
        ),
    )
    parser.add_argument(
        "--moment",
        dest="is_moment",
        action="store_true",
        default=None,
        help="Calculate moment of phonon states distribution",
    )
    parser.add_argument(
        "--moment-order",
        dest="moment_order",
        default=None,
        type=int,
        help="Order of moment of phonon states distribution",
    )
    parser.add_argument(
        "--nac-method",
        dest="nac_method",
        default=None,
        help="Non-analytical term correction method: Gonze (default) or Wang",
    )
    parser.add_argument(
        "--no-fc-symmetry",
        "--no-sym-fc",
        dest="fc_symmetry",
        action="store_false",
        default=None,
        help="Do not symmetrize force constants",
    )
    parser.add_argument(
        "--nomeshsym",
        dest="is_nomeshsym",
        action="store_true",
        default=None,
        help="Symmetry is not imposed for mesh sampling.",
    )
    parser.add_argument(
        "--nonac",
        dest="is_nac",
        action="store_false",
        default=None,
        help="Non-analytical term correction",
    )
    parser.add_argument(
        "--noreadfc",
        dest="read_force_constants",
        action="store_false",
        default=None,
        help="Do not read force constants from file",
    )
    parser.add_argument(
        "--nowritemesh",
        dest="write_mesh",
        action="store_false",
        default=None,
        help="Do not write mesh.yaml or mesh.hdf5",
    )
    parser.add_argument(
        "-p",
        "--plot",
        dest="is_graph_plot",
        action="store_true",
        default=None,
        help="Plot data",
    )
    parser.add_argument(
        "--pd",
        "--projection-direction",
        nargs="+",
        dest="projection_direction",
        default=None,
        help="Same as PROJECTION_DIRECTION tag",
    )
    parser.add_argument(
        "--pdos",
        nargs="+",
        dest="pdos",
        default=None,
        help="Same as PDOS tag",
    )
    parser.add_argument(
        "--exclude-gamma-acoustic",
        dest="exclude_gamma_acoustic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Same as EXCLUDE_GAMMA_ACOUSTIC tag",
    )
    parser.add_argument(
        "--symmetry-adapted",
        dest="is_symmetry_adapted",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Same as SYMMETRY_ADAPTED tag",
    )
    parser.add_argument(
        "--pr",
        "--pretend-real",
        dest="pretend_real",
        action="store_true",
        default=None,
        help=(
            "Use imaginary frequency as real for thermal property "
            "calculation. For a testing purpose only, when a small "
            "amount of imaginary branches obtained."
        ),
    )
    parser.add_argument(
        "--pypolymlp",
        dest="use_pypolymlp",
        action="store_true",
        default=None,
        help="Use pypolymlp for generating force constants",
    )
    parser.add_argument(
        "--qpoints",
        nargs="+",
        dest="qpoints",
        default=None,
        help="Calculate at specified q-points",
    )
    parser.add_argument(
        "--qpoints-format",
        dest="qpoints_format",
        default=None,
        help="Q-points output file-format",
    )
    parser.add_argument(
        "--q-direction",
        nargs="+",
        dest="nac_q_direction",
        default=None,
        help=(
            "Direction of q-vector perturbation used for NAC at "
            "q->0, and group velocity for degenerate phonon "
            "mode in q-points mode"
        ),
    )
    parser.add_argument(
        "--rd-temperature",
        dest="rd_temperature",
        type=float,
        default=None,
        metavar="TEMPERATURE",
        help="A temperature used to generate random displacements.",
    )
    parser.add_argument(
        "--readfc-format",
        dest="readfc_format",
        default=None,
        help="Force constants input file-format",
    )
    parser.add_argument(
        "--read-qpoints",
        dest="read_qpoints",
        action="store_true",
        default=None,
        help="Read QPOINTS",
    )
    parser.add_argument(
        "--relax-atomic-positions",
        dest="relax_atomic_positions",
        action="store_true",
        default=None,
        help="Relax atomic positions using polynomial MLPs",
    )
    parser.add_argument(
        "--rust",
        dest="use_rust",
        action="store_true",
        default=None,
        help=(
            "Deprecated no-op that will be removed in v5.0. The Rust backend "
            "(phonors) is the default in phonopy v4."
        ),
    )
    parser.add_argument(
        "--legacy-backend",
        dest="use_legacy_backend",
        action="store_true",
        default=None,
        help=(
            "Use the legacy C-extension backend instead of the default Rust "
            "backend. Deprecated and will be removed in v5.0."
        ),
    )
    parser.add_argument(
        "-s",
        "--save",
        dest="is_graph_save",
        action="store_true",
        default=None,
        help="Save plot data in pdf",
    )
    parser.add_argument(
        "--show-irreps",
        dest="show_irreps",
        action="store_true",
        default=None,
        help="Show IR-Reps along with characters",
    )
    parser.add_argument(
        "--sigma",
        dest="sigma",
        default=None,
        help="Smearing width for DOS",
    )
    parser.add_argument(
        "--sscha",
        dest="sscha_iterations",
        type=int,
        default=None,
        help="Number of iterations in SSCHA calculation",
    )
    parser.add_argument(
        "-t",
        "--thermal-property",
        dest="is_thermal_properties",
        action="store_true",
        default=None,
        help="Output thermal properties",
    )
    parser.add_argument(
        "--td",
        "--thermal-displacements",
        dest="is_thermal_displacements",
        action="store_true",
        default=None,
        help="Output thermal displacements",
    )
    parser.add_argument(
        "--tdm",
        "--thermal-displacement-matrix",
        dest="is_thermal_displacement_matrices",
        action="store_true",
        default=None,
        help="Output thermal displacement matrices",
    )
    parser.add_argument(
        "--tdm-cif",
        "--thermal-displacement-matrix-cif",
        metavar="TEMPERATURE",
        dest="thermal_displacement_matrices_cif",
        type=float,
        default=None,
        help="Write cif with aniso_U for which temperature is specified",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--temperature",
        dest="temperature",
        type=float,
        default=None,
        metavar="TEMPERATURE",
        help=(
            "A temperature used to generate random displacements. Deprecated and "
            "will be removed in v5.0. Use --rd-temperature."
        ),
    )
    parser.add_argument(
        "--tmax",
        dest="tmax",
        type=float,
        default=None,
        help="Maximum calculated temperature",
    )
    parser.add_argument(
        "--tmin",
        dest="tmin",
        type=float,
        default=None,
        help="Minimum calculated temperature",
    )
    parser.add_argument(
        "--tstep",
        dest="tstep",
        type=float,
        default=None,
        help="Calculated temperature step",
    )
    parser.add_argument(
        "--writefc",
        dest="write_force_constants",
        action="store_true",
        default=None,
        help="Write FORCE_CONSTANTS",
    )
    parser.add_argument(
        "--writefc-format",
        dest="writefc_format",
        default=None,
        help="Force constants output file-format",
    )
    parser.add_argument(
        "--writedm",
        dest="write_dynamical_matrices",
        action="store_true",
        default=None,
        help=(
            "Write dynamical matrices. This has to be used "
            "with QPOINTS setting (or --qpoints)"
        ),
    )
    parser.add_argument(
        "--xyz-projection",
        dest="xyz_projection",
        action="store_true",
        default=None,
        help="Project PDOS x, y, z directions in Cartesian coordinates",
    )


class _MigratedToInitAction(argparse.Action):
    """Reject setup-only flags that moved to 'phonopy-init' in v4."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(
            2,
            f"phonopy: error: '{option_string}' is a setup operation that "
            "moved to 'phonopy-init' in v4.\n"
            "Replace 'phonopy' with 'phonopy-init' in your command.\n"
            "See https://phonopy.github.io/phonopy/migration-v4.html\n",
        )


def _make_removed_action(message: str) -> type[argparse.Action]:
    """Build an argparse Action that rejects a removed-in-v4 flag."""

    class _RemovedAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            parser.exit(
                2,
                f"phonopy: error: {message}\n"
                "See https://phonopy.github.io/phonopy/migration-v4.html\n",
            )

    return _RemovedAction


# Flags removed in phonopy v4. Mapping: option_strings -> (nargs, message).
_REMOVED_OPTIONS: dict[tuple[str, ...], tuple[int | str, str]] = {
    ("--nac",): (
        0,
        "'--nac' was removed in phonopy v4. NAC is now enabled "
        "automatically when a BORN file is present or nac_params are "
        "stored in phonopy.yaml. Use '--nonac' to disable NAC.",
    ),
}


def _reject_removed_options(parser: argparse.ArgumentParser) -> None:
    """Register removed-in-v4 flags so both parsers emit a friendly error."""
    for option_strings, (nargs, message) in _REMOVED_OPTIONS.items():
        kwargs: dict = {
            "action": _make_removed_action(message),
            "nargs": nargs,
            "help": argparse.SUPPRESS,
            "default": argparse.SUPPRESS,
        }
        if nargs == 0:
            kwargs["const"] = True
        parser.add_argument(*option_strings, **kwargs)


def _reject_init_options(parser: argparse.ArgumentParser) -> None:
    """Register setup-only flags so phonopy emits a migration error.

    Without this, argparse rejects unknown setup flags with a generic
    'unrecognized arguments' message and a long usage dump.

    """
    specs: list[tuple[tuple[str, ...], int | str]] = [
        (("-c", "--cell"), 1),
        (("--dim",), "+"),
        (("-f", "--force-sets"), "+"),
        (("--fz", "--force-sets-zero"), "+"),
        (("--fc", "--force-constants"), 1),
        (("--symmetry",), 0),
        (("--site-mixture",), "+"),
        (("--split-site-mixture",), 0),
    ]
    for option_strings, nargs in specs:
        kwargs: dict = {
            "action": _MigratedToInitAction,
            "nargs": nargs,
            "help": argparse.SUPPRESS,
            "default": argparse.SUPPRESS,
        }
        if nargs == 0:
            kwargs["const"] = True
        parser.add_argument(*option_strings, **kwargs)


# REMOVE-AT-V5: return only the parser.
def get_init_parser() -> tuple[argparse.ArgumentParser, list[str]]:
    """Return argument parser for the phonopy-init command."""
    deprecated = fix_deprecated_option_names(sys.argv)  # REMOVE-AT-V5
    parser = argparse.ArgumentParser(
        description=(
            "phonopy-init: set up supercells, displacements, FORCE_SETS or "
            "FORCE_CONSTANTS files, and inspect crystal symmetry."
        ),
        allow_abbrev=False,
        formatter_class=_SortedHelpFormatter,
    )
    _add_shared_options(parser)
    _add_site_mixture_options(parser)
    _add_init_options(parser)
    _reject_removed_options(parser)
    parser.add_argument(
        "filename",
        nargs="*",
        help=(
            "Phonopy configure file. However if the file is recognized as "
            "phonopy.yaml like file, this file is read as phonopy.yaml like file."
        ),
    )
    return parser, deprecated  # REMOVE-AT-V5


# REMOVE-AT-V5: return only the parser.
def get_collect_parser() -> tuple[argparse.ArgumentParser, list[str]]:
    """Return argument parser for the phonopy-collect command.

    This command is experimental. It offers the FORCE_SETS creation of
    phonopy-init under a name that says when it runs, and takes the
    calculator output files as positional arguments. phonopy-init keeps
    accepting -f, --fz and --fc unchanged.

    There is no -f: the files are the positional arguments. --fz takes only
    the supercell without displacement, so that the displaced ones sit where
    they always sit.

    --fc is not offered. It reads the force constants of a vasprun.xml
    directly, so it is VASP-only and looks at no displacement dataset, which
    leaves nothing of this command's shape to share.

    The calculator selection flags (--qe, --vasp, ...) are not offered: the
    calculator is recorded in phonopy_disp.yaml and read from there. The
    pre-v2 disp.yaml, which carries no calculator, is therefore read as VASP;
    use phonopy-init for it.

    A displacement dataset other than phonopy_disp.yaml is named by placing
    it first among the arguments, the way the phonopy command takes a
    phonopy.yaml-like file. There is no option for it.

    """
    deprecated = fix_deprecated_option_names(sys.argv)  # REMOVE-AT-V5
    parser = argparse.ArgumentParser(
        description=(
            "phonopy-collect: collect calculator results into a FORCE_SETS or "
            "FORCE_CONSTANTS file."
        ),
        allow_abbrev=False,
        formatter_class=_SortedHelpFormatter,
    )
    _add_common_options(parser)
    _add_logging_options(parser)
    parser.add_argument(
        "--fz",
        "--force-sets-zero",
        metavar="FILE",
        dest="perfect_filename",
        default=None,
        help=(
            "Subtract the residual forces of the supercell without "
            "displacement, whose calculator output file this is"
        ),
    )
    _reject_removed_options(parser)
    parser.add_argument(
        "force_filenames",
        nargs="*",
        metavar="FILE",
        help=(
            "Calculator output files to collect into FORCE_SETS, i.e. the "
            "argument of -f. A phonopy.yaml-like file placed first names the "
            "displacement dataset; otherwise phonopy_disp.yaml is read."
        ),
    )
    return parser, deprecated  # REMOVE-AT-V5


def resolve_collect_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Split phonopy-collect positional arguments by what the files are.

    A phonopy.yaml-like file placed first names the displacement dataset and
    is passed on as ``filename``, which is where the settings layer looks for
    it. Only the first file is examined, because reading a whole vasprun.xml
    to find out that it is not YAML is not worth its cost.

    What is left are the calculator output files of the displaced supercells.
    With --fz they follow the supercell without displacement, in the one list
    the settings layer takes.

    """
    filenames = list(getattr(args, "force_filenames", None) or [])
    args.filename = []
    args.create_force_sets = None
    args.create_force_sets_zero = None
    if (
        filenames
        and os.path.isfile(filenames[0])
        and is_file_phonopy_yaml(filenames[0])
    ):
        args.filename = [filenames.pop(0)]
    if args.perfect_filename is None:
        args.create_force_sets = filenames or None
    elif filenames:
        args.create_force_sets_zero = [args.perfect_filename] + filenames
    else:
        parser.error(
            "--fz names the supercell without displacement; the displaced "
            "ones are still needed as arguments."
        )


# REMOVE-AT-V5: return only the parser.
def get_symmetry_parser() -> tuple[argparse.ArgumentParser, list[str]]:
    """Return argument parser for the phonopy-symmetry command.

    This command is experimental. It offers the --symmetry operation of
    phonopy-init, which generates nothing and only reads a cell, prints its
    symmetry and exits. phonopy-init keeps accepting --symmetry unchanged.

    The cell is a positional argument and there is no -c. Of the options
    that phonopy-init offers alongside --symmetry, only those the operation
    actually reads are here: --nosym and --mass never reach it.

    --dim is not offered either, though it does reach the operation: it
    replaces the symmetry display with a phonopy_supercell.yaml, which is
    generation rather than inspection and suppresses what this command is
    named after. Use phonopy-init --symmetry --dim for it.

    """
    deprecated = fix_deprecated_option_names(sys.argv)  # REMOVE-AT-V5
    parser = argparse.ArgumentParser(
        description=("phonopy-symmetry: show the crystal symmetry of a unit cell."),
        allow_abbrev=False,
        formatter_class=_SortedHelpFormatter,
    )
    _add_cell_options(parser)
    _add_site_mixture_options(parser)
    _add_logging_options(parser)
    add_arguments_of_calculators(parser, calculator_info)
    _reject_removed_options(parser)
    parser.add_argument(
        "unitcell_filename",
        nargs="?",
        metavar="FILE",
        default=None,
        help=("Unit cell file. Defaults to the calculator's own default file name."),
    )
    return parser, deprecated  # REMOVE-AT-V5


def resolve_symmetry_args(args: argparse.Namespace) -> None:
    """Map phonopy-symmetry onto the settings the operation is driven by.

    ``cell_filename`` is where the settings layer looks for the input cell,
    and ``filename`` is set empty because phonopy-symmetry reads no
    configuration file. ``is_check_symmetry`` is what the whole command
    means; setting it also injects the dummy ``dim`` that lets a cell be
    read without a supercell matrix, and silences the log around the yaml
    output.

    """
    args.cell_filename = args.unitcell_filename
    args.filename = []
    args.is_check_symmetry = True


# REMOVE-AT-V5: return only the parser.
def get_run_parser() -> tuple[argparse.ArgumentParser, list[str]]:
    """Return argument parser for the phonopy command (phonon calculation)."""
    deprecated = fix_deprecated_option_names(sys.argv)  # REMOVE-AT-V5
    parser = argparse.ArgumentParser(
        description="phonopy: phonon calculation from a phonopy.yaml-like file.",
        allow_abbrev=False,
        formatter_class=_SortedHelpFormatter,
    )
    _add_shared_options(parser)
    _add_run_options(parser)
    _reject_init_options(parser)
    _reject_removed_options(parser)
    parser.add_argument("filename", nargs="*", help="phonopy.yaml like file")
    return parser, deprecated  # REMOVE-AT-V5


# REMOVE-AT-V5: return only the parser.
def get_parser(
    load_phonopy_yaml: bool = False,
) -> tuple[argparse.ArgumentParser, list[str]]:
    """Return ArgumentParser instance for the requested command flavor.

    This is kept for backward compatibility. New code should call
    ``get_init_parser`` or ``get_run_parser`` directly.

    """
    if load_phonopy_yaml:
        return get_run_parser()
    return get_init_parser()


@dataclasses.dataclass
class PhonopyMockArgs:
    """Mock args of ArgumentParser.

    Default values should be None to centralize them in Settings and
    PhonopySettings classes.

    """

    anime: str | None = None
    band_paths: str | None = None
    band_points: int | None = None
    cell_filename: str | os.PathLike | None = None
    conf_filename: str | os.PathLike | None = None
    create_force_sets: list[str | os.PathLike] | None = None
    create_force_sets_zero: list[str | os.PathLike] | None = None
    fc_symmetry: bool | None = None
    fc_spg_symmetry: bool | None = None
    filename: Sequence[os.PathLike | str] | None = None
    fmin: float | None = None
    frequency_conversion_factor: float | None = None
    hdf5_compression: str | None = None
    import_ase_masses_iupac2016: bool | None = None
    is_check_symmetry: bool | None = None
    is_eigenvectors: bool | None = None
    is_graph_plot: bool | None = None
    is_graph_save: bool | None = None
    is_hdf5: bool | None = None
    is_legend: bool | None = None
    is_displacement: bool | None = None
    log_level: int | None = None
    magmoms: str | None = None
    mesh_numbers: str | None = None
    site_mixture: str | None = None
    primitive_axes: str | None = None
    qpoints: str | None = None
    save_params: bool | None = None
    supercell_dimension: str | None = None
    thermal_displacement_matrices_cif: float | None = None
    use_pypolymlp: bool | None = None
    use_rust: bool | None = None
    use_legacy_backend: bool | None = None
    write_dynamical_matrices: bool | None = None
    write_force_constants: bool | None = None
    writefc_format: str | None = None
