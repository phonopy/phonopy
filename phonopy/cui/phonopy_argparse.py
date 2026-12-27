# SPDX-License-Identifier: BSD-3-Clause
"""Phonopy command line argument parser."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from collections.abc import Sequence

from phonopy.cui.common_options import (
    SortedHelpFormatter,
    add_deprecated_alias,
    add_migrated_to_init_options,
    add_option,
    add_removed_options,
)

# REMOVE-AT-V5: phono3py imports them from here.
from phonopy.cui.common_options import (
    fix_deprecated_option_names as fix_deprecated_option_names,
)
from phonopy.cui.common_options import (
    show_deprecated_option_warnings as show_deprecated_option_warnings,
)
from phonopy.file_IO import is_file_phonopy_yaml
from phonopy.interface.calculator import (
    add_arguments_of_calculators,
    calculator_info,
)


def _add_shared_options(parser: argparse.ArgumentParser) -> None:
    """Add options accepted by both phonopy-init and phonopy."""
    _add_common_options(parser)
    _add_displacement_options(parser)
    _add_logging_options(parser)


def _add_cell_options(parser: argparse.ArgumentParser) -> None:
    """Add options that shape how the input cell is read."""
    add_option(parser, "--primitive-axis", prog="phonopy")
    add_option(parser, "--tolerance", prog="phonopy")
    add_option(parser, "--magmom", prog="phonopy")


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
    add_option(parser, "--nosym", prog="phonopy")
    add_option(parser, "--mass", prog="phonopy")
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
    add_option(parser, "--hdf5-compression", prog="phonopy")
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
    add_option(parser, "--save-params", prog="phonopy")


def _add_displacement_options(parser: argparse.ArgumentParser) -> None:
    """Add options that shape displacement generation."""
    add_option(parser, "--displacement", prog="phonopy")
    add_option(parser, "--random-displacements", prog="phonopy")
    add_option(parser, "--random-seed", prog="phonopy")
    add_option(parser, "--amplitude", prog="phonopy")
    # REMOVE-AT-V5
    add_deprecated_alias(parser, "--amin", dest="displacement_distance", type=float)
    parser.add_argument(
        "--amax",
        dest="displacement_distance_max",
        type=float,
        default=None,
        help=(
            "Maximum distance of displacements in random displacements. With "
            "--amax, --amplitude gives the minimum distance."
        ),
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
    add_option(parser, "--rd-auto-factor", prog="phonopy")
    add_option(parser, "--pm", prog="phonopy")


def _add_logging_options(parser: argparse.ArgumentParser) -> None:
    """Add options that control the amount of output."""
    add_option(parser, "--quiet", prog="phonopy")
    add_option(parser, "--verbose", prog="phonopy")
    add_option(parser, "--loglevel", prog="phonopy")


def _add_init_options(parser: argparse.ArgumentParser) -> None:
    """Add options that only apply to phonopy-init."""
    add_arguments_of_calculators(parser, calculator_info)
    add_option(parser, "--cell", prog="phonopy")
    add_option(parser, "--dim", prog="phonopy")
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
    add_option(parser, "--nodiag", prog="phonopy")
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
    add_option(parser, "--config", prog="phonopy")
    add_option(parser, "--alm", prog="phonopy")
    parser.add_argument(
        "--anime",
        nargs="+",
        dest="anime",
        default=None,
        help="Same as ANIME tag",
    )
    add_option(parser, "--band", prog="phonopy")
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
    add_option(parser, "--band-points", prog="phonopy")
    # REMOVE-AT-V5
    add_option(
        parser,
        "--band-indices",
        prog="phonopy",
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
    add_option(parser, "--cutoff-frequency", prog="phonopy")
    # REMOVE-AT-V5
    parser.add_argument(
        "--cutoff-radius",
        dest="cutoff_radius",
        type=float,
        default=None,
        help=(
            "Out of cutoff radius, force constants are set zero. "
            "Deprecated and will be removed in v5.0."
        ),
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
    add_option(parser, "--factor", prog="phonopy")  # REMOVE-AT-V5
    add_option(parser, "--fc-calculator", prog="phonopy")
    add_option(parser, "--fc-calculator-options", prog="phonopy")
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
    add_option(parser, "--full-fc", prog="phonopy")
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
    add_option(parser, "--fpitch", prog="phonopy")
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
    add_option(
        parser,
        "--gv-delta-q",
        prog="phonopy",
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
    # REMOVE-AT-V5
    parser.add_argument(
        "--irreps-symmetry-adapted",
        dest="irreps_symmetry_adapted",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Deprecated and will be removed in v5.0. Use --symmetry-adapted instead."
        ),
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
    add_option(parser, "--mesh", prog="phonopy")
    # REMOVE-AT-V5
    add_deprecated_alias(parser, "--mp", dest="mesh_numbers", nargs="+")
    add_option(parser, "--mlp-params", prog="phonopy")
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
    add_option(parser, "--nac-method", prog="phonopy")
    add_option(parser, "--no-fc-symmetry", prog="phonopy")
    add_option(parser, "--nomeshsym", prog="phonopy")
    add_option(parser, "--nonac", prog="phonopy")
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
    add_option(parser, "--exclude-gamma-acoustic", prog="phonopy")
    parser.add_argument(
        "--symmetrize-tetrahedra",
        dest="symmetrize_tetrahedra",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Average the tetrahedron weights of the DOS over the point group. "
            "The projected DOS is then calculated from the irreducible "
            "q-points (default: off)"
        ),
    )
    parser.add_argument(
        "--symmetry-adapted",
        dest="is_symmetry_adapted",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Same as SYMMETRY_ADAPTED tag",
    )
    add_option(parser, "--v5", prog="phonopy")  # REMOVE-AT-V6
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
    add_option(parser, "--pypolymlp", prog="phonopy")
    add_option(parser, "--qpoints", prog="phonopy")
    parser.add_argument(
        "--qpoints-format",
        dest="qpoints_format",
        default=None,
        help="Q-points output file-format",
    )
    add_option(parser, "--q-direction", prog="phonopy")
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
    add_option(parser, "--relax-atomic-positions", prog="phonopy")
    # REMOVE-AT-V5
    add_option(parser, "--rust", prog="phonopy")
    # REMOVE-AT-V5
    add_option(parser, "--legacy-backend", prog="phonopy")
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
    add_option(
        parser,
        "--sigma",
        prog="phonopy",
        help="Smearing width for DOS",
    )
    # REMOVE-AT-V5
    parser.add_argument(
        "--sscha",
        dest="sscha_iterations",
        type=int,
        default=None,
        help=(
            "Deprecated and will be removed in v5.0. Use phonopy-mlpsscha. "
            "Number of iterations in SSCHA calculation"
        ),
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
    add_option(parser, "--tmax", prog="phonopy")
    add_option(parser, "--tmin", prog="phonopy")
    add_option(parser, "--tstep", prog="phonopy")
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


# Flags removed in phonopy v4. Mapping: option_strings -> (nargs, message, url).
# url is None to show the v4 migration page.
_REMOVED_OPTIONS: dict[tuple[str, ...], tuple[int | str, str, str | None]] = {
    ("--nac",): (
        0,
        "'--nac' was removed in phonopy v4. NAC is now enabled "
        "automatically when a BORN file is present or nac_params are "
        "stored in phonopy.yaml. Use '--nonac' to disable NAC.",
        None,
    ),
}


def _reject_removed_options(parser: argparse.ArgumentParser) -> None:
    """Register removed-in-v4 flags so the parsers emit a friendly error."""
    add_removed_options(parser, _REMOVED_OPTIONS, prog="phonopy")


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
    add_migrated_to_init_options(parser, specs, prog="phonopy")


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
        formatter_class=SortedHelpFormatter,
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
        formatter_class=SortedHelpFormatter,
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
        formatter_class=SortedHelpFormatter,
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
        formatter_class=SortedHelpFormatter,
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
    use_legacy_backend: bool | None = None  # REMOVE-AT-V5
    write_dynamical_matrices: bool | None = None
    write_force_constants: bool | None = None
    writefc_format: str | None = None
