# SPDX-License-Identifier: BSD-3-Clause
"""Command options shared by phonopy and phono3py.

The two packages share the names, the conf tags and the argparse definitions
of the options in ``OPTION_SPECS``. Only the interface is shared: what an
option does may differ between the packages, and the documentation of each
package describes its own behavior. A help text that has to describe such a
difference is given by each package (see ``add_option``).

The helpers for deprecated option names, for options that moved to the init
command in v4 and for options removed in v4 are also shared.

"""

from __future__ import annotations

import argparse
import dataclasses
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from phonopy.interface.calculator import calculator_info

_CALCULATOR_DESTS = frozenset(f"{name}_mode" for name in calculator_info)


class SortedHelpFormatter(argparse.HelpFormatter):
    """Help formatter that orders options independently of definition order.

    The options are added by several helper functions, so their definition
    order does not give a tidy ``--help`` listing. This formatter sorts the
    display instead: ``-h`` first, then the calculator interface flags
    (alphabetically), then the remaining options alphabetically.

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


@dataclasses.dataclass(frozen=True)
class OptionSpec:
    """Definition of a command option shared by phonopy and phono3py.

    Attributes
    ----------
    option_strings : tuple[str, ...]
        Names of the option, e.g., ``("--pa", "--primitive-axis")``.
    kwargs : Mapping[str, Any]
        Passed to ``parser.add_argument``, e.g., ``dest``, ``type``,
        ``nargs``, ``action`` and ``default``.
    help : str or None
        Help text. ``{prog}`` in it is replaced by the name of the package.
        None means that each package gives its own help text, because the
        option works differently in the packages.

    """

    option_strings: tuple[str, ...]
    kwargs: Mapping[str, Any]
    help: str | None


def _spec(*option_strings: str, help: str | None, **kwargs: Any) -> OptionSpec:
    return OptionSpec(option_strings, kwargs, help)


OPTION_SPECS: dict[str, OptionSpec] = {
    "--alm": _spec(
        "--alm",
        dest="use_alm",
        action="store_true",
        default=None,
        help="Use ALM to compute force constants.",
    ),
    "--amplitude": _spec(
        "--amplitude",
        dest="displacement_distance",
        type=float,
        default=None,
        help="Distance of displacements.",
    ),
    "--band": _spec(
        "--band",
        nargs="+",
        dest="band_paths",
        default=None,
        help="Band paths. Same as the BAND tag.",
    ),
    "--band-indices": _spec(
        "--bi",
        "--band-indices",
        nargs="+",
        dest="band_indices",
        default=None,
        help=None,
    ),
    "--band-points": _spec(
        "--band-points",
        dest="band_points",
        type=int,
        default=None,
        help="Number of points calculated on each segment of the band paths.",
    ),
    "--cell": _spec(
        "-c",
        "--cell",
        dest="cell_filename",
        metavar="FILE",
        default=None,
        help="Read unit cell",
    ),
    "--config": _spec(
        "--config",
        dest="conf_filename",
        metavar="FILE",
        default=None,
        help="Configuration file of {prog}",
    ),
    "--cutoff-frequency": _spec(
        "--cutoff-freq",
        "--cutoff-frequency",
        dest="cutoff_frequency",
        type=float,
        default=None,
        help="Phonon modes below this frequency are ignored.",
    ),
    "--dim": _spec(
        "--dim",
        nargs="+",
        dest="supercell_dimension",
        default=None,
        help="Supercell dimension. Same as the DIM tag.",
    ),
    "--displacement": _spec(
        "-d",
        "--displacement",
        dest="is_displacement",
        action="store_true",
        default=None,
        help="Create supercells with displacements.",
    ),
    "--exclude-gamma-acoustic": _spec(
        "--exclude-gamma-acoustic",
        dest="exclude_gamma_acoustic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Take the three modes at Gamma with the smallest absolute "
            "frequencies as the acoustic modes, so that their small computed "
            "frequencies do not change the results."
        ),
    ),
    # REMOVE-AT-V5: phono3py also has this option. Tell phono3py before removing it.
    "--factor": _spec(
        "--factor",
        dest="frequency_conversion_factor",
        type=float,
        default=None,
        help="Frequency unit conversion factor",
    ),
    "--fc-calculator": _spec(
        "--fc-calc",
        "--fc-calculator",
        dest="fc_calculator",
        default=None,
        help="Force constants calculator",
    ),
    "--fc-calculator-options": _spec(
        "--fc-calc-opt",
        "--fc-calculator-options",
        dest="fc_calculator_options",
        default=None,
        help=(
            "Options for force constants calculator as comma separated "
            "string with the style of key = values"
        ),
    ),
    "--fpitch": _spec(
        "--fpitch",
        "--freq-pitch",
        dest="fpitch",
        type=float,
        default=None,
        help="Frequency pitch used for DOS or moment calculation",
    ),
    "--full-fc": _spec(
        "--full-fc",
        dest="is_full_fc",
        action="store_true",
        default=None,
        help="Calculate full supercell force constants matrix",
    ),
    "--gv-delta-q": _spec(
        "--gv-delta-q",
        dest="gv_delta_q",
        type=float,
        default=None,
        help=None,
    ),
    "--hdf5-compression": _spec(
        "--hdf5-compression",
        dest="hdf5_compression",
        default=None,
        help='hdf5 compression filter (default: "gzip"). "none" for no compression.',
    ),
    # REMOVE-AT-V5: phono3py also uses this option: tell phono3py before removing it.
    "--legacy-backend": _spec(
        "--legacy-backend",
        dest="use_legacy_backend",
        action="store_true",
        default=None,
        help=(
            "Use the legacy C-extension backend instead of the default Rust "
            "backend. Deprecated and will be removed in v5.0."
        ),
    ),
    "--loglevel": _spec(
        "--loglevel",
        dest="log_level",
        type=int,
        default=None,
        help="Log level",
    ),
    "--magmom": _spec(
        "--magmom",
        nargs="+",
        dest="magmoms",
        default=None,
        help="Same as MAGMOM tag",
    ),
    "--mass": _spec(
        "--mass",
        nargs="+",
        dest="masses",
        default=None,
        help="Same as MASS tag",
    ),
    "--mesh": _spec(
        "--mesh",
        nargs="+",
        dest="mesh_numbers",
        default=None,
        help="Mesh numbers. Same as the MESH tag.",
    ),
    "--mlp-params": _spec(
        "--mlp-params",
        dest="mlp_params",
        default=None,
        help=(
            "Parameters for machine learning potentials as comma separated "
            "string with the style of key = values"
        ),
    ),
    "--nac-method": _spec(
        "--nac-method",
        dest="nac_method",
        default=None,
        help="Non-analytical term correction method: Gonze (default) or Wang",
    ),
    "--no-fc-symmetry": _spec(
        "--no-fc-symmetry",
        "--no-sym-fc",
        dest="fc_symmetry",
        action="store_false",
        default=None,
        help="Do not symmetrize force constants",
    ),
    "--nodiag": _spec(
        "--nodiag",
        dest="is_nodiag",
        action="store_true",
        default=None,
        help="Set displacements parallel to axes",
    ),
    "--nomeshsym": _spec(
        "--nomeshsym",
        dest="is_nomeshsym",
        action="store_true",
        default=None,
        help="Do not use crystal symmetry on the sampling mesh.",
    ),
    "--nonac": _spec(
        "--nonac",
        dest="is_nac",
        action="store_false",
        default=None,
        help="Non-analytical term correction",
    ),
    "--nosym": _spec(
        "--nosym",
        dest="is_nosym",
        action="store_true",
        default=None,
        help="Symmetry is not imposed.",
    ),
    "--pm": _spec(
        "--pm",
        dest="is_plusminus_displacements",
        action="store_true",
        default=None,
        help="Set plus minus displacements",
    ),
    "--primitive-axis": _spec(
        "--pa",
        "--primitive-axis",
        "--primitive-axes",
        nargs="+",
        dest="primitive_axes",
        default=None,
        help="Same as the PRIMITIVE_AXES tag.",
    ),
    "--pypolymlp": _spec(
        "--pypolymlp",
        dest="use_pypolymlp",
        action="store_true",
        default=None,
        help="Use pypolymlp to compute force constants.",
    ),
    "--q-direction": _spec(
        "--q-direction",
        nargs="+",
        dest="nac_q_direction",
        default=None,
        help=(
            "Direction of q at q->0, in the reduced coordinates of the "
            "reciprocal basis vectors. It is used where the result depends on "
            "the direction, such as the non-analytical term correction."
        ),
    ),
    "--qpoints": _spec(
        "--qpoints",
        nargs="+",
        dest="qpoints",
        default=None,
        help="Calculate at specified q-points",
    ),
    "--quiet": _spec(
        "-q",
        "--quiet",
        dest="quiet",
        action="store_true",
        default=None,
        help="Print out smallest information",
    ),
    "--random-displacements": _spec(
        "--rd",
        "--random-displacements",
        dest="random_displacements",
        default=None,
        help='Number of supercells with random displacements, or "auto".',
    ),
    "--random-seed": _spec(
        "--random-seed",
        dest="random_seed",
        type=int,
        default=None,
        help="Random seed by a 32 bit unsigned integer",
    ),
    "--rd-auto-factor": _spec(
        "--rd-auto-factor",
        dest="rd_number_estimation_factor",
        type=float,
        default=None,
        help="Factor to estimate number of supercells with random displacements",
    ),
    "--relax-atomic-positions": _spec(
        "--relax-atomic-positions",
        dest="relax_atomic_positions",
        action="store_true",
        default=None,
        help="Relax atomic positions using polynomial MLPs",
    ),
    # REMOVE-AT-V5
    "--rust": _spec(
        "--rust",
        dest="use_rust",
        action="store_true",
        default=None,
        help=(
            "Deprecated no-op that will be removed in v5.0. The Rust backend "
            "(phonors) is the default in {prog} v4."
        ),
    ),
    "--save-params": _spec(
        "--sp",
        "--save-params",
        dest="save_params",
        action="store_true",
        default=None,
        help="Save parameters that can run {prog} in {prog}_params.yaml.",
    ),
    "--sigma": _spec(
        "--sigma",
        dest="sigma",
        default=None,
        help=None,
    ),
    "--tmax": _spec(
        "--tmax",
        dest="tmax",
        type=float,
        default=None,
        help="Maximum calculated temperature",
    ),
    "--tmin": _spec(
        "--tmin",
        dest="tmin",
        type=float,
        default=None,
        help="Minimum calculated temperature",
    ),
    "--tolerance": _spec(
        "--tolerance",
        dest="symmetry_tolerance",
        type=float,
        default=None,
        help="Symmetry tolerance to search",
    ),
    "--tstep": _spec(
        "--tstep",
        dest="tstep",
        type=float,
        default=None,
        help="Calculated temperature step",
    ),
    # CHANGE-AT-V5: say in the help that this option has no effect.
    # REMOVE-AT-V6
    "--v5": _spec(
        "--v5",
        dest="v5",
        action="store_true",
        default=None,
        help=(
            "Turn on the options that will be on by default in v5.0, which "
            "are listed in the documentation of --v5. Each of these options "
            "given explicitly takes precedence"
        ),
    ),
    "--verbose": _spec(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        default=None,
        help="Show detailed information.",
    ),
}


def add_option(
    parser: argparse.ArgumentParser,
    name: str,
    *,
    prog: str,
    help: str | None = None,
    **overrides: Any,
) -> None:
    """Add an option of ``OPTION_SPECS`` to a parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to which the option is added.
    name : str
        Key of ``OPTION_SPECS``, e.g., ``"--dim"``.
    prog : str
        Name of the package, ``"phonopy"`` or ``"phono3py"``. It replaces
        ``{prog}`` in the help text.
    help : str, optional
        Help text of the package. It is required when the help of the spec is
        None, and it is not accepted otherwise, so that the shared help text
        stays shared.
    overrides
        Arguments of ``parser.add_argument`` that differ in the package, e.g.,
        ``nargs`` of ``--sigma``.

    """
    spec = OPTION_SPECS[name]
    if spec.help is None and help is None:
        raise ValueError(f"The help text of {name} has to be given by {prog}.")
    if spec.help is not None and help is not None:
        raise ValueError(f"The help text of {name} is shared and cannot be given.")
    help_text = help if spec.help is None else spec.help.format(prog=prog)
    kwargs = {**spec.kwargs, **overrides}
    parser.add_argument(*spec.option_strings, help=help_text, **kwargs)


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
    parser: argparse.ArgumentParser, *option_strings: str, dest: str, **kwargs: Any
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


def _migration_v4_url(prog: str) -> str:
    return f"https://phonopy.github.io/{prog}/migration-v4.html"


def make_migrated_to_init_action(prog: str) -> type[argparse.Action]:
    """Return an action that rejects an option that moved to the init command.

    The init command is ``{prog}-init``, e.g., ``phonopy-init``.

    """

    class _MigratedToInitAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            parser.exit(
                2,
                f"{prog}: error: '{option_string}' is a setup operation that "
                f"moved to '{prog}-init' in v4.\n"
                f"Replace '{prog}' with '{prog}-init' in your command.\n"
                f"See {_migration_v4_url(prog)}\n",
            )

    return _MigratedToInitAction


def _add_rejecting_option(
    parser: argparse.ArgumentParser,
    option_strings: Sequence[str],
    nargs: int | str,
    action: type[argparse.Action],
) -> None:
    kwargs: dict[str, Any] = {
        "action": action,
        "nargs": nargs,
        "help": argparse.SUPPRESS,
        "default": argparse.SUPPRESS,
    }
    if nargs == 0:
        kwargs["const"] = True
    parser.add_argument(*option_strings, **kwargs)


def add_migrated_to_init_options(
    parser: argparse.ArgumentParser,
    specs: Sequence[tuple[Sequence[str], int | str]],
    *,
    prog: str,
) -> None:
    """Add options that moved to the init command, so that they give an error.

    Without them, argparse rejects the options with a generic 'unrecognized
    arguments' message and a long usage dump.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser of the run command.
    specs : Sequence of (option_strings, nargs)
        Names and ``nargs`` of the options.
    prog : str
        Name of the package, ``"phonopy"`` or ``"phono3py"``.

    """
    action = make_migrated_to_init_action(prog)
    for option_strings, nargs in specs:
        _add_rejecting_option(parser, option_strings, nargs, action)


def make_removed_action(
    message: str, *, prog: str, url: str | None = None
) -> type[argparse.Action]:
    """Return an action that rejects an option removed in v4.

    Parameters
    ----------
    message : str
        Explanation printed after ``{prog}: error:``.
    prog : str
        Name of the package, ``"phonopy"`` or ``"phono3py"``.
    url : str, optional
        Page shown after the message. Default is the v4 migration page of the
        package.

    """
    page = _migration_v4_url(prog) if url is None else url

    class _RemovedAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            parser.exit(2, f"{prog}: error: {message}\nSee {page}\n")

    return _RemovedAction


def add_removed_options(
    parser: argparse.ArgumentParser,
    removed: Mapping[tuple[str, ...], tuple[int | str, str, str | None]],
    *,
    prog: str,
) -> None:
    """Add options removed in v4, so that they give an error.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to which the options are added.
    removed : Mapping of option_strings to (nargs, message, url)
        ``url`` is None to show the v4 migration page of the package.
    prog : str
        Name of the package, ``"phonopy"`` or ``"phono3py"``.

    """
    for option_strings, (nargs, message, url) in removed.items():
        action = make_removed_action(message, prog=prog, url=url)
        _add_rejecting_option(parser, option_strings, nargs, action)


# REMOVE-AT-V5
def fix_deprecated_option_names(argv: list[str]) -> list[str]:
    """Replace underscore in command option name by hyphen.

    Option names with underscores are deprecated and will not be accepted
    in v5. The names given with underscores are returned.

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
def show_deprecated_option_warnings(
    deprecated: Sequence[str], prog: str = "phonopy", width: int = 76
) -> None:
    """Show a warning for option names given with underscores.

    Parameters
    ----------
    deprecated : Sequence[str]
        Option names given with underscores, as returned by
        ``fix_deprecated_option_names``.
    prog : str, optional
        Name of the package, ``"phonopy"`` or ``"phono3py"``.
    width : int, optional
        Width of the lines of the warning.

    """
    replacements = ", ".join(f"{tag} as {tag.replace('_', '-')}" for tag in deprecated)
    message = (
        "WARNING: Option names with underscores are deprecated and will not be "
        f"accepted in {prog} v5.0. Write {replacements}."
    )
    print(textwrap.fill(message, width=width))
    print("")
