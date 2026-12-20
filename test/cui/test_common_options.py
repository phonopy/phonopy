# SPDX-License-Identifier: BSD-3-Clause
"""Tests of the command options shared by phonopy and phono3py."""

from __future__ import annotations

import argparse

import pytest

from phonopy.cui.common_options import (
    OPTION_SPECS,
    add_deprecated_alias,
    add_migrated_to_init_options,
    add_option,
    add_removed_options,
    show_deprecated_option_warnings,
)


def _add_all_options(parser: argparse.ArgumentParser, prog: str) -> None:
    for name, spec in OPTION_SPECS.items():
        help_text = "Help of the package" if spec.help is None else None
        add_option(parser, name, prog=prog, help=help_text)


def test_option_specs_in_one_parser():
    """All shared options fit in one parser, with None as the defaults.

    argparse raises an error when two options share a name, so this also
    checks that the names of the specs do not overlap.

    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _add_all_options(parser, "phonopy")
    args = parser.parse_args([])
    for spec in OPTION_SPECS.values():
        assert getattr(args, spec.kwargs["dest"]) is None


def test_option_spec_keys():
    """Each key of OPTION_SPECS is one of the names of its option."""
    for name, spec in OPTION_SPECS.items():
        assert name in spec.option_strings


@pytest.mark.parametrize("prog", ["phonopy", "phono3py"])
def test_add_option_prog(prog: str):
    """The name of the package is put in the help text."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_option(parser, "--save-params", prog=prog)
    assert f"{prog}_params.yaml" in parser.format_help()


def test_add_option_help():
    """A package gives the help text only where the spec has none."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    with pytest.raises(ValueError, match="has to be given"):
        add_option(parser, "--sigma", prog="phono3py")
    with pytest.raises(ValueError, match="is shared"):
        add_option(parser, "--dim", prog="phono3py", help="Supercell")
    add_option(parser, "--sigma", prog="phono3py", help="Sigma values", nargs="+")
    args = parser.parse_args(["--sigma", "0.1", "0.2"])
    assert args.sigma == ["0.1", "0.2"]
    assert "Sigma values" in parser.format_help()


def test_shared_option_names():
    """Names that the packages spelled differently are accepted by both."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _add_all_options(parser, "phono3py")
    assert parser.parse_args(["--displacement"]).is_displacement is True
    assert parser.parse_args(["-d"]).is_displacement is True
    assert parser.parse_args(["--fpitch", "0.1"]).fpitch == pytest.approx(0.1)
    assert parser.parse_args(["--freq-pitch", "0.1"]).fpitch == pytest.approx(0.1)
    assert parser.parse_args(["--loglevel", "2"]).log_level == 2
    assert parser.parse_args(["--tmax", "300"]).tmax == pytest.approx(300.0)


def test_add_deprecated_alias():
    """A deprecated name stores the value of the option and is recorded.

    A flag with nargs=0 stores const, and the default of the option with the
    current name is kept when the deprecated name is not given.

    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--flag", dest="flag", action="store_true", default=None)
    add_deprecated_alias(parser, "--old-flag", dest="flag", nargs=0, const=True)
    parser.add_argument("--value", dest="value", type=float, default=1.0)
    add_deprecated_alias(parser, "--old-value", dest="value", type=float)

    args = parser.parse_args([])
    assert args.flag is None
    assert args.value == pytest.approx(1.0)
    assert not hasattr(args, "deprecated_aliases")

    args = parser.parse_args(["--flag", "--value", "2"])
    assert args.flag is True
    assert args.value == pytest.approx(2.0)
    assert not hasattr(args, "deprecated_aliases")

    args = parser.parse_args(["--old-flag", "--old-value", "3"])
    assert args.flag is True
    assert args.value == pytest.approx(3.0)
    assert args.deprecated_aliases == ["--old-flag", "--old-value"]
    assert "--old-flag" not in parser.format_help()


def test_migrated_to_init_options(capsys: pytest.CaptureFixture[str]):
    """An option that moved to the init command names the init command."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_migrated_to_init_options(
        parser, [(("--dim",), "+"), (("--pm",), 0)], prog="phono3py"
    )
    for argv in (["--dim", "2", "2", "2"], ["--pm"]):
        with pytest.raises(SystemExit) as excinfo:
            parser.parse_args(argv)
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert f"phono3py: error: '{argv[0]}' is a setup operation" in err
        assert "moved to 'phono3py-init' in v4." in err
        assert "Replace 'phono3py' with 'phono3py-init'" in err
        assert "https://phonopy.github.io/phono3py/migration-v4.html" in err


def test_removed_options(capsys: pytest.CaptureFixture[str]):
    """An option removed in v4 shows its message and a page."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    removed = {
        ("--old",): (0, "'--old' was removed.", None),
        ("--older",): (1, "'--older' was removed.", "https://example.org/page"),
    }
    add_removed_options(parser, removed, prog="phono3py")
    with pytest.raises(SystemExit):
        parser.parse_args(["--old"])
    err = capsys.readouterr().err
    assert "phono3py: error: '--old' was removed." in err
    assert "See https://phonopy.github.io/phono3py/migration-v4.html" in err
    with pytest.raises(SystemExit):
        parser.parse_args(["--older", "x"])
    assert "See https://example.org/page" in capsys.readouterr().err


@pytest.mark.parametrize("prog", ["phonopy", "phono3py"])
def test_show_deprecated_option_warnings(prog: str, capsys: pytest.CaptureFixture[str]):
    """The warning names the package and the names to write instead."""
    # REMOVE-AT-V5
    show_deprecated_option_warnings(["--band_points", "--mesh_format"], prog=prog)
    out = " ".join(capsys.readouterr().out.split())
    assert out.startswith("WARNING: Option names with underscores are deprecated")
    assert f"accepted in {prog} v5.0." in out
    assert (
        "Write --band_points as --band-points, --mesh_format as --mesh-format." in out
    )
