"""Tests of phonopy settings parser."""

from __future__ import annotations

import pathlib
import re

import pytest

from phonopy.cui.phonopy_argparse import (
    fix_deprecated_option_names,  # REMOVE-AT-V5
    get_init_parser,
    get_run_parser,
)
from phonopy.cui.settings import PhonopyConfParser, parse_magmom
from phonopy.exception import MagmomValueError

_magmom_expansion_cases = [
    ("1 1 -1 -1", [1.0, 1.0, -1.0, -1.0]),
    ("2*1 2*-1", [1.0, 1.0, -1.0, -1.0]),
    ("3*0 1", [0.0, 0.0, 0.0, 1.0]),
    ("2*0 2", [0.0, 0.0, 2.0]),
    ("1*0.5", [0.5]),
]

_magmom_invalid_tokens = ["2*", "*1", "a*1", "2.5*1", "0*1", "1*2*3", "abc"]


def _parse_magmom_conf_file(magmom: str, tmp_path: pathlib.Path) -> PhonopyConfParser:
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(f"MAGMOM = {magmom}\n")
    return PhonopyConfParser(filename=conf_filename)


def _parse_magmom_option(magmom: str) -> PhonopyConfParser:
    parser, _ = get_init_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["--magmom", *magmom.split()])
    return PhonopyConfParser(args=args)


@pytest.mark.parametrize("magmom,expected", _magmom_expansion_cases)
def test_parse_magmom(magmom: str, expected: list[float]):
    """parse_magmom expands n*value."""
    assert parse_magmom(magmom) == expected


@pytest.mark.parametrize("token", _magmom_invalid_tokens)
def test_parse_magmom_invalid(token: str):
    """Invalid token given to parse_magmom raises MagmomValueError."""
    with pytest.raises(MagmomValueError, match=re.escape(f'"{token}"')):
        parse_magmom(f"1 {token}")


@pytest.mark.parametrize("magmom,expected", _magmom_expansion_cases)
def test_magmom_conf_file(magmom: str, expected: list[float], tmp_path):
    """MAGMOM tag in configuration file expands n*value."""
    conf_parser = _parse_magmom_conf_file(magmom, tmp_path)
    assert conf_parser.settings.magnetic_moments == expected


@pytest.mark.parametrize("magmom,expected", _magmom_expansion_cases)
def test_magmom_option(magmom: str, expected: list[float]):
    """--magmom option expands n*value."""
    conf_parser = _parse_magmom_option(magmom)
    assert conf_parser.settings.magnetic_moments == expected


@pytest.mark.parametrize("token", _magmom_invalid_tokens)
def test_magmom_conf_file_invalid(token: str, tmp_path):
    """Invalid token of MAGMOM tag raises MagmomValueError."""
    with pytest.raises(MagmomValueError, match=re.escape(f'"{token}"')):
        _parse_magmom_conf_file(f"1 {token}", tmp_path)


@pytest.mark.parametrize("token", _magmom_invalid_tokens)
def test_magmom_option_invalid(token: str):
    """Invalid token of --magmom option raises MagmomValueError."""
    with pytest.raises(MagmomValueError, match=re.escape(f'"{token}"')):
        _parse_magmom_option(f"1 {token}")


_modulation_header_cases = [
    ("2 2 2", [2, 2, 2]),
    ("-1 1 1 1 -1 1 1 1 -1", [-1, 1, 1, 1, -1, 1, 1, 1, -1]),
]


def _parse_modulation_conf_file(header: str, tmp_path: pathlib.Path) -> dict:
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(f"MODULATION = {header}, 0 1/2 1/2 1 2\n")
    modulation = PhonopyConfParser(filename=conf_filename).settings.modulation
    assert modulation is not None
    return modulation


@pytest.mark.parametrize("header,dimension", _modulation_header_cases)
def test_modulation_conf_file(header: str, dimension: list[int], tmp_path):
    """MODULATION header gives supercell dimension."""
    modulation = _parse_modulation_conf_file(header, tmp_path)
    assert modulation["dimension"] == dimension
    assert modulation["modulations"] == [[[0.0, 0.5, 0.5], 0, 2.0, 0]]


@pytest.mark.parametrize(
    "header", ["2 2 2 0.01", "2 2 2 0.01 0 0 2", "-1 1 1 1 -1 1 1 1 -1 0.01 0 0 2"]
)
def test_modulation_conf_file_wrong_header(header: str, tmp_path):
    """MODULATION header with a wrong number of values is rejected.

    The header used to accept a direction and the derivative order of the
    dynamical matrix after the supercell dimension.  They are no longer
    accepted.

    """
    with pytest.raises(SystemExit):
        _parse_modulation_conf_file(header, tmp_path)


@pytest.mark.parametrize("header", ["2 2 2 0.01 0 0", "-1 1 1 1 -1 1 1 1 -1 0.01 0 0"])
def test_modulation_conf_file_direction(
    header: str, tmp_path, capsys: pytest.CaptureFixture
):
    """MODULATION header with a direction after the dimension is rejected."""
    with pytest.raises(SystemExit):
        _parse_modulation_conf_file(header, tmp_path)
    assert "degeneracy_lifting_direction" in capsys.readouterr().out


# REMOVE-AT-V5
@pytest.mark.parametrize("conf,expected", [("", None), ("TRIGONAL = .TRUE.\n", True)])
def test_trigonal_conf_file(conf: str, expected: bool | None, tmp_path):
    """TRIGONAL tag is None unless given, so that no warning is emitted."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(f"DIM = 1 1 1\n{conf}")
    settings = PhonopyConfParser(filename=conf_filename).settings
    assert settings.is_trigonal_displacement is expected


def test_fc_calculator_options_conf_file(tmp_path):
    """Value of FC_CALCULATOR_OPTIONS may contain '='."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(
        "FC_CALCULATOR = SYMFC\nFC_CALCULATOR_OPTIONS = cutoff = 5.0, penalty = 1e-6\n"
    )
    settings = PhonopyConfParser(filename=conf_filename).settings
    assert settings.fc_calculator_options == "cutoff = 5.0, penalty = 1e-6"


def test_fix_deprecated_option_names():  # REMOVE-AT-V5
    """Test replacement of underscores in option names by dashes.

    Empty arguments, such as the value of ``pytest -k ''``, and arguments
    that are not options are kept as they are.

    """
    argv = ["phonopy", "", "--band_points=101", "--band-labels", "", "POSCAR_1"]
    assert fix_deprecated_option_names(argv) == ["--band_points"]
    assert argv == ["phonopy", "", "--band-points=101", "--band-labels", "", "POSCAR_1"]


@pytest.mark.parametrize(
    "conf,options,expected",
    [
        ("", [], False),
        ("SYMMETRY_ADAPTED = .TRUE.\n", [], True),
        ("SYMMETRY_ADAPTED = .FALSE.\n", [], False),
        ("", ["--symmetry-adapted"], True),
        ("", ["--no-symmetry-adapted"], False),
        ("SYMMETRY_ADAPTED = .TRUE.\n", ["--no-symmetry-adapted"], False),
        ("SYMMETRY_ADAPTED = .FALSE.\n", ["--symmetry-adapted"], True),
    ],
)
def test_symmetry_adapted(conf: str, options: list[str], expected: bool, tmp_path):
    """SYMMETRY_ADAPTED tag and --(no-)symmetry-adapted, the option taking priority."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(conf)
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(options)
    settings = PhonopyConfParser(filename=conf_filename, args=args).settings
    assert settings.is_symmetry_adapted is expected
