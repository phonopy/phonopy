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


@pytest.mark.parametrize(
    "conf,options,expected",
    [
        ("", [], False),
        ("SYMMETRIZE_TETRAHEDRA = .TRUE.\n", [], True),
        ("SYMMETRIZE_TETRAHEDRA = .FALSE.\n", [], False),
        ("", ["--symmetrize-tetrahedra"], True),
        ("", ["--no-symmetrize-tetrahedra"], False),
        ("SYMMETRIZE_TETRAHEDRA = .TRUE.\n", ["--no-symmetrize-tetrahedra"], False),
        ("SYMMETRIZE_TETRAHEDRA = .FALSE.\n", ["--symmetrize-tetrahedra"], True),
    ],
)
def test_symmetrize_tetrahedra(conf: str, options: list[str], expected: bool, tmp_path):
    """SYMMETRIZE_TETRAHEDRA tag and the option, the option taking priority."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(conf)
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(options)
    settings = PhonopyConfParser(filename=conf_filename, args=args).settings
    assert settings.symmetrize_tetrahedra is expected


@pytest.mark.parametrize("tag", ["PDOS = 1, 2", "PROJECTION_DIRECTION = 1 0 0"])
@pytest.mark.parametrize(
    "conf,expected",
    [
        ("", False),
        ("SYMMETRIZE_TETRAHEDRA = .FALSE.\n", False),
        ("SYMMETRIZE_TETRAHEDRA = .TRUE.\n", True),
        ("V5 = .TRUE.\n", True),  # REMOVE-AT-V6
        ("SYMMETRIZE_TETRAHEDRA = .TRUE.\nMESH_SYMMETRY = .FALSE.\n", False),
        ("SYMMETRIZE_TETRAHEDRA = .TRUE.\nMOMENT = .TRUE.\n", False),
    ],
)
def test_mesh_symmetry_of_projected_dos(tag: str, conf: str, expected: bool, tmp_path):
    """Projected DOS uses irreducible q-points with SYMMETRIZE_TETRAHEDRA."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(f"{tag}\n{conf}")
    settings = PhonopyConfParser(filename=conf_filename).settings
    assert settings.is_mesh_symmetry is expected
    assert settings.is_eigenvectors


# CHANGE-AT-V5: V5 and --v5 have no effect and print a warning.
# REMOVE-AT-V6
@pytest.mark.parametrize(
    "conf,options,exclude_gamma_acoustic,symmetry_adapted,symmetrize_tetrahedra",
    [
        ("", [], False, False, False),
        ("", ["--v5"], True, True, True),
        ("V5 = .TRUE.\n", [], True, True, True),
        ("V5 = .FALSE.\n", [], False, False, False),
        ("V5 = .FALSE.\n", ["--v5"], True, True, True),
        ("", ["--v5", "--no-exclude-gamma-acoustic"], False, True, True),
        ("", ["--no-symmetry-adapted", "--v5"], True, False, True),
        ("", ["--v5", "--no-symmetrize-tetrahedra"], True, True, False),
        ("V5 = .TRUE.\nSYMMETRY_ADAPTED = .FALSE.\n", [], True, False, True),
        ("V5 = .TRUE.\nSYMMETRIZE_TETRAHEDRA = .FALSE.\n", [], True, True, False),
        ("EXCLUDE_GAMMA_ACOUSTIC = .FALSE.\n", ["--v5"], False, True, True),
        ("V5 = .TRUE.\n", ["--no-symmetry-adapted"], True, False, True),
    ],
)
def test_v5(
    conf: str,
    options: list[str],
    exclude_gamma_acoustic: bool,
    symmetry_adapted: bool,
    symmetrize_tetrahedra: bool,
    tmp_path,
):
    """V5 tag and --v5 turn on the options that are not given explicitly."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(conf)
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(options)
    settings = PhonopyConfParser(filename=conf_filename, args=args).settings
    assert settings.exclude_gamma_acoustic is exclude_gamma_acoustic
    assert settings.is_symmetry_adapted is symmetry_adapted
    assert settings.symmetrize_tetrahedra is symmetrize_tetrahedra


@pytest.mark.parametrize(
    "conf,options,attr",
    [
        ("RANDOM_SEED = 5\n", ["--random-seed", "0"], "random_seed"),
        ("CUTOFF_FREQUENCY = 0.5\n", ["--cutoff-frequency", "0"], "cutoff_frequency"),
        # REMOVE-AT-V5
        ("CUTOFF_RADIUS = 5\n", ["--cutoff-radius", "0"], "cutoff_radius"),
        ("DM_DECIMALS = 5\n", ["--dm-decimals", "0"], "dm_decimals"),
        ("FC_DECIMALS = 5\n", ["--fc-decimals", "0"], "fc_decimals"),
        (
            "MOMENT = .TRUE.\nMOMENT_ORDER = 2\n",
            ["--moment-order", "0"],
            "moment_order",
        ),
        # REMOVE-AT-V5
        ("SSCHA_ITERATIONS = 5\n", ["--sscha", "0"], "sscha_iterations"),
        (
            "TDISPMAT_CIF = 300\n",
            ["--tdm-cif", "0"],
            "thermal_displacement_matrix_temperature",
        ),
        ("TMAX = 500\n", ["--tmax", "0"], "max_temperature"),
        ("TMIN = 300\n", ["--tmin", "0"], "min_temperature"),
    ],
)
def test_option_value_zero(conf: str, options: list[str], attr: str, tmp_path):
    """Value 0 of an option is used and takes priority over the tag."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(conf)
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(options)
    settings = PhonopyConfParser(filename=conf_filename, args=args).settings
    assert getattr(settings, attr) == 0


_positive_tags = [
    ("FPITCH", "--freq-pitch", "frequency_pitch"),
    # REMOVE-AT-V5
    ("FREQUENCY_CONVERSION_FACTOR", "--factor", "frequency_conversion_factor"),
    ("GV_DELTA_Q", "--gv-delta-q", "group_velocity_delta_q"),
    ("SYMMETRY_TOLERANCE", "--tolerance", "symmetry_tolerance"),
    ("TSTEP", "--tstep", "temperature_step"),
]


@pytest.mark.parametrize("tag,option,attr", _positive_tags)
@pytest.mark.parametrize("value", ["0", "-1"])
@pytest.mark.parametrize("given_by", ["tag", "option"])
def test_positive_value_invalid(
    tag: str,
    option: str,
    attr: str,
    value: str,
    given_by: str,
    tmp_path,
    capsys: pytest.CaptureFixture,
):
    """A value that is not positive stops with a message naming tag and option."""
    conf_filename = tmp_path / "phonopy.conf"
    if given_by == "tag":
        conf_filename.write_text(f"{tag} = {value}\n")
        options = []
    else:
        conf_filename.write_text("")
        options = [f"{option}={value}"]
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(options)
    with pytest.raises(SystemExit) as excinfo:
        PhonopyConfParser(filename=conf_filename, args=args)
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert f"{tag} ({option}) has to be positive, but {float(value)} was given." in out


@pytest.mark.parametrize("tag,option,attr", _positive_tags)
def test_positive_value(tag: str, option: str, attr: str, tmp_path):
    """A positive value is read from the tag, and the option takes priority."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(f"{tag} = 0.5\n")
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    settings = PhonopyConfParser(
        filename=conf_filename, args=parser.parse_args([])
    ).settings
    assert getattr(settings, attr) == 0.5
    settings = PhonopyConfParser(
        filename=conf_filename, args=parser.parse_args([option, "0.25"])
    ).settings
    assert getattr(settings, attr) == 0.25


@pytest.mark.parametrize(
    "conf,options,expected",
    [
        ("MESH = 4 4 4\n", [], [4, 4, 4]),
        ("MESH = 4 4 4\n", ["--mesh", "8", "8", "8"], [8, 8, 8]),
        ("MP = 4 4 4\n", [], [4, 4, 4]),  # REMOVE-AT-V5
        ("MP = 4 4 4\n", ["--mesh", "8", "8", "8"], [8, 8, 8]),  # REMOVE-AT-V5
    ],
)
def test_mesh_tag_and_option(
    conf: str, options: list[str], expected: list[int], tmp_path
):
    """--mesh takes priority over MESH, and MP is read as MESH."""
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text(conf)
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(options)
    settings = PhonopyConfParser(filename=conf_filename, args=args).settings
    assert settings.mesh_numbers == expected


def test_unknown_tag_ignored(tmp_path, capsys: pytest.CaptureFixture):
    """An unknown tag is ignored without a message.

    This pins the current behavior.  Whether to warn about unknown tags
    is to be decided when the handling of tags is redesigned.

    """
    conf_filename = tmp_path / "phonopy.conf"
    conf_filename.write_text("MESHH = 4 4 4\n")
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    settings = PhonopyConfParser(
        filename=conf_filename, args=parser.parse_args([])
    ).settings
    assert settings.mesh_numbers is None
    assert capsys.readouterr().out == ""
