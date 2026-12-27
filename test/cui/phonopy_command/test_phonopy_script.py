# SPDX-License-Identifier: BSD-3-Clause
"""Tests of Phonopy --symmetry."""

from __future__ import annotations

import itertools
import os
import pathlib
import shutil
import sys
import tempfile
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import pytest
import yaml

import phonopy
from phonopy import Phonopy
from phonopy.cui.phonopy_argparse import (
    PhonopyMockArgs,
    get_collect_parser,
    get_init_parser,
    get_run_parser,
    get_symmetry_parser,
    resolve_collect_args,
    resolve_symmetry_args,
)
from phonopy.cui.phonopy_script import (
    _auto_primitive_axes,
    _detect_collect_operation,
    _detect_init_operation,
    _prepare_dataset_by_pypolymlp,
    _print_settings,
    main,
)
from phonopy.cui.settings import PhonopyConfParser, PhonopySettings
from phonopy.exception import PypolymlpDevelopmentError, PypolymlpFileNotFoundError
from phonopy.file_IO import write_FORCE_SETS
from phonopy.structure.atomic_data import set_atomic_data
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.cells import Primitive

cwd = pathlib.Path(__file__).parent


@pytest.mark.parametrize("is_ncl", [False, True])
def test_phonopy_disp_Cr(is_ncl: bool):
    """Test phonopy -d option."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            cell_filename = cwd / "POSCAR-unitcell_Cr"
            if is_ncl:
                magmoms = "0 0 1 0 0 -1"
            else:
                magmoms = "1 -1"

            argparse_control = _get_phonopy_args(
                cell_filename=cell_filename,
                supercell_dimension="2 2 2",
                is_displacement=True,
                magmoms=magmoms,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            magmom_file_path = pathlib.Path("MAGMOM")
            assert magmom_file_path.exists()
            with open(magmom_file_path) as f:
                vals = [float(v) for v in f.readline().split()[2:]]

            if is_ncl:
                np.testing.assert_allclose(
                    vals,
                    np.ravel([[0, 0, 1]] * 8 + [[0, 0, -1]] * 8),  # type: ignore
                )
            else:
                np.testing.assert_allclose(vals, [1.0] * 8 + [-1.0] * 8)

            for created_filename in [
                "MAGMOM",
                "POSCAR-001",
                "SPOSCAR",
                "phonopy_disp.yaml",
            ]:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_create_force_sets():
    """Test phonopy --create-force-sets command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "NaCl" / "vasprun.xml-001.xz",
                    cwd / "NaCl" / "vasprun.xml-002.xz",
                ],
                load_phonopy_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("FORCE_SETS",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "NaCl" / "vasprun.xml-002.xz",
                    cwd / "NaCl" / "vasprun.xml-001.xz",
                ],
            )
            with pytest.raises(RuntimeError) as excinfo:
                main(**argparse_control)

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_create_force_sets_GeSn_vca():
    """Phonopy -f on a real GeSn 99/1 VCA vasprun.xml writes the expected FORCE_SETS.

    Exercises the CLI ``phonopy -f vasprun.xml -c phonopy_disp.yaml`` path
    on a mixture supercell. The supercell has 16 sites but the SPOSCAR
    was written with ``for_vca=True`` so VASP returned 32 force
    rows; the writer must therefore emit Type-1 with line 1 = 32, and
    the disp atom number must be a 1..16 site index (gamma layout).

    """
    fixtures = cwd / ".." / ".." / "interface"
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                cell_filename=fixtures / "GeSn-vca-phonopy_disp.yaml",
                create_force_sets=[fixtures / "GeSn-vca-vasprun-001.xml.xz"],
                load_phonopy_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            written = pathlib.Path("FORCE_SETS")
            assert written.exists()
            lines = written.read_text().splitlines()
            assert int(lines[0].strip()) == 32  # n_expanded on line 1
            assert int(lines[1].strip()) == 1  # one displacement
            body = [ln.strip() for ln in lines[2:] if ln.strip()]
            atom_number = int(body[0])
            assert 1 <= atom_number <= 16  # 1-based site index

            # Compare against the bundled reference FORCE_SETS.
            from phonopy.file_IO import parse_FORCE_SETS

            ref = parse_FORCE_SETS(filename=fixtures / "GeSn-vca-FORCE_SETS")
            got = parse_FORCE_SETS(filename=written)
            assert got["natom"] == ref["natom"] == 32
            assert got["first_atoms"][0]["number"] == ref["first_atoms"][0]["number"]
            np.testing.assert_allclose(
                got["first_atoms"][0]["displacement"],
                ref["first_atoms"][0]["displacement"],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                got["first_atoms"][0]["forces"],
                ref["first_atoms"][0]["forces"],
                atol=1e-9,
            )
            written.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phonopy_load_GeSn_vca():
    """Phonopy-load on a GeSn 99/1 site-mixture bundle writes valid force constants.

    Drops phonopy_disp.yaml and FORCE_SETS into the cwd (mirroring how a
    user would have them after running ``phonopy -f``) and invokes the
    phonopy-load entry point with ``--writefc`` so that the resulting
    force constants are persisted as ``FORCE_CONSTANTS``. Verifying the
    written file's shape inside pytest exercises the entire mixture
    pipeline (yaml round-trip, expanded FORCE_SETS parse, FC-time
    reduction, default symfc fc-calculator, FC writer).

    """
    import shutil

    from phonopy.file_IO import parse_FORCE_CONSTANTS

    fixtures = cwd / ".." / ".." / "interface"
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            shutil.copy(
                fixtures / "GeSn-vca-phonopy_disp.yaml",
                pathlib.Path("phonopy_disp.yaml"),
            )
            shutil.copy(fixtures / "GeSn-vca-FORCE_SETS", pathlib.Path("FORCE_SETS"))

            argparse_control = _get_phonopy_args(
                filename=pathlib.Path("phonopy_disp.yaml"),
                load_phonopy_yaml=True,
                write_force_constants=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            assert pathlib.Path("phonopy.yaml").exists()
            assert pathlib.Path("FORCE_CONSTANTS").exists()

            fc = parse_FORCE_CONSTANTS(filename="FORCE_CONSTANTS")
            n_sites = 16  # GeSn 2x2x2 mixture supercell
            assert fc.ndim == 4
            assert fc.shape[1] == n_sites
            assert fc.shape[2:] == (3, 3)

            pathlib.Path("phonopy.yaml").unlink()
            pathlib.Path("FORCE_CONSTANTS").unlink()
            pathlib.Path("phonopy_disp.yaml").unlink()
            pathlib.Path("FORCE_SETS").unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_create_force_sets_zero():
    """Test phonopy --force-sets-zero command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "vaspruns_SnO2" / "phonopy_disp.yaml.xz",
                create_force_sets_zero=[
                    cwd / "vaspruns_SnO2" / "vasprun.xml-000.xz",
                    cwd / "vaspruns_SnO2" / "vasprun.xml-001.xz",
                    cwd / "vaspruns_SnO2" / "vasprun.xml-002.xz",
                    cwd / "vaspruns_SnO2" / "vasprun.xml-003.xz",
                ],
                load_phonopy_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("FORCE_SETS",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("save_params", [False, True])
def test_create_force_sets_rd(save_params: bool):
    """Test phonopy with random displacements."""

    def check_supercell_energies(num_force_files: int):
        ph = phonopy.load("phonopy_params.yaml", produce_fc=False)
        np.testing.assert_allclose(
            ph.supercell_energies,
            [-223.886324, -223.875031, -223.880732][:num_force_files],
        )

    if save_params:
        created_filenames = ("phonopy_params.yaml",)
    else:
        created_filenames = ("FORCE_SETS",)

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "vaspruns_NaCl_rd" / "phonopy_disp.yaml.xz",
                create_force_sets_zero=[
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00000.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00001.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00002.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00003.xml.xz",
                ],
                load_phonopy_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(3)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            # Allows less number of force files (three disps in phonopy_disp.yaml).
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "vaspruns_NaCl_rd" / "phonopy_disp.yaml.xz",
                create_force_sets_zero=[
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00000.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00001.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00002.xml.xz",
                ],
                load_phonopy_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(2)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "vaspruns_NaCl_rd" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00001.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00002.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00003.xml.xz",
                ],
                load_phonopy_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(3)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

            # Allows less number of force files (three disps in phonopy_disp.yaml).
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "vaspruns_NaCl_rd" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00001.xml.xz",
                    cwd / "vaspruns_NaCl_rd" / "vasprun-00002.xml.xz",
                ],
                load_phonopy_yaml=False,
                save_params=save_params,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if save_params:
                check_supercell_energies(2)

            for created_filename in created_filenames:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("load_phonopy_yaml", [False, True])
def test_phonopy_load(load_phonopy_yaml: bool):
    """Test phonopy/phonopy-load command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                load_phonopy_yaml=load_phonopy_yaml,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("load_phonopy_yaml", [False, True])
def test_unit_conversion_factor(load_phonopy_yaml: bool):
    """Test unit_conversion_factor using phonopy/phonopy-load command."""
    # REMOVE-AT-V5
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-fd.yaml.xz",
                band_paths="0 0 0 0 0 1/2",
                frequency_conversion_factor=100,
                load_phonopy_yaml=load_phonopy_yaml,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if load_phonopy_yaml:
                ref_freq = 47.3113552091
            else:
                ref_freq = 29.4784373936
            with open("band.yaml") as f:
                band = yaml.safe_load(f)
                assert band["phonon"][0]["band"][5]["frequency"] == pytest.approx(
                    ref_freq
                )

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "band.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("load_phonopy_yaml", [False, True])
def test_unit_conversion_factor_QE(load_phonopy_yaml: bool):
    """Test unit_conversion_factor for QE using phonopy/phonopy-load command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-QE.yaml.xz",
                band_paths="0 0 0 0 0 1/2",
                load_phonopy_yaml=load_phonopy_yaml,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            if load_phonopy_yaml:
                ref_freq = 7.3823649712
            else:
                ref_freq = 4.5382475036
            with open("band.yaml") as f:
                band = yaml.safe_load(f)
                assert band["phonon"][0]["band"][5]["frequency"] == pytest.approx(
                    ref_freq
                )

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "band.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phonopy_is_check_symmetry():
    """Test phonopy --symmetry command with phonopy.yaml input structure."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                load_phonopy_yaml=False,
                is_check_symmetry=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy --symmetry command.
            file_path = pathlib.Path("phonopy_symcells.yaml")
            assert file_path.exists()
            ph = phonopy.load(file_path)
            assert type(ph.unitcell) is PhonopyAtoms
            assert type(ph.primitive) is Primitive
            file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_conf_file():
    """Test phonopy CONFILE."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / "dim.conf",
                cell_filename=cwd / "POSCAR-unitcell_Cr",
                load_phonopy_yaml=False,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("POSCAR-001", "SPOSCAR", "phonopy_disp.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_config_option():
    """Test phonopy-yaml --config."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "mesh.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "mesh.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_configuration_file_as_positional_argument(
    capsys: pytest.CaptureFixture[str],
):
    """Configuration file given as positional argument is an error.

    phonopy_disp.yaml is placed in the current directory, where it would be
    read in place of the configuration file if the file were ignored.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            shutil.copy(
                cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                "phonopy_disp.yaml.xz",
            )
            conf_filename = cwd / "mesh.conf"
            argparse_control = _get_phonopy_args(
                filename=conf_filename,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1

            out = capsys.readouterr().out
            assert (
                f'"{conf_filename}" could not be read as a phonopy.yaml-like file.'
                in out
            )
            assert (
                f'If "{conf_filename}" is a configuration file, give it by --config.'
                in out
            )

            pathlib.Path("phonopy_disp.yaml.xz").unlink()
            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("log_level", [0, 1])
def test_no_forces_is_reported(capsys: pytest.CaptureFixture[str], log_level: int):
    """Missing forces are reported with how to give them, also at log_level 0."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            filename = cwd / ".." / ".." / "phonopy_disp_NaCl.yaml"
            argparse_control = _get_phonopy_args(
                filename=filename,
                load_phonopy_yaml=True,
                log_level=log_level,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1

            out = capsys.readouterr().out
            assert f'"{filename}" has no forces, and "FORCE_SETS" was not found.' in out
            assert '"phonopy-init -f"' in out

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_no_displacement_dataset_is_reported(capsys: pytest.CaptureFixture[str]):
    """Missing displacement dataset is reported with how to generate it."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            with open(cwd / ".." / ".." / "phonopy_disp_NaCl.yaml") as f:
                yaml_data = yaml.safe_load(f)
            del yaml_data["displacements"]
            with open("phonopy.yaml", "w") as w:
                yaml.safe_dump(yaml_data, w)

            argparse_control = _get_phonopy_args(load_phonopy_yaml=True)
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1

            out = capsys.readouterr().out
            assert (
                'Displacement dataset was not found, and "FORCE_SETS" was not found.'
                in out
            )
            assert '"phonopy-init -d"' in out

            pathlib.Path("phonopy.yaml").unlink()
            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_anime():
    """Test phonopy/phonopy-load command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                anime="0 0 0",
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            _ls()

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "anime.ascii"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_tdm_cif():
    """Test phonopy command with thermal displacement matrices cif output."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                thermal_displacement_matrices_cif=1000,
                mesh_numbers="5 5 5",
                fmin=1e-2,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy-load script.
            for created_filename in (
                "phonopy.yaml",
                "tdispmat.cif",
                "thermal_displacement_matrices.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "hdf5_compression,with_eigenvectors",
    itertools.product(["gzip", "None"], [True, False]),
)
def test_band_h5py(hdf5_compression: str, with_eigenvectors: bool):
    """Test phonopy band structure output in HDF5 format."""
    pytest.importorskip("matplotlib")
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                band_paths="0 0 0 1/2 1/2 1/2",
                band_points=11,
                load_phonopy_yaml=True,
                is_graph_plot=True,
                is_graph_save=True,
                is_hdf5=True,
                is_eigenvectors=with_eigenvectors,
                hdf5_compression=hdf5_compression,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "band.hdf5", "band.pdf"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

                if created_filename == "band.hdf5":
                    with h5py.File(file_path, "r") as f:
                        if hdf5_compression == "None":
                            assert f["frequency"].compression is None  # type: ignore
                        else:
                            assert f["frequency"].compression == hdf5_compression  # type: ignore
                        if with_eigenvectors:
                            assert "eigenvector" in f
                        else:
                            assert "eigenvector" not in f

                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "hdf5_compression,with_eigenvectors",
    itertools.product(["gzip", "None"], [True, False]),
)
def test_mesh_h5py(hdf5_compression: str, with_eigenvectors: bool):
    """Test phonopy mesh output in HDF5 format."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                mesh_numbers="3 3 3",
                load_phonopy_yaml=True,
                is_hdf5=True,
                is_eigenvectors=with_eigenvectors,
                hdf5_compression=hdf5_compression,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "mesh.hdf5"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

                if created_filename == "mesh.hdf5":
                    with h5py.File(file_path, "r") as f:
                        if hdf5_compression == "None":
                            assert f["frequency"].compression is None  # type: ignore
                        else:
                            assert f["frequency"].compression == hdf5_compression  # type: ignore
                        if with_eigenvectors:
                            assert "eigenvector" in f
                        else:
                            assert "eigenvector" not in f

                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "hdf5_compression,with_eigenvectors,write_dynamical_matrices",
    itertools.product(["gzip", "None"], [True, False], [True, False]),
)
def test_qpoints_h5py(
    hdf5_compression: str, with_eigenvectors: bool, write_dynamical_matrices: bool
):
    """Test phonopy qpoints output in HDF5 format."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                qpoints="0 0 0 0 0 0.5",
                load_phonopy_yaml=True,
                is_hdf5=True,
                is_eigenvectors=with_eigenvectors,
                write_dynamical_matrices=write_dynamical_matrices,
                hdf5_compression=hdf5_compression,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            # Clean files created by phonopy-load script.
            for created_filename in ("phonopy.yaml", "qpoints.hdf5"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()

                if created_filename == "qpoints.hdf5":
                    with h5py.File(file_path, "r") as f:
                        if hdf5_compression == "None":
                            assert f["frequency"].compression is None  # type: ignore
                        else:
                            assert f["frequency"].compression == hdf5_compression  # type: ignore
                        if with_eigenvectors:
                            assert "eigenvector" in f
                        else:
                            assert "eigenvector" not in f
                        if write_dynamical_matrices:
                            assert "dynamical_matrix" in f
                        else:
                            assert "dynamical_matrix" not in f

                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_import_masses_from_ASE():
    """Test import masses from ASE."""
    pytest.importorskip("ase")

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / ".." / ".." / "POSCAR_NaCl",
                supercell_dimension="1 1 1",
                is_displacement=True,
                primitive_axes="auto",
                load_phonopy_yaml=False,
                import_ase_masses_iupac2016=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            ph = phonopy.load("phonopy_disp.yaml", produce_fc=False)
            masses = ph.unitcell.masses
            assert masses[-1] == pytest.approx(35.45, abs=1e-3)

            for created_filename in (
                "POSCAR-001",
                "POSCAR-002",
                "SPOSCAR",
                "phonopy_disp.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            # Reset default atomic masses.
            set_atomic_data()
            os.chdir(original_cwd)


def test_thermal_properties():
    """Test phonopy --tprop command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "tprop.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in (
                "phonopy.yaml",
                "mesh.yaml",
                "thermal_properties.yaml",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_total_dos():
    """Test phonopy --dos command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "dos.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("phonopy.yaml", "mesh.yaml", "total_dos.dat"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("symmetrize_tetrahedra", [True, False])
def test_total_dos_symmetrize_tetrahedra(
    symmetrize_tetrahedra: bool,
    ph_srtio3: Phonopy,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """SYMMETRIZE_TETRAHEDRA is passed to the calculation of the total DOS."""
    monkeypatch.chdir(tmp_path)
    conf_file = tmp_path / "dos.conf"
    conf_file.write_text(
        "DOS = .TRUE.\nMESH = 7 7 7\nDOS_RANGE = 0 25 0.2\nWRITE_MESH = .FALSE.\n"
        f"SYMMETRIZE_TETRAHEDRA = .{symmetrize_tetrahedra}.\n"
    )
    argparse_control = _get_phonopy_args(
        filename=cwd / ".." / ".." / "phonopy_SrTiO3.yaml.xz",
        conf_filename=conf_file,
        load_phonopy_yaml=True,
    )
    with pytest.raises(SystemExit) as excinfo:
        main(**argparse_control)
    assert excinfo.value.code == 0

    ph_srtio3.run_mesh([7, 7, 7])
    dos_ref = {
        symmetrize: ph_srtio3.run_total_dos(
            freq_min=0,
            freq_max=25,
            freq_pitch=0.2,
            symmetrize_tetrahedra=symmetrize,
        ).dos
        for symmetrize in (True, False)
    }
    tolerance = dos_ref[True].max() * 1e-3
    assert np.abs(dos_ref[True] - dos_ref[False]).max() > tolerance * 10
    dos = np.loadtxt("total_dos.dat")[:, 1]
    np.testing.assert_allclose(dos, dos_ref[symmetrize_tetrahedra], atol=tolerance)


def test_pdos():
    """Test phonopy --pdos command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "pdos.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("phonopy.yaml", "mesh.yaml", "projected_dos.dat"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("symmetrize_tetrahedra", [True, False])
def test_pdos_symmetrize_tetrahedra(
    symmetrize_tetrahedra: bool,
    ph_zr3n4: Phonopy,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Projected DOS is calculated from irreducible q-points with the tag."""
    monkeypatch.chdir(tmp_path)
    conf_file = tmp_path / "pdos.conf"
    conf_file.write_text(
        "PDOS = AUTO\nMESH = 5 5 5\nDOS_RANGE = 0 25 0.2\n"
        f"SYMMETRIZE_TETRAHEDRA = .{symmetrize_tetrahedra}.\n"
    )
    argparse_control = _get_phonopy_args(
        filename=cwd / ".." / ".." / "phonopy_params_Zr3N4.yaml",
        conf_filename=conf_file,
        load_phonopy_yaml=True,
    )
    with pytest.raises(SystemExit) as excinfo:
        main(**argparse_control)
    assert excinfo.value.code == 0

    with open("mesh.yaml") as f:
        num_qpoints = yaml.safe_load(f)["nqpoint"]
    assert (num_qpoints < 5**3) is symmetrize_tetrahedra
    pdos = np.loadtxt("projected_dos.dat")[:, 1:].T
    map_atoms = ph_zr3n4.primitive_symmetry.map_atoms
    difference = np.abs(pdos - pdos[map_atoms]).max() / pdos.max()
    if symmetrize_tetrahedra:
        assert difference < 1e-6
    else:
        assert difference > 1e-3


def test_irreps():
    """Test phonopy --irreps command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "irreps.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("phonopy.yaml", "irreps.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "extra_conf,is_used",
    [
        ("SYMMETRY_ADAPTED = .TRUE.\n", True),
        ("SYMMETRY_ADAPTED = .TRUE.\nQ_DIRECTION = 1 0 0\n", False),
        ("IRREPS_SYMMETRY_ADAPTED = .TRUE.\n", True),  # REMOVE-AT-V5
        # REMOVE-AT-V5
        ("IRREPS_SYMMETRY_ADAPTED = .TRUE.\nQ_DIRECTION = 1 0 0\n", False),
    ],
)
def test_irreps_symmetry_adapted(
    extra_conf: str,
    is_used: bool,
    capsys: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
):
    """Test IRREPS with SYMMETRY_ADAPTED.

    With Q_DIRECTION at Gamma, the log says that SYMMETRY_ADAPTED is not used,
    and the warning with the names of the Python API is not shown.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            conf_file = pathlib.Path("irreps.conf")
            conf_file.write_text("IRREPS = 0 0 0\n" + extra_conf)
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=conf_file,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            out = capsys.readouterr().out
            assert ("little group of q (SYMMETRY_ADAPTED)" in out) is is_used
            assert ("WARNING: SYMMETRY_ADAPTED is not used" in out) is not is_used
            assert not [w for w in recwarn if "nac_q_direction" in str(w.message)]

            for created_filename in ("phonopy.yaml", "irreps.yaml", "irreps.conf"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists(), f"{created_filename} was not created"
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "extra_conf,warning_text",
    [
        ("NAC_METHOD = GONZE\n", None),
        ("NAC_METHOD = WANG\n", "NAC_METHOD = WANG"),
        ("PRIMITIVE_AXES = P\nNAC = .FALSE.\n", "PRIMITIVE_AXES (--pa)"),
    ],
)
def test_symmetry_adapted(
    extra_conf: str,
    warning_text: str | None,
    capsys: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
):
    """Test BAND with SYMMETRY_ADAPTED.

    With the NAC method of Wang and with a cell that is not primitive, the
    log says why SYMMETRY_ADAPTED is not used, and the warnings of the solvers
    with the names of the Python API are not shown.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            conf_file = pathlib.Path("band.conf")
            conf_file.write_text(
                "BAND = 0 0 0 1/2 0 1/2\nSYMMETRY_ADAPTED = .TRUE.\n" + extra_conf
            )
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=conf_file,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            out = capsys.readouterr().out
            assert "Diagonalization by symmetry (SYMMETRY_ADAPTED): on" in out
            if warning_text is None:
                assert "SYMMETRY_ADAPTED is not used" not in out
            else:
                assert "WARNING: SYMMETRY_ADAPTED is not used" in out
                assert warning_text in out
            assert not [w for w in recwarn if "is_symmetry_adapted" in str(w.message)]

            for created_filename in ("phonopy.yaml", "band.yaml", "band.conf"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists(), f"{created_filename} was not created"
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_thermal_displacements():
    """Test phonopy --thermal-displacements command."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "td.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in ("phonopy.yaml", "thermal_displacements.yaml"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists(), f"{created_filename} was not created"
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "tag,output_filename",
    [
        ("TDISP", "thermal_displacements.yaml"),
        ("TDISPMAT", "thermal_displacement_matrices.yaml"),
    ],
)
def test_thermal_displacements_exclude_gamma_acoustic(
    tag: str, output_filename: str, capsys: pytest.CaptureFixture[str]
):
    """Test EXCLUDE_GAMMA_ACOUSTIC with TDISP and TDISPMAT."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            conf_file = pathlib.Path("td.conf")
            conf_file.write_text(
                f"{tag} = .TRUE.\nEXCLUDE_GAMMA_ACOUSTIC = .TRUE.\nMESH = 5 5 5\n"
                "TMIN = 100\nTMAX = 100\nTSTEP = 100\n"
            )
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=conf_file,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            assert "EXCLUDE_GAMMA_ACOUSTIC" in capsys.readouterr().out

            for created_filename in ("phonopy.yaml", output_filename, "td.conf"):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists(), f"{created_filename} was not created"
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "tag", ["TDISP = .TRUE.", "TDISPMAT = .TRUE.", "TDISPMAT_CIF = 300"]
)
def test_thermal_displacements_negative_fmin(
    tag: str, capsys: pytest.CaptureFixture[str]
):
    """Negative FMIN is reported with the tag and the value to change."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            conf_file = pathlib.Path("td.conf")
            conf_file.write_text(f"{tag}\nFMIN = -1\nMESH = 5 5 5\n")
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=conf_file,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1

            out = capsys.readouterr().out
            assert "FMIN (--fmin) has to be 0 or larger" in out
            assert "-1.0 was given" in out

            conf_file.unlink()
            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_band_mesh():
    """Test phonopy band+mesh (band_mesh) mode."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=cwd / "band_mesh.conf",
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            for created_filename in (
                "phonopy.yaml",
                "band.yaml",
                "mesh.yaml",
                "total_dos.dat",
            ):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("load_phonopy_yaml", [False, True])
def test_use_pypolymlp_develop(load_phonopy_yaml: bool):
    """Test phonopy --pypolymlp when develop_or_load_pypolymlp succeeds.

    When use_pypolymlp=True and the dataset contains forces, the dataset should
    be moved to mlp_dataset and develop_or_load_pypolymlp should be called.
    Without --rd or -d, the script finalizes and exits with code 0.

    Since pypolymlp is not exectued using MagicMock, polymlp.yaml is not created.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-rd.yaml.xz",
                use_pypolymlp=True,
                load_phonopy_yaml=load_phonopy_yaml,
            )
            with patch(
                "phonopy.cui.phonopy_script.develop_or_load_pypolymlp"
            ) as mock_develop:
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 0
                mock_develop.assert_called_once()

            for created_filename in ("phonopy.yaml",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("load_phonopy_yaml", [False, True])
def test_use_pypolymlp_load_with_displacement_only_dataset(load_phonopy_yaml: bool):
    """Test phonopy --pypolymlp with a displacement-only dataset.

    When use_pypolymlp=True and the dataset contains displacements but no forces
    (e.g. from phonopy_disp.yaml), the dataset must not be moved to mlp_dataset.
    It is discarded so that an existing MLP (polymlp.yaml) is loaded instead of
    triggering training. This used to raise AssertionError before the MLP was
    even loaded.

    Since develop_or_load_pypolymlp is replaced by MagicMock, polymlp.yaml is
    neither read nor created.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_disp_NaCl.yaml",
                use_pypolymlp=True,
                load_phonopy_yaml=load_phonopy_yaml,
            )

            captured = {}

            def _capture(phonon, *args, **kwargs):
                captured["mlp_dataset"] = phonon.mlp_dataset
                captured["dataset"] = phonon.dataset

            with patch(
                "phonopy.cui.phonopy_script.develop_or_load_pypolymlp",
                side_effect=_capture,
            ) as mock_develop:
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 0
                mock_develop.assert_called_once()

            # Displacement-only dataset is discarded, not used as training data.
            assert captured["mlp_dataset"] is None
            assert captured["dataset"] is None

            for created_filename in ("phonopy.yaml",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()

            _check_no_files()

        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "error_class",
    [PypolymlpDevelopmentError, PypolymlpFileNotFoundError],
)
def test_use_pypolymlp_develop_error(error_class: type):
    """Test phonopy --pypolymlp when develop_or_load_pypolymlp raises an error.

    PypolymlpDevelopmentError and PypolymlpFileNotFoundError should both cause
    the script to print an error message and exit with code 1.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-rd.yaml.xz",
                use_pypolymlp=True,
                load_phonopy_yaml=True,
            )
            with patch(
                "phonopy.cui.phonopy_script.develop_or_load_pypolymlp",
                side_effect=error_class("test error"),
            ):
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 1

            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_use_pypolymlp_type1_dataset_error(capsys: pytest.CaptureFixture[str]):
    """Test phonopy --pypolymlp with type-1 FORCE_SETS.

    Type-1 dataset cannot be used for training, so the script prints an error
    message and exits with code 1 without calling develop_or_load_pypolymlp.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            shutil.copy(
                cwd / ".." / ".." / "phonopy_disp_NaCl.yaml", "phonopy_disp.yaml"
            )
            shutil.copy(cwd / ".." / ".." / "FORCE_SETS_NaCl", "FORCE_SETS")
            argparse_control = _get_phonopy_args(
                use_pypolymlp=True,
                load_phonopy_yaml=True,
            )
            with patch(
                "phonopy.cui.phonopy_script.develop_or_load_pypolymlp"
            ) as mock_develop:
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 1
                mock_develop.assert_not_called()

            out = capsys.readouterr().out
            assert "cannot be used for\ntraining MLPs." in out

            for created_filename in ("phonopy_disp.yaml", "FORCE_SETS"):
                pathlib.Path(created_filename).unlink()
            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_use_pypolymlp_without_supercell_energies_error(
    capsys: pytest.CaptureFixture[str],
):
    """Test phonopy --pypolymlp with type-2 FORCE_SETS.

    FORCE_SETS has no supercell energies, which are needed for training, so the
    script prints an error message and exits with code 1 without calling
    develop_or_load_pypolymlp.

    """
    ph = phonopy.load(
        cwd / ".." / ".." / "phonopy_params_NaCl-rd.yaml.xz", produce_fc=False
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        try:
            ph.save("phonopy_disp.yaml", settings={"force_sets": False})
            write_FORCE_SETS(
                {"displacements": ph.displacements, "forces": ph.forces},
                filename="FORCE_SETS",
            )
            argparse_control = _get_phonopy_args(
                use_pypolymlp=True,
                load_phonopy_yaml=True,
            )
            with patch(
                "phonopy.cui.phonopy_script.develop_or_load_pypolymlp"
            ) as mock_develop:
                with pytest.raises(SystemExit) as excinfo:
                    main(**argparse_control)
                assert excinfo.value.code == 1
                mock_develop.assert_not_called()

            out = capsys.readouterr().out
            assert "Supercell energies are needed for training MLPs" in out

            for created_filename in ("phonopy_disp.yaml", "FORCE_SETS"):
                pathlib.Path(created_filename).unlink()
            _check_no_files()

        finally:
            os.chdir(original_cwd)


def test_phonopy_run_mode_rejects_init_flag(capsys: pytest.CaptureFixture[str]):
    """Phonopy in mode='run' errors when an init-only flag like -d is given."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                cell_filename=cwd / "POSCAR-unitcell_Cr",
                supercell_dimension="2 2 2",
                is_displacement=True,
                primitive_axes="P",
            )
            argparse_control["mode"] = "run"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1
            captured = capsys.readouterr()
            assert "phonopy-init" in captured.out
        finally:
            os.chdir(original_cwd)


def test_phonopy_init_mode_requires_init_flag(capsys: pytest.CaptureFixture[str]):
    """Phonopy-init (mode='init') errors when no init flag is given."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
            )
            argparse_control["mode"] = "init"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1
            captured = capsys.readouterr()
            assert "No setup operation" in captured.out
        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "flags", [["--site-mixture", "0.5", "0.5"], ["--split-site-mixture"]]
)
def test_site_mixture_flags_only_in_init_parser(
    flags: list[str], capsys: pytest.CaptureFixture[str]
):
    """--site-mixture and --split-site-mixture shape the cell of a setup.

    phonopy-init accepts them, and phonopy rejects them with a message that
    points to phonopy-init.

    """
    parser, _ = get_init_parser()  # REMOVE-AT-V5
    parser.parse_args(["-c", "POSCAR", "-d", "--dim", "1", "1", "1"] + flags)

    parser, _ = get_run_parser()  # REMOVE-AT-V5
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["phonopy_disp.yaml"] + flags)
    assert excinfo.value.code == 2
    assert "phonopy-init" in capsys.readouterr().err


def test_run_parser_accepts_displacement_flag():
    """The phonopy (run) parser accepts -d instead of rejecting it at parse time.

    -d is a shared flag now: the run parser must parse it (so --pypolymlp -d can
    proceed), deferring the setup-operation decision to the settings-level gate.

    """
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["phonopy_disp.yaml", "-d", "--pypolymlp"])
    assert args.is_displacement is True
    assert args.use_pypolymlp is True

    args = parser.parse_args(["phonopy_disp.yaml", "-d"])
    assert args.is_displacement is True


def test_run_parser_accepts_displacement_distance_flags():
    """The run parser accepts the options shaping the displacements -d/--rd make.

    --amplitude (--amin) sets the distance and --rd-auto-factor the estimated
    number of snapshots; both reach the pypolymlp displacement path, so leaving
    them on phonopy-init alone would make '--pypolymlp -d' unable to set them.

    """
    parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = parser.parse_args(
        ["phonopy_disp.yaml", "--pypolymlp", "-d", "--amplitude", "0.03"]
    )
    assert args.displacement_distance == pytest.approx(0.03)
    assert args.is_displacement is True
    assert args.use_pypolymlp is True

    args = parser.parse_args(
        ["phonopy_disp.yaml", "--pypolymlp", "--rd", "auto", "--rd-auto-factor", "3"]
    )
    assert args.rd_number_estimation_factor == pytest.approx(3.0)

    # REMOVE-AT-V5: --amin is a deprecated name of --amplitude.
    args = parser.parse_args(["phonopy_disp.yaml", "--amin", "0.05"])
    assert args.displacement_distance == pytest.approx(0.05)
    assert args.deprecated_aliases == ["--amin"]
    args = parser.parse_args(["phonopy_disp.yaml", "--amplitude", "0.05"])
    assert args.displacement_distance == pytest.approx(0.05)
    assert not hasattr(args, "deprecated_aliases")


@pytest.mark.parametrize("log_level,expected", [(1, True), (0, False)])
def test_run_mode_hint_respects_log_level(
    log_level: int, expected: bool, capsys: pytest.CaptureFixture[str]
):
    """The 'no run mode' hint is silenced by -q like every other log message.

    The hint used to print unconditionally, so --quiet still emitted it.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "NaCl" / "vasprun.xml-001.xz",
                    cwd / "NaCl" / "vasprun.xml-002.xz",
                ],
                load_phonopy_yaml=False,
            )
            with pytest.raises(SystemExit):
                main(**argparse_control)
            capsys.readouterr()

            # No run mode is requested, so the hint is the thing under test.
            argparse_control = _get_phonopy_args(
                filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                log_level=log_level,
            )
            with pytest.raises(SystemExit):
                main(**argparse_control)

            out = capsys.readouterr().out
            assert ("No run mode was specified" in out) is expected
        finally:
            os.chdir(original_cwd)


def test_run_mode_hint_suppressed_by_writefc(capsys: pytest.CaptureFixture[str]):
    """Writing force constants is a job in itself, so the hint is not shown.

    Force constants without a phonon calculation is a common use, and the
    hint would read as a complaint about a run that did what was asked.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "NaCl" / "vasprun.xml-001.xz",
                    cwd / "NaCl" / "vasprun.xml-002.xz",
                ],
                load_phonopy_yaml=False,
            )
            with pytest.raises(SystemExit):
                main(**argparse_control)
            capsys.readouterr()

            argparse_control = _get_phonopy_args(
                filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                write_force_constants=True,
            )
            with pytest.raises(SystemExit):
                main(**argparse_control)

            out = capsys.readouterr().out
            assert "Force constants are written" in out
            assert "No run mode was specified" not in out
        finally:
            os.chdir(original_cwd)


def test_prepare_dataset_by_pypolymlp_passes_displacement_options():
    """--amplitude, --amax and --pm reach generate_displacements unchanged.

    The pypolymlp path used to hardcode the distance and plus-minus policy, so
    these options were silently unavailable to '--pypolymlp -d / --rd'.

    """
    settings = PhonopySettings()
    settings.displacement_distance = 0.05
    settings.displacement_distance_max = 1.5
    settings.random_displacements = 40
    settings.random_seed = 7

    phonon = MagicMock()
    _prepare_dataset_by_pypolymlp(phonon, settings, log_level=0)

    kwargs = phonon.generate_displacements.call_args.kwargs
    assert kwargs["distance"] == pytest.approx(0.05)
    assert kwargs["max_distance"] == pytest.approx(1.5)
    assert kwargs["number_of_snapshots"] == 40
    assert kwargs["random_seed"] == 7
    # 'auto' is passed through, not coerced: MLP forces are numerically clean
    # enough that plus-minus pairs need not be forced here.
    assert kwargs["is_plusminus"] == "auto"
    phonon.evaluate_mlp.assert_called_once()


@pytest.mark.parametrize("is_plusminus", [True, False])
def test_prepare_dataset_by_pypolymlp_honors_explicit_plusminus(is_plusminus: bool):
    """An explicit --pm or PM = .FALSE. reaches generate_displacements verbatim."""
    settings = PhonopySettings()
    settings.is_plusminus_displacement = is_plusminus
    settings.random_displacements = 10

    phonon = MagicMock()
    _prepare_dataset_by_pypolymlp(phonon, settings, log_level=0)

    kwargs = phonon.generate_displacements.call_args.kwargs
    assert kwargs["is_plusminus"] is is_plusminus
    # The distance still falls back to the pypolymlp default.
    assert kwargs["distance"] == pytest.approx(0.01)


def test_prepare_dataset_by_pypolymlp_reports_effective_options(
    capsys: pytest.CaptureFixture[str],
):
    """The distance and plus-minus choice actually used are printed.

    Neither is visible in the command line when left at its default, and the
    distance default (0.01) is specific to this path, so the log is the only
    place a user can confirm what the MLP was evaluated on.

    """
    settings = PhonopySettings()
    settings.displacement_distance_max = 1.5

    phonon = MagicMock()
    _prepare_dataset_by_pypolymlp(phonon, settings, log_level=1)

    out = capsys.readouterr().out
    assert "Displacement distance: 0.01 - 1.5" in out
    assert "Plus-minus displacements: auto" in out


def test_init_parser_still_accepts_displacement_distance_flags():
    """phonopy-init keeps the distance options after they became shared."""
    parser, _ = get_init_parser()  # REMOVE-AT-V5
    args = parser.parse_args(
        ["-c", "POSCAR", "--dim", "2", "2", "2", "-d", "--amplitude", "0.03"]
    )
    assert args.displacement_distance == pytest.approx(0.03)

    args = parser.parse_args(
        ["-c", "POSCAR", "--dim", "2", "2", "2"]
        + ["--rd", "auto", "--rd-auto-factor", "3"]
    )
    assert args.rd_number_estimation_factor == pytest.approx(3.0)


def test_parsers_accept_amax_per_atom():
    """Both parsers accept --amax-per-atom.

    The per-atom draw shapes the same random displacements as --amax, so it has
    to be reachable from 'phonopy-init --rd' and from '--pypolymlp --rd' alike.

    """
    init_parser, _ = get_init_parser()  # REMOVE-AT-V5
    args = init_parser.parse_args(
        ["-c", "POSCAR", "--dim", "2", "2", "2"]
        + ["--rd", "100", "--amplitude", "0.03", "--amax", "1.5", "--amax-per-atom"]
    )
    assert args.displacement_distance_per_atom is True
    assert args.displacement_distance_max == pytest.approx(1.5)

    run_parser, _ = get_run_parser()  # REMOVE-AT-V5
    args = run_parser.parse_args(
        ["phonopy_disp.yaml", "--pypolymlp", "--rd", "100", "--amax", "1.5"]
        + ["--amax-per-atom"]
    )
    assert args.displacement_distance_per_atom is True

    # Absent, it stays None so that Settings owns the default.
    args = init_parser.parse_args(
        ["-c", "POSCAR", "--dim", "2", "2", "2", "--rd", "10"]
    )
    assert args.displacement_distance_per_atom is None


@pytest.mark.parametrize("value", ["ATOM", "atom", "Atom"])
def test_displacement_distance_sampling_tag(tmp_path, value: str):
    """The conf tag selects the sampling unit regardless of its case."""
    conf = tmp_path / "sampling.conf"
    conf.write_text(f"DISPLACEMENT_DISTANCE_SAMPLING = {value}\n")

    settings = PhonopyConfParser(filename=conf).settings
    assert settings.displacement_distance_sampling == "atom"


def test_displacement_distance_sampling_tag_defaults_to_supercell(tmp_path):
    """Without the tag the per-supercell draw is kept."""
    conf = tmp_path / "sampling.conf"
    conf.write_text("DISPLACEMENT_DISTANCE_MAX = 1.5\n")

    settings = PhonopyConfParser(filename=conf).settings
    assert settings.displacement_distance_sampling == "supercell"


def test_displacement_distance_sampling_tag_rejects_unknown_value(tmp_path):
    """An unknown value fails rather than falling back to per-supercell.

    The tag takes a name rather than .TRUE./.FALSE., so a typo is possible and
    would otherwise silently produce the default sampling.

    """
    conf = tmp_path / "sampling.conf"
    conf.write_text("DISPLACEMENT_DISTANCE_SAMPLING = PER_ATOM\n")

    with pytest.raises(SystemExit):
        PhonopyConfParser(filename=conf)


def test_amax_per_atom_flag_sets_sampling_tag():
    """--amax-per-atom selects the ATOM value of the tag.

    The flag takes no value, so it has to be translated into the tag the same
    way --alm selects FC_CALCULATOR = alm.

    """
    parser, _ = get_init_parser()  # REMOVE-AT-V5
    args = parser.parse_args(
        ["-c", "POSCAR", "--dim", "2", "2", "2"]
        + ["--rd", "10", "--amax", "1.5", "--amax-per-atom"]
    )
    settings = PhonopyConfParser(args=args).settings
    assert settings.displacement_distance_sampling == "atom"

    args = parser.parse_args(
        ["-c", "POSCAR", "--dim", "2", "2", "2", "--rd", "10", "--amax", "1.5"]
    )
    settings = PhonopyConfParser(args=args).settings
    assert settings.displacement_distance_sampling == "supercell"


def test_prepare_dataset_by_pypolymlp_passes_amax_per_atom():
    """--amax-per-atom reaches generate_displacements on the pypolymlp path."""
    settings = PhonopySettings()
    settings.displacement_distance_max = 1.5
    settings.displacement_distance_sampling = "atom"
    settings.random_displacements = 40

    phonon = MagicMock()
    _prepare_dataset_by_pypolymlp(phonon, settings, log_level=0)

    kwargs = phonon.generate_displacements.call_args.kwargs
    assert kwargs["distance_sampling"] == "atom"


def test_prepare_dataset_by_pypolymlp_defaults_amax_per_atom_off():
    """Without the option the per-supercell draw is kept."""
    settings = PhonopySettings()
    settings.displacement_distance_max = 1.5
    settings.random_displacements = 40

    phonon = MagicMock()
    _prepare_dataset_by_pypolymlp(phonon, settings, log_level=0)

    kwargs = phonon.generate_displacements.call_args.kwargs
    assert kwargs["distance_sampling"] == "supercell"


def test_init_parser_still_accepts_displacement_flag():
    """The phonopy-init parser continues to accept -d after it became shared."""
    parser, _ = get_init_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["-c", "POSCAR", "--dim", "2", "2", "2", "-d"])
    assert args.is_displacement is True


def test_detect_init_operation_displacements_with_pypolymlp():
    """-d combined with --pypolymlp is a run operation, not a setup operation.

    Plain -d generates displacement supercells and exits (setup/init), but with
    --pypolymlp it drives displacement generation followed by MLP force
    evaluation and a phonon calculation, so it must not be flagged as init-only.

    """
    settings = PhonopySettings()
    settings.create_displacements = True

    assert _detect_init_operation(False, settings) == "-d"

    settings.use_pypolymlp = True
    assert _detect_init_operation(False, settings) is None


def test_phonopy_run_mode_accepts_pypolymlp_displacements(
    capsys: pytest.CaptureFixture[str],
):
    """Phonopy in mode='run' accepts -d when combined with --pypolymlp.

    Plain -d is rejected in run mode (see test_phonopy_run_mode_rejects_init_flag),
    but --pypolymlp -d is a phonon-calculation workflow and must pass the
    setup-operation guard, entering the pypolymlp displacement-creation path.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_disp_NaCl.yaml",
                is_displacement=True,
                use_pypolymlp=True,
            )
            argparse_control["mode"] = "run"
            with (
                patch("phonopy.cui.phonopy_script._prepare_dataset_by_pypolymlp"),
                patch("phonopy.cui.phonopy_script.develop_or_load_pypolymlp"),
            ):
                with pytest.raises(SystemExit):
                    main(**argparse_control)
            # The run-mode gate must not reject the flag combination. Any exit
            # comes from later stages, so only assert the guard was passed.
            captured = capsys.readouterr()
            assert "setup operation" not in captured.out
            assert "Pypolymlp displacements creation mode" in captured.out

            for created_filename in ("phonopy.yaml",):
                file_path = pathlib.Path(created_filename)
                if file_path.exists():
                    file_path.unlink()
        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "extra_conf,warning_text,extra_files",
    [
        ("", None, ()),
        ("MESH = 2 2 2\n", None, ("mesh.yaml",)),
        (
            "USE_LEGACY_BACKEND = .TRUE.\n",
            "WARNING: The legacy C-extension backend",
            (),
        ),
        ("TRIGONAL = .TRUE.\n", "WARNING: TRIGONAL (--trigonal) is deprecated", ()),
        (
            "BAND_INDICES = 1 2 3\n",
            "WARNING: BAND_INDICES (--band-indices) is deprecated",
            (),
        ),
        (
            "CUTOFF_RADIUS = 5\n",
            "WARNING: CUTOFF_RADIUS (--cutoff-radius) is deprecated",
            (),
        ),
        (
            "IRREPS_SYMMETRY_ADAPTED = .TRUE.\n",
            "WARNING: IRREPS_SYMMETRY_ADAPTED (--irreps-symmetry-adapted) is",
            (),
        ),
        ("MP = 2 2 2\n", "WARNING: MP (--mp) is deprecated", ("mesh.yaml",)),
        (
            "FREQUENCY_CONVERSION_FACTOR = 100\n",
            "WARNING: FREQUENCY_CONVERSION_FACTOR (--factor) is deprecated",
            (),
        ),
        (
            "SSCHA_ITERATIONS = 5\n",
            "WARNING: SSCHA_ITERATIONS (--sscha) is deprecated",
            (),
        ),
    ],
)
def test_deprecated_settings_warning(
    extra_conf: str,
    warning_text: str | None,
    extra_files: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
):
    """Deprecated tags are shown as warnings in the log."""
    # REMOVE-AT-V5
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            conf_file = pathlib.Path("band.conf")
            conf_file.write_text("BAND = 0 0 0 1/2 0 1/2\n" + extra_conf)
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                conf_filename=conf_file,
                load_phonopy_yaml=True,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            out = " ".join(capsys.readouterr().out.split())
            if warning_text is None:
                assert "is deprecated" not in out
            else:
                assert warning_text in out
                assert "will be removed in phonopy v5.0." in out

            created = ("phonopy.yaml", "band.yaml", "band.conf", *extra_files)
            for created_filename in created:
                file_path = pathlib.Path(created_filename)
                assert file_path.exists(), f"{created_filename} was not created"
                file_path.unlink()

            _check_no_files()
        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize(
    "options,warning_text,extra_files",
    [
        (["--mesh", "2", "2", "2"], None, ("mesh.yaml",)),
        (["--rust"], "WARNING: --rust is deprecated", ()),
        (["--temperature", "300"], "WARNING: --temperature is deprecated", ()),
        (["--amin", "0.02"], "WARNING: --amin is deprecated", ()),
        (["--mp", "2", "2", "2"], "WARNING: MP (--mp) is deprecated", ("mesh.yaml",)),
        (
            ["--band-indices", "1", "2"],
            "WARNING: BAND_INDICES (--band-indices) is deprecated",
            (),
        ),
        (
            ["--cutoff-radius", "5"],
            "WARNING: CUTOFF_RADIUS (--cutoff-radius) is deprecated",
            (),
        ),
        (
            ["--factor", "100"],
            "WARNING: FREQUENCY_CONVERSION_FACTOR (--factor) is deprecated",
            (),
        ),
        (
            ["--sscha", "5"],
            "WARNING: SSCHA_ITERATIONS (--sscha) is deprecated",
            (),
        ),
    ],
)
def test_deprecated_option_warning(
    options: list[str],
    warning_text: str | None,
    extra_files: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    """Deprecated options and option names are shown as warnings in the log."""
    # REMOVE-AT-V5
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            filename = cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz"
            monkeypatch.setattr(sys, "argv", ["phonopy", str(filename), *options])
            with pytest.raises(SystemExit) as excinfo:
                main(load_phonopy_yaml=True, mode="run")
            assert excinfo.value.code == 0
            out = " ".join(capsys.readouterr().out.split())
            if warning_text is None:
                assert "is deprecated" not in out
            else:
                assert warning_text in out
                assert "will be removed in phonopy v5.0." in out

            for created_filename in ("phonopy.yaml", *extra_files):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists(), f"{created_filename} was not created"
                file_path.unlink()
            _check_no_files()
        finally:
            os.chdir(original_cwd)


def test_phonopy_load_deprecation_warning(capsys: pytest.CaptureFixture[str]):
    """Phonopy-load prints a deprecation message pointing to phonopy."""
    # REMOVE-AT-V5: phonopy-load prints a message and exits with status 1.
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz",
                load_phonopy_yaml=True,
            )
            argparse_control["mode"] = "run"
            argparse_control["deprecated_command"] = "phonopy-load"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0
            captured = capsys.readouterr()
            assert "phonopy-load' is deprecated" in captured.out
            assert "It will stop working in phonopy v5.0." in captured.out
            assert "Run 'phonopy' with the same arguments" in captured.out

            for created_filename in ("phonopy.yaml",):
                file_path = pathlib.Path(created_filename)
                assert file_path.exists()
                file_path.unlink()
            _check_no_files()
        finally:
            os.chdir(original_cwd)


def _ls():
    current_dir = pathlib.Path(".")
    for file in current_dir.iterdir():
        print(file.name)


def _check_no_files():
    assert not list(pathlib.Path(".").iterdir())


def test_collect_parser_maps_positional_to_force_sets():
    """phonopy-collect takes the calculator output files as arguments."""
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["vasprun.xml-001", "vasprun.xml-002"])
    resolve_collect_args(args, parser)
    assert args.create_force_sets == ["vasprun.xml-001", "vasprun.xml-002"]
    # phonopy-collect reads no configuration file.
    assert args.filename == []


def test_collect_parser_takes_dataset_as_first_argument():
    """A phonopy.yaml-like file placed first names the displacement dataset."""
    disp_filename = str(cwd / "NaCl" / "phonopy_disp.yaml.xz")
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    args = parser.parse_args([disp_filename, "vasprun.xml-001"])
    resolve_collect_args(args, parser)
    assert args.filename == [disp_filename]
    assert args.create_force_sets == ["vasprun.xml-001"]


def test_collect_parser_leaves_missing_first_file_to_the_force_sets():
    """A first argument that is not a readable yaml stays a force file.

    Reporting it is left to the file existence check downstream, which names
    every missing file rather than only the first.

    """
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["no-such-file.xml", "vasprun.xml-001"])
    resolve_collect_args(args, parser)
    assert args.filename == []
    assert args.create_force_sets == ["no-such-file.xml", "vasprun.xml-001"]


def test_collect_parser_accepts_options_beside_the_files():
    """Options and files mix freely, the files staying positional."""
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["vasprun.xml-001", "--sp"])
    resolve_collect_args(args, parser)
    assert args.create_force_sets == ["vasprun.xml-001"]
    assert args.save_params is True


def test_collect_parser_fz_takes_only_the_perfect_supercell():
    """--fz names the supercell without displacement; the rest stay positional."""
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    args = parser.parse_args(
        ["--fz", "perfect.xml", "vasprun.xml-001", "vasprun.xml-002"]
    )
    resolve_collect_args(args, parser)
    assert args.create_force_sets is None
    assert args.create_force_sets_zero == [
        "perfect.xml",
        "vasprun.xml-001",
        "vasprun.xml-002",
    ]


def test_collect_parser_fz_without_displaced_supercells():
    """--fz alone collects nothing and says so."""
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["--fz", "perfect.xml"])
    with pytest.raises(SystemExit) as excinfo:
        resolve_collect_args(args, parser)
    assert excinfo.value.code == 2


@pytest.mark.parametrize("flag", ["-d", "--rd", "--dim", "--symmetry", "--fc", "-f"])
def test_collect_parser_rejects_flags_it_does_not_offer(flag: str):
    """Setup flags, --fc, and -f (the files are positional) are not offered."""
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    with pytest.raises(SystemExit):
        parser.parse_args([flag])


@pytest.mark.parametrize("flag", ["--vasp", "--qe", "--wien2k"])
def test_collect_parser_rejects_calculator_flags(flag: str):
    """The calculator is read from phonopy_disp.yaml, not from a flag."""
    parser, _ = get_collect_parser()  # REMOVE-AT-V5
    with pytest.raises(SystemExit):
        parser.parse_args([flag, "vasprun.xml-001"])


def test_detect_collect_operation():
    """The collection operations are -f and --fz.

    --fc is a setup operation but not a collection one: it reads the force
    constants of a vasprun.xml directly, without a displacement dataset.

    """
    settings = PhonopySettings()
    assert _detect_collect_operation(settings) is None

    settings.create_force_sets = ["vasprun.xml-001"]
    assert _detect_collect_operation(settings) == "-f / --fz"

    settings = PhonopySettings()
    settings.create_force_constants = "vasprun.xml"
    assert _detect_collect_operation(settings) is None
    assert _detect_init_operation(False, settings) == "--fc"


def test_phonopy_collect_mode_requires_collect_flag(capsys: pytest.CaptureFixture[str]):
    """Phonopy-collect (mode='collect') errors when no files are given."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args()
            argparse_control["mode"] = "collect"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 1
            captured = capsys.readouterr()
            assert "No collection operation" in captured.out
        finally:
            os.chdir(original_cwd)


def test_phonopy_collect_creates_force_sets():
    """Phonopy-collect (mode='collect') writes FORCE_SETS."""
    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            argparse_control = _get_phonopy_args(
                filename=cwd / "NaCl" / "phonopy_disp.yaml.xz",
                create_force_sets=[
                    cwd / "NaCl" / "vasprun.xml-001.xz",
                    cwd / "NaCl" / "vasprun.xml-002.xz",
                ],
            )
            argparse_control["mode"] = "collect"
            with pytest.raises(SystemExit) as excinfo:
                main(**argparse_control)
            assert excinfo.value.code == 0

            file_path = pathlib.Path("FORCE_SETS")
            assert file_path.exists()
            file_path.unlink()

            _check_no_files()
        finally:
            os.chdir(original_cwd)


def test_symmetry_parser_takes_the_cell_as_an_argument():
    """phonopy-symmetry takes the unit cell as its one argument."""
    parser, _ = get_symmetry_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["--qe", "--tolerance", "1e-3", "NaCl.in"])
    resolve_symmetry_args(args)
    assert args.cell_filename == "NaCl.in"
    assert args.qe_mode is True
    assert args.symmetry_tolerance == 1e-3
    # phonopy-symmetry reads no configuration file.
    assert args.filename == []


def test_symmetry_parser_without_a_cell():
    """Without an argument the calculator's default file name is used."""
    parser, _ = get_symmetry_parser()  # REMOVE-AT-V5
    args = parser.parse_args([])
    resolve_symmetry_args(args)
    assert args.cell_filename is None


def test_symmetry_parser_sets_is_check_symmetry():
    """The command means --symmetry, which is what drives the settings.

    Setting it is not cosmetic: it injects the dummy ``dim``, without which
    the cell cannot be read at all for want of a supercell matrix.

    """
    parser, _ = get_symmetry_parser()  # REMOVE-AT-V5
    args = parser.parse_args(["POSCAR-unitcell"])
    resolve_symmetry_args(args)
    assert args.is_check_symmetry is True

    settings = PhonopyConfParser(args=args, load_phonopy_yaml=False).settings
    np.testing.assert_array_equal(settings.supercell_matrix, np.eye(3, dtype=int))


@pytest.mark.parametrize(
    "flag", ["-d", "--rd", "-f", "--fz", "--fc", "--nosym", "--mass", "--sp", "-c"]
)
def test_symmetry_parser_rejects_flags_it_does_not_offer(flag: str):
    """Only what the symmetry display actually reads is offered."""
    parser, _ = get_symmetry_parser()  # REMOVE-AT-V5
    with pytest.raises(SystemExit):
        parser.parse_args([flag, "POSCAR-unitcell"])


def test_symmetry_parser_rejects_dim():
    """--dim replaces the display with a file, so it is left to phonopy-init."""
    parser, _ = get_symmetry_parser()  # REMOVE-AT-V5
    with pytest.raises(SystemExit):
        parser.parse_args(["--dim", "2", "2", "2", "POSCAR-unitcell"])


def test_phonopy_symmetry_shows_symmetry(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """phonopy-symmetry reads a cell, prints its symmetry and writes the cells."""
    from phonopy.scripts.phonopy_symmetry import run

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["phonopy-symmetry", str(cwd / "POSCAR-unitcell_Cr")]
    )
    with pytest.raises(SystemExit) as excinfo:
        run()
    assert excinfo.value.code == 0

    captured = capsys.readouterr()
    assert "space_group_type:" in captured.out

    for created_filename in ("BPOSCAR", "PPOSCAR", "phonopy_symcells.yaml"):
        assert (tmp_path / created_filename).exists()


def _get_phonopy_args(
    anime: str | None = None,
    band_paths: str | None = None,
    band_points: int | None = None,
    cell_filename: str | os.PathLike | None = None,
    conf_filename: str | os.PathLike | None = None,
    create_force_sets: list[str | os.PathLike] | None = None,
    create_force_sets_zero: list[str | os.PathLike] | None = None,
    fc_spg_symmetry: bool | None = None,
    filename: str | os.PathLike | None = None,
    fmin: float | None = None,
    frequency_conversion_factor: float | None = None,
    hdf5_compression: str | None = None,
    import_ase_masses_iupac2016: bool | None = None,
    is_check_symmetry: bool | None = None,
    is_displacement: bool | None = None,
    is_eigenvectors: bool | None = None,
    is_graph_plot: bool | None = None,
    is_graph_save: bool | None = None,
    is_hdf5: bool | None = None,
    load_phonopy_yaml: bool = False,
    log_level: int = 1,
    magmoms: str | None = None,
    mesh_numbers: str | None = None,
    primitive_axes: str | None = None,
    qpoints: str | None = None,
    save_params: bool | None = None,
    supercell_dimension: str | None = None,
    thermal_displacement_matrices_cif: float | None = None,
    use_pypolymlp: bool | None = None,
    write_dynamical_matrices: bool | None = None,
    write_force_constants: bool | None = None,
    writefc_format: str | None = None,
):
    if filename is None:
        _filename = []
    else:
        _filename = [filename]

    mockargs = PhonopyMockArgs(
        anime=anime,
        band_paths=band_paths,
        band_points=band_points,
        cell_filename=cell_filename,
        conf_filename=conf_filename,
        create_force_sets=create_force_sets,
        create_force_sets_zero=create_force_sets_zero,
        fc_spg_symmetry=fc_spg_symmetry,
        filename=_filename,
        fmin=fmin,
        frequency_conversion_factor=frequency_conversion_factor,
        hdf5_compression=hdf5_compression,
        import_ase_masses_iupac2016=import_ase_masses_iupac2016,
        is_check_symmetry=is_check_symmetry,
        is_displacement=is_displacement,
        is_eigenvectors=is_eigenvectors,
        is_graph_plot=is_graph_plot,
        is_graph_save=is_graph_save,
        is_hdf5=is_hdf5,
        log_level=log_level,
        magmoms=magmoms,
        mesh_numbers=mesh_numbers,
        primitive_axes=primitive_axes,
        qpoints=qpoints,
        thermal_displacement_matrices_cif=thermal_displacement_matrices_cif,
        save_params=save_params,
        supercell_dimension=supercell_dimension,
        use_pypolymlp=use_pypolymlp,
        write_dynamical_matrices=write_dynamical_matrices,
        write_force_constants=write_force_constants,
        writefc_format=writefc_format,
    )

    if load_phonopy_yaml:
        argparse_control = {
            "load_phonopy_yaml": True,
            "args": mockargs,
        }
    else:
        argparse_control = {
            "load_phonopy_yaml": False,
            "args": mockargs,
        }
    return argparse_control


@pytest.mark.parametrize(
    "primitive_matrix,expected",
    [
        (None, True),
        ("auto", True),
        ("P", False),
        ([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], False),
    ],
)
def test_auto_primitive_axes(primitive_matrix, expected: bool):
    """A primitive matrix given nowhere is reported as chosen automatically."""
    assert _auto_primitive_axes(primitive_matrix) is expected


@pytest.mark.parametrize(
    "is_band_auto,primitive_axes,expected",
    [
        (True, "P", True),
        (True, None, False),
        (True, "auto", False),
        (False, "P", False),
    ],
)
def test_print_settings_primitive_axes_ignored_by_band_auto(
    is_band_auto: bool,
    primitive_axes: str | None,
    expected: bool,
    capsys: pytest.CaptureFixture,
):
    """PRIMITIVE_AXES not used because of BAND = AUTO is reported."""
    filename = cwd / ".." / ".." / "phonopy_params_NaCl-1.00.yaml.xz"
    phonon = phonopy.load(filename, produce_fc=False)
    settings = PhonopySettings()
    settings.primitive_matrix = primitive_axes
    if is_band_auto:
        settings.band_paths = "auto"
        settings.run_mode = "band"
    _print_settings(settings, phonon, True, filename, True)
    out = capsys.readouterr().out
    assert ("PRIMITIVE_AXES (--pa) is not used" in out) is expected
