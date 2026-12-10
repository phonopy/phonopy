# SPDX-License-Identifier: BSD-3-Clause
"""Tests of PhonopyYaml."""

import io
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import phonopy
from phonopy import Phonopy
from phonopy.interface.phonopy_yaml import (
    PhonopyYaml,
    PhonopyYamlLoader,
    load_phonopy_yaml,
    read_cell_yaml,
    read_phonopy_yaml,
)
from phonopy.interface.vasp import read_vasp
from phonopy.structure.atoms import PhonopyAtoms, build_species_table_from_mixtures
from phonopy.structure.cells import apply_site_mixture, get_primitive
from phonopy.structure.dataset import get_displacements_and_forces

cwd = Path(__file__).parent


def test_read_poscar_yaml(helper_methods):
    """Test to parse PhonopyAtoms.__str__ output."""
    filename = cwd / "NaCl-vasp.yaml"
    cell = _get_unitcell(filename)

    _compare_NaCl_convcell(cell, helper_methods.compare_cells_with_order)


def test_read_phonopy_yaml(helper_methods):
    """Test to parse phonopy.yaml like file."""
    filename = cwd / "phonopy.yaml"
    cell = read_phonopy_yaml(filename).unitcell
    _compare_NaCl_convcell(cell, helper_methods.compare_cells_with_order)


def test_read_phonopy_yaml_with_stream(helper_methods):
    """Test to parse phonopy.yaml like file stream."""
    filename = cwd / "phonopy.yaml"
    with open(filename) as fp:
        cell = read_phonopy_yaml(fp).unitcell
        _compare_NaCl_convcell(cell, helper_methods.compare_cells_with_order)


def test_PhonopyYaml_read(helper_methods):
    """Test to parse phonopy.yaml like file using PhonopyYaml.read()."""
    filename = cwd / "phonopy.yaml"
    cell = _get_unitcell(filename)
    _compare_NaCl_convcell(cell, helper_methods.compare_cells_with_order)


def test_PhonopyYaml_read_with_stream(helper_methods):
    """Test to parse phonopy.yaml like file stream using PhonopyYaml.read()."""
    filename = cwd / "phonopy.yaml"
    with open(filename) as fp:
        cell = _get_unitcell(fp)
        _compare_NaCl_convcell(cell, helper_methods.compare_cells_with_order)


def test_read_cell_yaml(helper_methods):
    """Test to parse phonopy_symcells.yaml like file."""
    filename = cwd / "phonopy_symcells_NaCl.yaml"
    cell = read_cell_yaml(filename)
    _compare_NaCl_convcell(cell, helper_methods.compare_cells)

    pcell = read_cell_yaml(filename, cell_type="primitive")
    helper_methods.compare_cells(pcell, get_primitive(cell, "F"))


def test_read_cell_yaml_with_stream(helper_methods):
    """Test to parse phonopy_symcells.yaml like file."""
    filename = cwd / "phonopy_symcells_NaCl.yaml"
    with open(filename) as fp:
        cell = _get_unitcell(fp)
        _compare_NaCl_convcell(cell, helper_methods.compare_cells)
        fp.seek(0)
        pcell = read_cell_yaml(fp, cell_type="primitive")
        helper_methods.compare_cells(pcell, get_primitive(cell, "F"))


def test_write_phonopy_yaml(ph_nacl_nofcsym: Phonopy, helper_methods):
    """Test PhonopyYaml.set_phonon_info, __str__, yaml_data, parse."""
    phonon = ph_nacl_nofcsym
    phpy_yaml = phonon.to_phonopy_yaml()
    phpy_yaml_test = PhonopyYaml()
    phpy_yaml_test._data = load_phonopy_yaml(
        yaml.safe_load(io.StringIO(str(phpy_yaml))), calculator=phpy_yaml.calculator
    )
    helper_methods.compare_cells_with_order(
        phpy_yaml.primitive, phpy_yaml_test.primitive
    )
    helper_methods.compare_cells_with_order(phpy_yaml.unitcell, phpy_yaml_test.unitcell)
    helper_methods.compare_cells_with_order(
        phpy_yaml.supercell, phpy_yaml_test.supercell
    )
    assert phpy_yaml.version == phpy_yaml_test.version
    np.testing.assert_allclose(
        phpy_yaml.supercell_matrix, phpy_yaml_test.supercell_matrix, atol=1e-8
    )
    np.testing.assert_allclose(
        phpy_yaml.primitive_matrix, phpy_yaml_test.primitive_matrix, atol=1e-8
    )


def test_write_phonopy_yaml_extra(ph_nacl_nofcsym: Phonopy):
    """Test PhonopyYaml.set_phonon_info, __str__, yaml_data, parse.

    settings parameter controls amount of yaml output. In this test,
    more data than the default are dumped and those are tested.

    """
    phonon = ph_nacl_nofcsym
    settings = {
        "force_sets": True,
        "displacements": True,
        "force_constants": True,
        "born_effective_charge": True,
        "dielectric_constant": True,
    }
    phpy_yaml = phonon.to_phonopy_yaml(settings=settings)
    phpy_yaml_test = PhonopyYaml()
    phpy_yaml_test._data = load_phonopy_yaml(
        yaml.safe_load(io.StringIO(str(phpy_yaml))), calculator=phpy_yaml.calculator
    )
    np.testing.assert_allclose(
        phpy_yaml.force_constants, phpy_yaml_test.force_constants, atol=1e-8
    )
    np.testing.assert_allclose(
        phpy_yaml.nac_params["born"], phpy_yaml_test.nac_params["born"], atol=1e-8
    )
    np.testing.assert_allclose(
        phpy_yaml.nac_params["dielectric"],
        phpy_yaml_test.nac_params["dielectric"],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        phpy_yaml.nac_params["factor"],
        phpy_yaml_test.nac_params["factor"],
        atol=1e-8,
    )
    disps, forces = get_displacements_and_forces(phpy_yaml.dataset)
    disps_test, forces_test = get_displacements_and_forces(phpy_yaml_test.dataset)
    np.testing.assert_allclose(forces, forces_test, atol=1e-8)
    np.testing.assert_allclose(disps, disps_test, atol=1e-8)


@pytest.mark.parametrize("dataset_type", [1, 2])
def test_write_phonopy_yaml_without_negative_zero(dataset_type: int):
    """Test that -0.0 is written as 0.0 in phonopy.yaml."""
    a = 3.573610682008501
    unitcell = PhonopyAtoms(
        cell=[[a, -0.0, -0.0], [0.0, a, -0.0], [-0.0, 0.0, a]],
        scaled_positions=[[-0.0, 0.0, -0.0], [0.25, 0.25, -0.0]],
        symbols=["C", "C"],
    )
    phonon = Phonopy(
        unitcell,
        supercell_matrix=[1, 1, 1],
        primitive_matrix=[[-0.0, 1, 0], [-1, 0, -0.0], [0, -0.0, 1]],
    )
    natom = len(phonon.supercell)
    displacement = [0.01, -0.0, -0.0]
    forces = np.full((natom, 3), -0.0)
    if dataset_type == 1:
        phonon.dataset = {
            "natom": natom,
            "first_atoms": [
                {"number": 0, "displacement": displacement, "forces": forces}
            ],
        }
    else:
        displacements = np.full((1, natom, 3), -0.0)
        displacements[0, 0] = displacement
        phonon.dataset = {"displacements": displacements, "forces": forces[None]}
    phonon.force_constants = np.full((natom, natom, 3, 3), -0.0)
    tensor = np.where(np.eye(3) == 1, 1.0, -0.0)
    phonon.nac_params = {
        "born": np.array([tensor, tensor]),
        "dielectric": tensor,
        "factor": 14.4,
    }
    settings = {
        "force_sets": True,
        "displacements": True,
        "force_constants": True,
        "born_effective_charge": True,
        "dielectric_constant": True,
    }
    text = str(phonon.to_phonopy_yaml(settings=settings))
    for key in (
        "primitive_matrix:",
        "reciprocal_lattice:",
        "unit_cell:",
        "supercell:",
        "forces:",
        "force_constants:",
        "born_effective_charge:",
        "dielectric_constant:",
    ):
        assert key in text
    assert re.search(r"-0\.0+(?![0-9])", text) is None


def test_load_nac_yaml():
    """Test to read NAC params using PhonopyYamlLoader."""
    pyl = PhonopyYamlLoader(yaml.safe_load(open(cwd / "nac.yaml"))).parse()
    assert pyl.data.nac_params
    for key in (
        "dielectric",
        "born",
        "factor",
        "method",
    ):
        assert key in pyl.data.nac_params
    assert pyl.data.nac_params["dielectric"].shape == (3, 3)
    assert pyl.data.nac_params["born"].shape == (2, 3, 3)
    assert isinstance(pyl.data.nac_params["factor"], float)
    assert isinstance(pyl.data.nac_params["method"], str)


def test_phonopy_yaml_extended_symbol(nacl_unitcell_order1: PhonopyAtoms):
    """Test of PhonopyYaml with extended symbol."""
    unitcell = nacl_unitcell_order1
    symbols = unitcell.symbols
    symbols[-1] = "Cl1"
    cell = PhonopyAtoms(
        cell=unitcell.cell,
        symbols=symbols,
        scaled_positions=unitcell.scaled_positions,
        masses=unitcell.masses,
    )
    ph = Phonopy(cell, supercell_matrix=[2, 2, 2], primitive_matrix="P")
    assert ph.primitive.symbols[:4] == ["Na"] * 4
    assert ph.primitive.symbols[4:7] == ["Cl"] * 3
    assert ph.primitive.symbols[-1] == "Cl1"
    assert ph.unitcell.symbols[:4] == ["Na"] * 4
    assert ph.unitcell.symbols[4:7] == ["Cl"] * 3
    assert ph.unitcell.symbols[-1] == "Cl1"
    assert ph.supercell.symbols[:32] == ["Na"] * 32
    assert ph.supercell.symbols[-32:-8] == ["Cl"] * 24
    assert ph.supercell.symbols[-8:] == ["Cl1"] * 8

    ph_load = phonopy.load(io.StringIO(str(ph.to_phonopy_yaml())))
    assert ph_load.primitive.symbols[:4] == ["Na"] * 4
    assert ph_load.primitive.symbols[4:7] == ["Cl"] * 3
    assert ph_load.primitive.symbols[-1] == "Cl1"
    assert ph_load.unitcell.symbols[:4] == ["Na"] * 4
    assert ph_load.unitcell.symbols[4:7] == ["Cl"] * 3
    assert ph_load.unitcell.symbols[-1] == "Cl1"
    assert ph_load.supercell.symbols[:32] == ["Na"] * 32
    assert ph_load.supercell.symbols[-32:-8] == ["Cl"] * 24
    assert ph_load.supercell.symbols[-8:] == ["Cl1"] * 8


def _get_GeSn_weighted_cell() -> PhonopyAtoms:
    """Return zincblende GeSn 50/50 with Ge and Sn co-located on both sites."""
    a = 2.82
    cell = PhonopyAtoms(
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]] * 2,
        symbols=["Ge", "Ge", "Sn", "Sn"],
    )
    return apply_site_mixture(cell, [0.5, 0.5, 0.5, 0.5])


@pytest.mark.parametrize("scheme", ["merge", "split"])
def test_phonopy_yaml_site_mixture_roundtrip(scheme):
    """Test of PhonopyYaml round-trip for a cell with site mixture.

    The cells are written with the atoms of the input structure, and the
    scheme in the header.

    """
    weighted = _get_GeSn_weighted_cell()
    ph = Phonopy(weighted, supercell_matrix=[2, 2, 2], site_mixture_scheme=scheme)
    text = str(ph.to_phonopy_yaml())
    data = yaml.safe_load(text)
    assert data["phonopy"]["site_mixture_scheme"] == scheme
    assert "mixture:" not in text
    assert [p["symbol"] for p in data["unit_cell"]["points"]] == weighted.symbols
    assert len(data["supercell"]["points"]) == 32

    ph_load = phonopy.load(io.StringIO(text))
    assert ph_load.site_mixture_scheme == scheme
    if scheme == "merge":
        assert ph_load.unitcell.has_mixtures
        assert ph_load.unmerged_unitcell is not None
        unitcell = ph_load.unmerged_unitcell
    else:
        assert ph_load.unmerged_unitcell is None
        unitcell = ph_load.unitcell
    assert unitcell.symbols == weighted.symbols
    np.testing.assert_allclose(unitcell.mixture_weights, weighted.mixture_weights)
    np.testing.assert_allclose(unitcell.masses, weighted.masses)
    np.testing.assert_allclose(unitcell.scaled_positions, weighted.scaled_positions)
    assert ph_load.supercell.symbols == ph.supercell.symbols
    np.testing.assert_allclose(ph_load.supercell.masses, ph.supercell.masses)


def test_phonopy_yaml_site_mixture_unmerged_forces_roundtrip():
    """Forces on the unmerged atoms survive a phonopy.yaml round-trip.

    With the merge scheme, the dataset's per-disp force block has one row per
    atom of the unmerged supercell (more than the sites). The round-trip must
    preserve the forces and keep ``dataset["natom"]`` equal to the number of
    the sites, not to the number of force rows.

    """
    ph = Phonopy(_get_GeSn_weighted_cell(), supercell_matrix=[2, 2, 2])
    n_sites = len(ph.supercell)
    assert ph.unmerged_supercell is not None
    n_unmerged = len(ph.unmerged_supercell)
    assert n_unmerged == 2 * n_sites

    forces0 = np.zeros((n_unmerged, 3), dtype="double")
    forces0[0] = [0.1, 0.2, 0.3]
    forces0[n_sites] = [0.4, 0.5, 0.6]
    forces1 = np.zeros((n_unmerged, 3), dtype="double")
    forces1[1] = [-0.1, -0.2, -0.3]
    forces1[n_sites + 1] = [-0.4, -0.5, -0.6]
    ph.dataset = {
        "natom": n_sites,
        "first_atoms": [
            {
                "number": 0,
                "displacement": np.array([0.01, 0.0, 0.0]),
                "forces": forces0,
            },
            {
                "number": 1,
                "displacement": np.array([0.0, 0.01, 0.0]),
                "forces": forces1,
            },
        ],
    }

    ph_load = phonopy.load(io.StringIO(str(ph.to_phonopy_yaml())), produce_fc=False)
    assert ph_load.dataset is not None
    assert ph_load.dataset["natom"] == n_sites
    assert ph_load.dataset["first_atoms"][0]["forces"].shape == (n_unmerged, 3)
    np.testing.assert_allclose(ph_load.dataset["first_atoms"][0]["forces"], forces0)
    np.testing.assert_allclose(ph_load.dataset["first_atoms"][1]["forces"], forces1)


def test_phonopy_yaml_mixture_tag_is_error(tmp_path):
    """A cell with the "mixture" tag is not supported."""
    species, ids = build_species_table_from_mixtures([[("Ge", 0.5), ("Sn", 0.5)]])
    cell = PhonopyAtoms(
        cell=np.eye(3) * 4.0,
        scaled_positions=[[0, 0, 0]],
        species_table=species,
        species_ids=ids,
    )
    lines = ["unit_cell:"] + ["  " + line for line in cell.get_yaml_lines()]
    text = "\n".join(lines) + "\n"
    assert "mixture:" in text
    filename = tmp_path / "phonopy.yaml"
    filename.write_text(text)
    match = re.escape(f'"{filename}" contains the "mixture" tag')
    with pytest.raises(ValueError, match=match):
        PhonopyYaml().read(filename)
    with pytest.raises(ValueError, match='The yaml data contains the "mixture" tag'):
        PhonopyYaml().read(io.StringIO(text))


def test_load_yaml_rejects_python_object_tags(tmp_path):
    """YAML loading must use SafeLoader and reject !!python/object tags."""
    import yaml

    from phonopy.file_IO import parse_disp_yaml
    from phonopy.interface.phonopy_yaml import load_yaml

    marker = tmp_path / "should_not_exist"
    payload = (
        "!!python/object/apply:pathlib.Path.write_text\n"
        f"- !!python/object/apply:pathlib.Path [{str(marker)!r}]\n"
        "- executed\n"
    )
    evil_file = tmp_path / "evil.yaml"
    evil_file.write_text(payload)

    with pytest.raises(yaml.YAMLError):
        load_yaml(evil_file)
    with pytest.raises(yaml.YAMLError):
        load_yaml(io.StringIO(payload))
    with pytest.raises(yaml.YAMLError):
        parse_disp_yaml(filename=evil_file)
    assert not marker.exists()


def _compare_NaCl_convcell(cell, compare_cells):
    cell_ref = read_vasp(cwd / ".." / "POSCAR_NaCl")
    compare_cells(cell, cell_ref)


def _get_unitcell(filename):
    phpy_yaml = PhonopyYaml().read(filename)
    return phpy_yaml.unitcell
