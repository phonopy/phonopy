# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the phonopy-run-qha command."""

from __future__ import annotations

import pathlib
import sys
from collections.abc import Callable

import h5py  # type: ignore[import-untyped]
import numpy as np
import pytest
from qha_utils import internal_energies, scaled_phonopy

import phonopy
from phonopy import Phonopy, run_qha
from phonopy.cui import phonopy_anisotropic_qha_script, phonopy_run_qha_script
from phonopy.cui.phonopy_run_qha_script import _load_phonopy, main
from phonopy.electron.states import ElectronicStates, write_electronic_states_hdf5

MESH = 30.0
OPTIONS = ["--mesh", "30", "--tmax", "400", "--dt", "100"]
TEMPERATURES = np.arange(0.0, 501.0, 100.0)


@pytest.fixture(scope="module")
def phonopys(ph_nacl: Phonopy) -> list[Phonopy]:
    """NaCl at six volumes."""
    return [
        scaled_phonopy(ph_nacl, np.array([s, s, s])) for s in np.linspace(0.98, 1.03, 6)
    ]


@pytest.fixture
def run(
    phonopys: list[Phonopy], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., None]:
    """Return a function to run the command where its input files are."""
    monkeypatch.chdir(tmp_path)
    for i, ph in enumerate(phonopys):
        ph.save(f"params-{i}.yaml", settings={"force_constants": True})
    volumes = np.array([ph.primitive.volume for ph in phonopys])
    np.savetxt("e-v.dat", np.column_stack([volumes, internal_energies(volumes)]))

    def _run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["phonopy-run-qha", *args])
        main()

    return _run


PARAMS = [f"params-{i}.yaml" for i in range(6)]


def _column(filename: str) -> np.ndarray:
    return np.loadtxt(filename)[:, 1]


def test_results_are_those_of_run_qha(
    run: Callable[..., None], phonopys: list[Phonopy]
) -> None:
    """The files hold the results up to --tmax.

    FORCE_CONSTANTS and BORN in the current directory, which phonopy.load
    would read for all volumes, are broken here and must not be opened.

    """
    pathlib.Path("FORCE_CONSTANTS").write_text("broken")
    pathlib.Path("BORN").write_text("broken")
    run("e-v.dat", *PARAMS, *OPTIONS, "--pressure", "2")

    volumes = np.array([ph.primitive.volume for ph in phonopys])
    ref = run_qha(
        phonopys,
        TEMPERATURES,
        internal_energies(volumes),
        mesh=MESH,
        pressure=2,
        exclude_gamma_acoustic=True,
    )
    table = np.loadtxt("volume-temperature.dat")
    np.testing.assert_allclose(table[:, 0], [0, 100, 200, 300, 400])
    np.testing.assert_allclose(table[:, 1], ref.equilibrium_volumes, rtol=1e-6)
    assert pathlib.Path("lattice_parameters-temperature.dat").exists()
    assert not list(pathlib.Path().glob("*.pdf"))


def test_electronic_contribution(
    run: Callable[..., None], phonopys: list[Phonopy]
) -> None:
    """The electronic states and the free energies change the volume.

    e-v.dat is omitted with the states, which carry the static energies, and
    the temperatures are those of the file of the free energies.

    """
    run("e-v.dat", *PARAMS, *OPTIONS)
    phonon_only = _column("volume-temperature.dat")

    volumes = np.array([ph.primitive.volume for ph in phonopys])
    fe_el = -1e-8 * np.outer(TEMPERATURES**2, volumes)
    with h5py.File("fel.hdf5", "w") as f:
        f.attrs["type"] = "ElectronicFreeEnergies"
        f["temperatures"] = TEMPERATURES
        f["free_energies"] = fe_el
    files = ["--electronic-free-energies", "fel.hdf5"]
    run("e-v.dat", *PARAMS, "--mesh", "30", *files)
    with_table = _column("volume-temperature.dat")
    assert len(with_table) == len(phonon_only)
    assert (with_table[1:] > phonon_only[1:] + 1e-6).all()

    levels = np.random.default_rng(0).uniform(-5, 15, size=(1, 24, 40))
    states = [
        ElectronicStates(
            eigenvalues=np.sort(levels, axis=2) * (volume / volumes[0]) ** (-2 / 3),
            weights=np.ones(24),
            n_electrons=8.0,
            volume=volume,
            internal_energy=energy,
        )
        for volume, energy in zip(volumes, internal_energies(volumes), strict=True)
    ]
    write_electronic_states_hdf5(states, "states.hdf5")
    run(*PARAMS, *OPTIONS, "--electronic-states", "states.hdf5")
    assert np.abs(_column("volume-temperature.dat") - phonon_only).max() > 1e-6


def test_wrong_inputs_are_refused(run: Callable[..., None], ph_nacl: Phonopy) -> None:
    """Files that do not belong together stop the command."""
    with pytest.raises(SystemExit, match="is different from the primitive cell volume"):
        run("e-v.dat", *PARAMS[::-1], *OPTIONS)
    with pytest.raises(SystemExit, match="has 6 volumes, but 5"):
        run("e-v.dat", *PARAMS[:5], *OPTIONS)
    with pytest.raises(SystemExit, match="could not be read as volumes"):
        run(*PARAMS, *OPTIONS)
    Phonopy(ph_nacl.unitcell, ph_nacl.supercell_matrix).save("no_forces.yaml")
    with pytest.raises(SystemExit, match="neither forces nor force constants"):
        run("e-v.dat", "no_forces.yaml", *PARAMS[1:], *OPTIONS)


def test_imaginary_modes_are_reported(
    run: Callable[..., None],
    phonopys: list[Phonopy],
    capsys: pytest.CaptureFixture,
) -> None:
    """Only the file whose phonons have imaginary modes is named."""
    ph = phonopys[5].copy()
    assert phonopys[5].force_constants is not None
    ph.force_constants = -phonopys[5].force_constants
    ph.save(PARAMS[5], settings={"force_constants": True})
    run("e-v.dat", *PARAMS, *OPTIONS)
    warned = [x for x in capsys.readouterr().out.splitlines() if "imaginary" in x]
    assert warned == [f"# Warning: {PARAMS[5]} has imaginary modes."]


def test_figures_are_saved(run: Callable[..., None]) -> None:
    """-s writes the figures under the names of the text files."""
    pytest.importorskip("matplotlib")
    run("e-v.dat", *PARAMS, *OPTIONS, "-s")
    names = {path.stem for path in pathlib.Path().glob("*.pdf")}
    assert len(names) == 9
    assert all(pathlib.Path(f"{name}.dat").exists() for name in names)


@pytest.mark.parametrize(
    "script", [phonopy_run_qha_script, phonopy_anisotropic_qha_script]
)
def test_tetrahedra_are_symmetrized_by_default(script, monkeypatch) -> None:
    """The QHA commands average the tetrahedron weights unless told not to."""
    monkeypatch.setattr(sys, "argv", ["command", "file"])
    assert script.get_options().symmetrize_tetrahedra is True
    monkeypatch.setattr(sys, "argv", ["command", "file", "--no-symmetrize-tetrahedra"])
    assert script.get_options().symmetrize_tetrahedra is False


def test_load_phonopy_agrees_with_load(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The yaml is read as phonopy.load reads it when no other file exists."""
    monkeypatch.chdir(tmp_path)
    directory = pathlib.Path(__file__).parent.parent
    for name in ("NaCl-1.00", "NaCl-QE"):
        filename = str(directory / f"phonopy_params_{name}.yaml.xz")
        ph = _load_phonopy(filename)
        ref = phonopy.load(filename)
        assert ph.calculator == ref.calculator
        q_points = [[0.1, 0, 0], [0.5, 0.5, 0.1]]
        np.testing.assert_allclose(
            ph.run_qpoints(q_points).frequencies,
            ref.run_qpoints(q_points).frequencies,
            atol=1e-8,
        )
