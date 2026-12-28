# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the helpers of the phonopy-anisotropic-qha script."""

from __future__ import annotations

import dataclasses
import pathlib
import sys

import h5py  # type: ignore[import-untyped]
import numpy as np
import pytest
from numpy.typing import NDArray
from qha_utils import MESH, TEMPERATURES, scaled_phonopy

from phonopy import Phonopy
from phonopy.cui.phonopy_anisotropic_qha_script import _read_free_energies


def test_free_energies_round_trip(tmp_path: pathlib.Path) -> None:
    """A written file is read back and accepted on a matching grid."""
    from phonopy.qha.free_energy_io import (
        PhononFreeEnergies,
        read_free_energies_hdf5,
        write_free_energies_hdf5,
    )

    temperatures = np.arange(0.0, 101.0, 10.0)
    values = -0.01 * (temperatures[:, None] / 100.0) ** 2 * np.arange(1, 4)[None, :]
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    path = tmp_path / "fe.hdf5"
    write_free_energies_hdf5(
        PhononFreeEnergies(temperatures, values, lattice_lengths=lengths), path
    )

    read = _read_free_energies(str(path), PhononFreeEnergies, temperatures, lengths)
    np.testing.assert_allclose(read.free_energies, values)

    back = read_free_energies_hdf5(path)
    assert isinstance(back, PhononFreeEnergies)
    assert back.n_grid_points == 3
    np.testing.assert_allclose(back.temperatures, temperatures)
    np.testing.assert_allclose(back.lattice_lengths, lengths)


def test_free_energies_written_by_another_program(tmp_path: pathlib.Path) -> None:
    """A minimal file is read, also with fixed-length strings as attributes."""
    from phonopy.qha.free_energy_io import (
        ElectronicFreeEnergies,
        read_free_energies_hdf5,
    )

    path = tmp_path / "fel.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["type"] = np.bytes_("ElectronicFreeEnergies")
        f["temperatures"] = np.arange(0.0, 31.0, 10.0)
        f["free_energies"] = np.zeros((4, 5))
    assert isinstance(read_free_energies_hdf5(path), ElectronicFreeEnergies)

    with h5py.File(path, "a") as f:
        f.attrs["unit"] = "Ry"
    with pytest.raises(ValueError, match="records the unit 'Ry'"):
        read_free_energies_hdf5(path)


def test_free_energies_checked_against_the_run(tmp_path: pathlib.Path) -> None:
    """The kind, the temperatures and the grid points are all checked.

    The file is written on another machine, so nothing but these checks ties
    it to the dataset it is used with.

    """
    from phonopy.qha.free_energy_io import (
        ElectronicFreeEnergies,
        PhononFreeEnergies,
        write_free_energies_hdf5,
    )

    temperatures = np.arange(0.0, 101.0, 10.0)
    values = np.zeros((len(temperatures), 3))
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    path = tmp_path / "fe.hdf5"
    write_free_energies_hdf5(
        PhononFreeEnergies(temperatures, values, lattice_lengths=lengths), path
    )

    with pytest.raises(ValueError, match="hold PhononFreeEnergies"):
        _read_free_energies(str(path), ElectronicFreeEnergies, temperatures, lengths)
    with pytest.raises(ValueError, match="different temperature grid"):
        # Reaches past the file.
        _read_free_energies(
            str(path), PhononFreeEnergies, np.arange(0.0, 151.0, 10.0), lengths
        )
    with pytest.raises(ValueError, match="different temperature grid"):
        # Inside the file's range, but on temperatures it does not hold.
        _read_free_energies(
            str(path), PhononFreeEnergies, np.arange(0.0, 51.0, 5.0), lengths
        )
    with pytest.raises(ValueError, match="grid points against"):
        _read_free_energies(str(path), PhononFreeEnergies, temperatures, lengths[:2])
    with pytest.raises(ValueError, match="different grid points"):
        _read_free_energies(str(path), PhononFreeEnergies, temperatures, lengths + 0.5)


def test_free_energies_over_a_wider_range(tmp_path: pathlib.Path) -> None:
    """A file covering more temperatures than the run is narrowed to the run.

    One expensive sweep to a high temperature is then replotted over any
    subset of its own grid.

    """
    from phonopy.qha.free_energy_io import (
        PhononFreeEnergies,
        write_free_energies_hdf5,
    )

    stored = np.arange(0.0, 1001.0, 10.0)
    values = -0.01 * (stored[:, None] / 100.0) ** 2 * np.arange(1, 4)[None, :]
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    path = tmp_path / "fe.hdf5"
    write_free_energies_hdf5(
        PhononFreeEnergies(stored, values, lattice_lengths=lengths), path
    )

    wanted = np.arange(0.0, 401.0, 10.0)
    read = _read_free_energies(str(path), PhononFreeEnergies, wanted, lengths)
    assert read.free_energies.shape == (len(wanted), 3)
    np.testing.assert_allclose(read.free_energies, values[: len(wanted)])

    # Every second temperature, which is a subset but not a leading slice.
    coarse = np.arange(0.0, 401.0, 20.0)
    read = _read_free_energies(str(path), PhononFreeEnergies, coarse, lengths)
    assert read.free_energies.shape == (len(coarse), 3)
    np.testing.assert_allclose(read.free_energies, values[: len(wanted) : 2])


def test_phonon_free_energies_round_trip(
    ph_nacl: Phonopy, tmp_path: pathlib.Path
) -> None:
    """Phonon free energies survive a write and read, and pass the checks.

    This is the route of a temperature-dependent method: the free energies are
    computed elsewhere, written to a file, and read back for the analysis.

    """
    from phonopy.physical_units import get_physical_units
    from phonopy.qha.free_energy_io import (
        PhononFreeEnergies,
        read_free_energies_hdf5,
        write_free_energies_hdf5,
    )
    from phonopy.qha.thermal import compute_thermal_properties

    phonopys = [scaled_phonopy(ph_nacl, np.array([s, s, s])) for s in (0.99, 1.0, 1.01)]
    lengths = np.array([np.linalg.norm(ph.unitcell.cell, axis=1) for ph in phonopys])
    fe_phonon, _, _ = compute_thermal_properties(phonopys, TEMPERATURES, MESH)
    fe_phonon_ev = fe_phonon / get_physical_units().EvTokJmol

    path = tmp_path / "fph.hdf5"
    write_free_energies_hdf5(
        PhononFreeEnergies(TEMPERATURES, fe_phonon_ev, lattice_lengths=lengths), path
    )

    back = read_free_energies_hdf5(path)
    assert isinstance(back, PhononFreeEnergies)
    np.testing.assert_allclose(back.free_energies, fe_phonon_ev)
    np.testing.assert_allclose(
        _read_free_energies(
            str(path), PhononFreeEnergies, TEMPERATURES, lengths
        ).free_energies,
        fe_phonon_ev,
    )


def _decomposed(temperatures: NDArray[np.double]) -> dict[str, NDArray[np.double]]:
    """Return a free energy and the three terms it was assembled from."""
    grid = np.arange(1, 4)[None, :]
    potential = 0.02 * (temperatures[:, None] / 100.0) * grid
    reference = -40.0 - 0.1 * grid[0]
    return {
        "free_energies": -0.01 * (temperatures[:, None] / 100.0) ** 2 * grid,
        "reference_energies": reference,
        "potential_energies": potential,
        "harmonic_potential_energies": 0.5 * potential,
    }


def test_free_energy_terms_round_trip(tmp_path: pathlib.Path) -> None:
    """The SSCHA terms survive a write and read, and narrow with the values.

    reference_energies is what lets the reader choose the energy scale: added
    back it puts F on the potential's own, and left out F stays measured from
    the undisplaced cell.

    """
    from phonopy.qha.free_energy_io import (
        PhononFreeEnergies,
        SSCHAFreeEnergies,
        read_free_energies_hdf5,
        write_free_energies_hdf5,
    )

    stored = np.arange(0.0, 1001.0, 10.0)
    terms = _decomposed(stored)
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    path = tmp_path / "fph.hdf5"
    write_free_energies_hdf5(
        SSCHAFreeEnergies(stored, lattice_lengths=lengths, **terms), path
    )

    back = read_free_energies_hdf5(path)
    assert isinstance(back, SSCHAFreeEnergies)
    for name, values in terms.items():
        np.testing.assert_allclose(getattr(back, name), values)

    # The terms that have a temperature axis are narrowed with the free
    # energies, so they stay aligned; the two that do not are left alone.
    # Narrowing keeps the type, and the SSCHA ones pass as phonon free
    # energies.
    wanted = np.arange(0.0, 401.0, 20.0)
    read = _read_free_energies(str(path), PhononFreeEnergies, wanted, lengths)
    assert isinstance(read, SSCHAFreeEnergies)
    for name in SSCHAFreeEnergies.TEMPERATURE_DEPENDENT:
        if name in terms:
            assert getattr(read, name).shape == (len(wanted), 3)
            np.testing.assert_allclose(
                getattr(read, name), terms[name][: len(wanted) * 2 : 2]
            )
    for name in SSCHAFreeEnergies.TEMPERATURE_INDEPENDENT:
        np.testing.assert_allclose(getattr(read, name), terms[name])


def _sweep(temperatures, lengths, iterations=6):
    """Return one SSCHATrace per grid point and temperature."""
    from phonopy.sscha.trace import SSCHATrace

    rng = np.random.default_rng(0)
    runs = []
    for column, cell in enumerate(lengths):
        for t in temperatures:

            def series(base):
                v = base + rng.normal(0.0, 1e-5, iterations)
                v[0] += 5e-4  # a transient first iteration
                return v

            runs.append(
                SSCHATrace(
                    temperature=float(t),
                    free_energies=series(0.1 + 0.001 * column - 1e-5 * t),
                    errors=rng.uniform(1e-6, 1e-5, iterations),
                    potential_energies=series(0.2),
                    harmonic_potential_energies=series(0.15),
                    reference_energy=-40.0 - column,
                    lattice_lengths=np.array(cell),
                )
            )
    return runs


def test_assemble_sscha_free_energies() -> None:
    """The runs are placed by what they carry, and each averages itself.

    Another transient is a second assembly of the same runs, so it costs no
    sampling; the file records which one it was.

    """
    from phonopy.qha.free_energy_io import assemble_sscha_free_energies

    temperatures = np.arange(0.0, 31.0, 10.0)
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    runs = _sweep(temperatures, lengths)

    fe = assemble_sscha_free_energies(runs, temperatures, lengths, transient=1)
    assert fe.free_energies.shape == (4, 3)
    assert fe.transient_iterations == 1
    np.testing.assert_allclose(fe.lattice_lengths, lengths)

    # Placement is by content, so the order given does not matter.
    shuffled = assemble_sscha_free_energies(
        runs[::-1], temperatures, lengths, transient=1
    )
    np.testing.assert_allclose(shuffled.free_energies, fe.free_energies)

    # Each entry is that run's own average and combined error.
    run = runs[0]
    row = int(np.argmin(np.abs(temperatures - run.temperature)))
    column = int(np.argmin(np.abs(lengths - run.lattice_lengths).sum(axis=1)))
    average = run.averaged(1)
    assert fe.free_energies[row, column] == pytest.approx(average.free_energy)
    assert fe.errors[row, column] == pytest.approx(average.error)

    # A second transient moves the values without touching the runs.
    other = assemble_sscha_free_energies(runs, temperatures, lengths, transient=2)
    assert other.transient_iterations == 2
    assert not np.allclose(other.free_energies, fe.free_energies)


def test_assemble_sscha_free_energies_gathers_a_wider_sweep() -> None:
    """A run at a temperature off the grid is left out, not placed at a neighbour."""
    from phonopy.qha.free_energy_io import assemble_sscha_free_energies

    temperatures = np.arange(0.0, 31.0, 10.0)
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    runs = _sweep(temperatures, lengths)
    off_grid = _sweep(np.array([5.0, 15.0, 40.0]), lengths)

    fe = assemble_sscha_free_energies(runs, temperatures, lengths, transient=1)
    gathered = assemble_sscha_free_energies(
        runs + off_grid, temperatures, lengths, transient=1
    )
    np.testing.assert_allclose(gathered.free_energies, fe.free_energies)

    # A temperature the sweep never made is missing, and the message says how
    # many runs were left out.
    with pytest.raises(ValueError, match="not on the grid"):
        assemble_sscha_free_energies(runs + off_grid, np.array([0.0, 12.0]), lengths)


def test_assemble_sscha_free_energies_refuses_a_gap_and_a_clash() -> None:
    """A grid point no run covers stops the assembly, and so does a double."""
    from phonopy.qha.free_energy_io import assemble_sscha_free_energies

    temperatures = np.arange(0.0, 31.0, 10.0)
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    runs = _sweep(temperatures, lengths)

    with pytest.raises(ValueError, match="values missing"):
        assemble_sscha_free_energies(runs[:-1], temperatures, lengths)
    with pytest.raises(ValueError, match="Two runs cover"):
        assemble_sscha_free_energies(runs + runs[:1], temperatures, lengths)
    short = dataclasses.replace(
        runs[0],
        free_energies=runs[0].free_energies[:4],
        errors=runs[0].errors[:4],
        potential_energies=runs[0].potential_energies[:4],
        harmonic_potential_energies=runs[0].harmonic_potential_energies[:4],
    )
    with pytest.raises(ValueError, match="iterations. Averaging over"):
        assemble_sscha_free_energies([short] + runs[1:], temperatures, lengths)


def test_transient_iterations_is_kept_as_a_label(tmp_path: pathlib.Path) -> None:
    """The averaged file records which iterations it was taken from.

    The iterations themselves are in the SSCHATrace files the averaging read,
    so nothing here can check the count; it travels with the averages so that
    two of these files can be compared knowing how each was taken.

    """
    from phonopy.qha.free_energy_io import (
        SSCHAFreeEnergies,
        read_free_energies_hdf5,
        write_free_energies_hdf5,
    )

    temperatures = np.arange(0.0, 101.0, 10.0)
    terms = _decomposed(temperatures)
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])
    path = tmp_path / "fph.hdf5"
    write_free_energies_hdf5(
        SSCHAFreeEnergies(
            temperatures, lattice_lengths=lengths, transient_iterations=2, **terms
        ),
        path,
    )
    back = read_free_energies_hdf5(path)
    assert back.transient_iterations == 2
    assert isinstance(back.transient_iterations, int)

    # It is optional, and absent means the file does not say.
    write_free_energies_hdf5(
        SSCHAFreeEnergies(temperatures, lattice_lengths=lengths, **terms), path
    )
    assert read_free_energies_hdf5(path).transient_iterations is None


def test_free_energy_terms_are_checked() -> None:
    """The halves are the input; their difference is derived and checked.

    Passing the difference on its own is the way in for a sweep that recorded
    no more than that, and is transitional.

    """
    from phonopy.qha.free_energy_io import ElectronicFreeEnergies, SSCHAFreeEnergies

    temperatures = np.arange(0.0, 101.0, 10.0)
    terms = _decomposed(temperatures)
    values = terms.pop("free_energies")
    reference = terms["reference_energies"]
    halves = {
        "potential_energies": terms["potential_energies"],
        "harmonic_potential_energies": terms["harmonic_potential_energies"],
    }
    difference = halves["potential_energies"] - halves["harmonic_potential_energies"]

    with pytest.raises(TypeError, match="reference_energies"):
        SSCHAFreeEnergies(temperatures, values, **halves)

    # The halves are the ordinary input, and the difference comes from them.
    made = SSCHAFreeEnergies(
        temperatures,
        values,
        reference_energies=reference,
        **halves,
    )
    np.testing.assert_allclose(made.anharmonic_corrections, difference)

    # Without them, only the transitional input will do.
    with pytest.raises(ValueError, match="Give potential_energies"):
        SSCHAFreeEnergies(
            temperatures,
            values,
            reference_energies=reference,
        )
    SSCHAFreeEnergies(
        temperatures,
        values,
        reference_energies=reference,
        anharmonic_corrections=difference,
    )

    with pytest.raises(ValueError, match="given together"):
        SSCHAFreeEnergies(
            temperatures,
            values,
            reference_energies=reference,
            potential_energies=halves["potential_energies"],
        )
    with pytest.raises(ValueError, match="must equal potential_energies"):
        SSCHAFreeEnergies(
            temperatures,
            values,
            reference_energies=reference,
            anharmonic_corrections=halves["potential_energies"],
            **halves,
        )
    with pytest.raises(ValueError, match="reference_energies is one value per grid"):
        SSCHAFreeEnergies(
            temperatures,
            values,
            reference_energies=reference[:2],
            **halves,
        )

    # The electronic term has no such fields to be given at all.
    with pytest.raises(TypeError, match="reference_energies"):
        ElectronicFreeEnergies(
            temperatures,
            values,
            reference_energies=reference,
            **halves,
        )


def test_internal_energies_from_the_free_energies(tmp_path: pathlib.Path) -> None:
    """--use-mlp-internal-energies needs a file that carries them.

    Falling back to U = 0 would leave the static energy out of the surface
    altogether, so a file that does not record it stops the run.

    """
    from phonopy.cui.phonopy_anisotropic_qha_script import (
        internal_energies_from_the_potential,
    )
    from phonopy.qha.free_energy_io import (
        PhononFreeEnergies,
        SSCHAFreeEnergies,
        write_free_energies_hdf5,
    )

    temperatures = np.arange(0.0, 101.0, 10.0)
    terms = _decomposed(temperatures)
    lengths = np.array([[3.0, 3.0, 5.0], [3.1, 3.1, 5.1], [3.2, 3.2, 5.2]])

    with pytest.raises(SystemExit, match="needs --phonon-free-energies"):
        internal_energies_from_the_potential(None)

    bare = tmp_path / "bare.hdf5"
    write_free_energies_hdf5(
        PhononFreeEnergies(
            temperatures, terms["free_energies"], lattice_lengths=lengths
        ),
        bare,
    )
    read = _read_free_energies(str(bare), PhononFreeEnergies, temperatures, lengths)
    assert isinstance(read, PhononFreeEnergies)
    with pytest.raises(SystemExit, match="do not record the energy"):
        internal_energies_from_the_potential(read, str(bare))

    full = tmp_path / "full.hdf5"
    write_free_energies_hdf5(
        SSCHAFreeEnergies(temperatures, lattice_lengths=lengths, **terms),
        full,
    )
    read = _read_free_energies(str(full), PhononFreeEnergies, temperatures, lengths)
    np.testing.assert_allclose(
        internal_energies_from_the_potential(read, str(full)),
        terms["reference_energies"],
    )


@pytest.mark.parametrize(
    "options,expected",
    [
        (
            [],
            [
                "dataset=ds.hdf5",
                "fc_calculator=symfc",
                "exclude_gamma_acoustic=true",
            ],
        ),
        (
            ["--fc-calculator", "traditional", "--no-exclude-gamma-acoustic"],
            [
                "dataset=ds.hdf5",
                "fc_calculator=traditional",
                "exclude_gamma_acoustic=false",
            ],
        ),
        (
            ["--phonon-free-energies", "fph.hdf5"],
            ["dataset=ds.hdf5", "phonon_free_energies=fph.hdf5"],
        ),
        (
            ["--phonon-free-energies", "fph.hdf5", "--use-mlp-internal-energies"],
            [
                "dataset=ds.hdf5",
                "phonon_free_energies=fph.hdf5",
                "use_mlp_internal_energies=true",
            ],
        ),
    ],
)
def test_provenance_records_the_settings_of_the_route(
    options: list[str], expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The header names the settings that produced the phonon free energy.

    With --phonon-free-energies no force constants are built and no mesh is
    sampled, so the force-constant settings are left out and the file that
    supplied the free energies is named instead.

    """
    from phonopy.cui.phonopy_anisotropic_qha_script import (
        _provenance,
        get_options,
    )

    monkeypatch.setattr(sys, "argv", ["phonopy-anisotropic-qha", "ds.hdf5", *options])
    assert _provenance(get_options()) == expected
