# SPDX-License-Identifier: BSD-3-Clause
"""Run the quasi-harmonic approximation from phonopy_params.yaml files.

Reads one phonopy_params.yaml per volume and the static energies, runs
run_qha, and writes the thermodynamic properties and the lattice parameters
versus temperature.

Usage::

    phonopy-run-qha e-v.dat phonopy_params.yaml-{00..10} --tmax 1000 -p

"""

from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from phonopy import Phonopy, run_qha
from phonopy.cui.load_helper import (
    get_nac_params,
    produce_force_constants,
    select_and_extract_force_constants,
)
from phonopy.cui.plot_helper import require_matplotlib
from phonopy.electron.states import read_electronic_states_hdf5
from phonopy.file_IO import read_v_e
from phonopy.interface.phonopy_yaml import PhonopyYaml
from phonopy.physical_units import get_calculator_physical_units
from phonopy.qha import output, plot
from phonopy.qha.free_energy_io import (
    ElectronicFreeEnergies,
    check_free_energies,
    read_free_energies_hdf5,
)
from phonopy.qha.qha import QHAResult
from phonopy.structure.dataset import forces_in_dataset

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def get_options() -> Namespace:
    """Parse command-line options."""
    parser = ArgumentParser(
        description="Run the quasi-harmonic approximation from "
        "phonopy_params.yaml files."
    )
    parser.add_argument(
        "filenames",
        nargs="+",
        metavar="FILE",
        help="e-v.dat followed by one phonopy_params.yaml per volume, in the "
        "order of the volumes in e-v.dat. e-v.dat can be omitted with "
        "--electronic-states",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        default=None,
        help="highest temperature of the results in K (default: 1000, or the "
        "temperatures of --electronic-free-energies when neither --tmax nor "
        "--dt is given)",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="temperature step in K (default: 10, or the temperatures of "
        "--electronic-free-energies when neither --tmax nor --dt is given)",
    )
    parser.add_argument(
        "--mesh",
        type=float,
        default=200.0,
        help="phonon sampling mesh (default: %(default)s)",
    )
    parser.add_argument(
        "--exclude-gamma-acoustic",
        action=BooleanOptionalAction,
        default=True,
        help="exclude the three acoustic modes at Gamma, whose frequencies are "
        "nearly zero, from the phonon thermal properties "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--pressure",
        type=float,
        default=None,
        help="pressure in GPa (default: 0)",
    )
    parser.add_argument(
        "--eos",
        choices=("vinet", "birch_murnaghan", "murnaghan"),
        default="vinet",
        help="equation of state (default: %(default)s)",
    )
    electronic = parser.add_mutually_exclusive_group()
    electronic.add_argument(
        "--electronic-states",
        metavar="FILE",
        help="calculate the electronic free energy from the electronic states "
        "in an hdf5 file written by phonopy-vasp-efe --es",
    )
    electronic.add_argument(
        "--electronic-free-energies",
        metavar="FILE",
        help="add F_el(T) - F_el(0) read from an hdf5 file",
    )
    parser.add_argument(
        "--electronic-window",
        type=float,
        default=None,
        metavar="EV",
        help="half-width of the energy window F_el is integrated over "
        "(default: 16 k_B T of the highest temperature, at least 0.5 eV)",
    )
    parser.add_argument(
        "--electronic-spacing",
        type=float,
        default=0.0005,
        metavar="EV",
        help="spacing of the energy grid inside that window (default: 0.0005)",
    )
    parser.add_argument(
        "--symmetrize-tetrahedra",
        action=BooleanOptionalAction,
        default=False,  # CHANGE-AT-V5: default True
        help="average the tetrahedron weights of F_el over the point group, so "
        "that the sum over irreducible k-points equals the sum over all of "
        "them (default: %(default)s)",
    )
    parser.add_argument(
        "-p",
        "--plot",
        dest="is_graph_plot",
        action="store_true",
        help="show the main results in a figure",
    )
    parser.add_argument(
        "-s",
        "--save",
        dest="is_graph_save",
        action="store_true",
        help="save the figures of the results in pdf",
    )
    args = parser.parse_args()
    if args.dt is not None and args.dt <= 0:
        parser.error("--dt must be positive.")
    return args


def _split_filenames(
    filenames: Sequence[str], has_electronic_states: bool
) -> tuple[str | None, list[str]]:
    """Return the file of volumes and energies, and the phonopy yaml files.

    The former is None when the first file is not such a file, which is
    allowed only with the electronic states because they carry the energies.

    """
    try:
        read_v_e(filenames[0])
    except (ValueError, IndexError, RuntimeError) as exc:
        if not has_electronic_states:
            raise SystemExit(
                f"{filenames[0]} could not be read as volumes and energies. "
                "The first file has to be e-v.dat unless --electronic-states "
                "is given."
            ) from exc
        return None, list(filenames)
    return filenames[0], list(filenames[1:])


def _load_phonopy(filename: str) -> Phonopy:
    """Return a Phonopy made only from what the yaml file contains.

    phonopy.load is not used, because it also reads FORCE_SETS,
    FORCE_CONSTANTS, force_constants.hdf5 and BORN in the current directory.
    The same file would then be used for all volumes.

    """
    phpy_yaml = PhonopyYaml()
    phpy_yaml.read(filename)
    if phpy_yaml.unitcell is None:
        raise SystemExit(f"{filename} has no crystal structure.")
    if phpy_yaml.force_constants is None and not forces_in_dataset(phpy_yaml.dataset):
        raise SystemExit(
            f"{filename} has neither forces nor force constants. "
            "phonopy_params.yaml written by phonopy or phonopy-load has them."
        )

    phonon = Phonopy(
        phpy_yaml.unitcell,
        supercell_matrix=(
            np.eye(3, dtype="int64")
            if phpy_yaml.supercell_matrix is None
            else phpy_yaml.supercell_matrix
        ),
        primitive_matrix=(
            "auto" if phpy_yaml.primitive_matrix is None else phpy_yaml.primitive_matrix
        ),
        calculator=phpy_yaml.calculator,
        site_mixture_scheme=phpy_yaml.site_mixture_scheme or "merge",
        log_level=0,
    )
    if phpy_yaml.nac_params is not None:
        phonon.nac_params = get_nac_params(
            nac_params=phpy_yaml.nac_params,
            is_nac=False,
            nac_factor=get_calculator_physical_units(phpy_yaml.calculator).nac_factor,
        )
    if phpy_yaml.dataset is not None:
        phonon.dataset = phpy_yaml.dataset
    if phpy_yaml.force_constants is None:
        produce_force_constants(phonon, use_symfc_projector=True)
    else:
        phonon.force_constants = select_and_extract_force_constants(
            phonon, force_constants=phpy_yaml.force_constants
        )
    return phonon


def _read_internal_energies(
    ev_filename: str, filenames: Sequence[str], phonopys: Sequence[Phonopy]
) -> NDArray[np.double]:
    """Return the energies in e-v.dat after checking its volumes."""
    volumes, energies = read_v_e(ev_filename)
    if len(volumes) != len(phonopys):
        raise SystemExit(
            f"{ev_filename} has {len(volumes)} volumes, but {len(phonopys)} "
            "phonopy yaml files are given."
        )
    for filename, phonon, volume in zip(filenames, phonopys, volumes, strict=True):
        to_angstrom = get_calculator_physical_units(phonon.calculator).distance_to_A
        expected = phonon.primitive.volume * to_angstrom**3
        if abs(volume - expected) > 1e-4 * expected:
            raise SystemExit(
                f"The volume {volume:.6f} in {ev_filename} is different from the "
                f"primitive cell volume {expected:.6f} of {filename} "
                f"(angstrom^3). {ev_filename} has to have the volumes and the "
                "energies of the primitive cells in the order of the files."
            )
    return energies


def _get_temperatures(
    tmax: float | None, dt: float | None, free_energies: ElectronicFreeEnergies | None
) -> NDArray[np.double]:
    """Return the temperatures of the calculation.

    They go one step above tmax, because the highest temperature is used only
    for the numerical derivatives and is not in the results.

    """
    if tmax is None and dt is None and free_energies is not None:
        return free_energies.temperatures
    _tmax = 1000.0 if tmax is None else tmax
    _dt = 10.0 if dt is None else dt
    return np.arange(0.0, _tmax + 1.5 * _dt, _dt)


def _read_electronic_free_energies(filename: str) -> ElectronicFreeEnergies:
    """Read electronic free energies, refusing those of phonons."""
    free_energies = read_free_energies_hdf5(filename)
    if not isinstance(free_energies, ElectronicFreeEnergies):
        raise SystemExit(
            f"{filename} has {type(free_energies).__name__}, but "
            "ElectronicFreeEnergies are needed."
        )
    return free_energies


def _warn_imaginary_modes(
    filenames: Sequence[str], phonopys: Sequence[Phonopy]
) -> None:
    """Print the files whose phonons have imaginary modes.

    Up to three modes may be left out of the sums without a warning, because
    they are the acoustic modes at Gamma.

    """
    for filename, phonon in zip(filenames, phonopys, strict=True):
        tprops = phonon.thermal_properties
        assert tprops is not None
        if tprops.number_of_modes - tprops.number_of_integrated_modes > 3:
            print(f"# Warning: {filename} has imaginary modes.")


def _write_results(result: QHAResult) -> None:
    """Write all results in text files."""
    output.write_helmholtz_volume(result)
    output.write_helmholtz_volume_fitted(result)
    output.write_volume_temperature(result)
    output.write_thermal_expansion(result)
    output.write_gibbs_temperature(result)
    output.write_entropy_temperature(result)
    output.write_enthalpy_temperature(result)
    output.write_bulk_modulus_temperature(result)
    output.write_heat_capacity_P(result)
    output.write_gruneisen_temperature(result)
    if result.lattice is not None:
        output.write_lattice_parameters_temperature(result)
        output.write_axial_thermal_expansion(result)


def _save_figures(result: QHAResult) -> None:
    """Save the figures in pdf, named as the text files of the same data."""
    import matplotlib
    import matplotlib.pyplot as plt

    figures: dict[str, Callable[[QHAResult], Figure]] = {
        "helmholtz-volume": plot.plot_helmholtz_volume,
        "volume-temperature": plot.plot_volume_temperature,
        "thermal_expansion": plot.plot_thermal_expansion,
        "gibbs-temperature": plot.plot_gibbs_temperature,
        "bulk_modulus-temperature": plot.plot_bulk_modulus_temperature,
        "Cp-temperature_polyfit": plot.plot_heat_capacity_P,
        "gruneisen-temperature": plot.plot_gruneisen_temperature,
    }
    if result.lattice is not None:
        figures["lattice_parameters-temperature"] = plot.plot_lattice_parameters
        figures["axial_thermal_expansion"] = plot.plot_axial_thermal_expansion
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        for name, plot_function in figures.items():
            fig = plot_function(result)
            fig.savefig(f"{name}.pdf")
            plt.close(fig)


def main() -> None:
    """Run the phonopy-run-qha command."""
    args = get_options()
    if args.is_graph_plot or args.is_graph_save:
        require_matplotlib()

    ev_filename, filenames = _split_filenames(
        args.filenames, args.electronic_states is not None
    )
    if len(filenames) < 5:
        raise SystemExit(
            f"At least 5 volumes are needed, but {len(filenames)} phonopy yaml "
            "file(s) are given."
        )
    phonopys = [_load_phonopy(filename) for filename in filenames]
    n_nac = sum(phonon.nac_params is not None for phonon in phonopys)
    print(
        f"# {len(phonopys)} phonopy yaml files were read. {n_nac} of them have "
        "parameters of non-analytical term correction."
    )

    internal_energies = None
    if ev_filename is not None:
        internal_energies = _read_internal_energies(ev_filename, filenames, phonopys)
        print(f"# Static energies were read from {ev_filename}.")

    electronic_structures = None
    if args.electronic_states is not None:
        electronic_structures = read_electronic_states_hdf5(args.electronic_states)
        print(f"# Electronic states were read from {args.electronic_states}.")

    free_energies = None
    if args.electronic_free_energies is not None:
        free_energies = _read_electronic_free_energies(args.electronic_free_energies)
        print(
            "# Electronic free energies were read from "
            f"{args.electronic_free_energies}."
        )

    temperatures = _get_temperatures(args.tmax, args.dt, free_energies)
    electronic_free_energies = None
    if free_energies is not None:
        lattice_lengths = np.array(
            [
                np.linalg.norm(phonon.unitcell.cell, axis=1)
                * get_calculator_physical_units(phonon.calculator).distance_to_A
                for phonon in phonopys
            ]
        )
        electronic_free_energies = check_free_energies(
            free_energies,
            ElectronicFreeEnergies,
            temperatures,
            lattice_lengths,
            filename=args.electronic_free_energies,
        ).free_energies

    result = run_qha(
        phonopys,
        temperatures,
        internal_energies,
        electronic_structures=electronic_structures,
        electronic_free_energies=electronic_free_energies,
        mesh=args.mesh,
        pressure=args.pressure,
        eos=args.eos,
        verbose=True,
        exclude_gamma_acoustic=args.exclude_gamma_acoustic,
        electronic_window=args.electronic_window,
        electronic_spacing=args.electronic_spacing,
        symmetrize_tetrahedra=args.symmetrize_tetrahedra,
    )
    _warn_imaginary_modes(filenames, phonopys)
    _write_results(result)
    if args.is_graph_save:
        _save_figures(result)
    if args.is_graph_plot:
        import matplotlib.pyplot as plt

        plot.plot_qha(result)
        plt.show()


if __name__ == "__main__":
    main()
