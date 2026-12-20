# SPDX-License-Identifier: BSD-3-Clause
"""Calculate electronic free energy from vasprun.xml at temperatures.

Here the free energy is approximately given by:

    energy(sigma->0) - energy(T=0) + energy(T) - entropy(T) * T

The temperature-dependent part is integrated by the linear tetrahedron
method over the mesh the vasprun.xml describes. Files that carry no mesh,
and --k-point-sum, take the sum over irreducible k-points this command used
to perform, which converges far more slowly.

"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import textwrap
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from phonopy.electron.kpoint_sum import compute_thermal_properties_by_kpoint_sum
from phonopy.electron.states import (
    ElectronicStates,
    write_electronic_states_hdf5,
)
from phonopy.electron.tetrahedron import compute_thermal_properties_by_tetrahedron
from phonopy.interface.vasp import parse_vasprunxml
from phonopy.structure.atoms import PhonopyAtoms


@dataclasses.dataclass
class PhonopyVaspEfeMockArgs:
    """Mock args of ArgumentParser."""

    scale_factor: float = 1.0
    tmax: float = 1000.0
    tmin: float = 0.0
    tstep: float = 10.0
    quiet: bool = False
    k_point_sum: bool = False
    symmetrize_tetrahedra: bool = False  # CHANGE-AT-V5: default True
    electronic_window: float | None = None
    electronic_spacing: float = 0.0005
    write_electronic_states: bool = False
    filenames: Sequence[os.PathLike | str] | None = None


def get_options() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Phonopy vasp-efe command-line-tool")
    default_vals = PhonopyVaspEfeMockArgs()
    parser.add_argument(
        "--scale-factor",
        dest="scale_factor",
        type=float,
        default=default_vals.scale_factor,
        help="Scaling factor for volume, energy, and free energy (default: 1.0)",
    )
    parser.add_argument(
        "--tmax",
        dest="tmax",
        type=float,
        default=default_vals.tmax,
        help="Maximum calculated temperature",
    )
    parser.add_argument(
        "--tmin",
        dest="tmin",
        type=float,
        default=default_vals.tmin,
        help="Minimum calculated temperature",
    )
    parser.add_argument(
        "--tstep",
        dest="tstep",
        type=float,
        default=default_vals.tstep,
        help="Calculated temperature step",
    )
    parser.add_argument(
        "--quiet",
        dest="quiet",
        action="store_true",
        default=default_vals.quiet,
        help="Suppress progress messages printed while reading vasprun.xml files",
    )
    parser.add_argument(
        "--k-point-sum",
        dest="k_point_sum",
        action="store_true",
        default=default_vals.k_point_sum,
        help=(
            "Integrate the electronic free energy by summing Fermi-Dirac "
            "occupations over the irreducible k-points instead of by the "
            "linear tetrahedron method, which is the default. The sum needs "
            "far more k-points to converge, and is what this command wrote "
            "before"
        ),
    )
    parser.add_argument(
        "--symmetrize-tetrahedra",
        dest="symmetrize_tetrahedra",
        action=argparse.BooleanOptionalAction,
        default=default_vals.symmetrize_tetrahedra,
        help=(
            "Average the tetrahedron weights over the point group, so that "
            "the sum over irreducible k-points equals the sum over all of "
            "them (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--electronic-window",
        dest="electronic_window",
        type=float,
        default=default_vals.electronic_window,
        metavar="EV",
        help=(
            "Half-width of the energy window the tetrahedron method integrates "
            "over (default: 16 k_B T of the highest temperature, at least 0.5 eV)"
        ),
    )
    parser.add_argument(
        "--electronic-spacing",
        dest="electronic_spacing",
        type=float,
        default=default_vals.electronic_spacing,
        metavar="EV",
        help="Spacing of the energy grid inside that window (default: %(default)s)",
    )
    parser.add_argument(
        "--es",
        "--write-electronic-states",
        dest="write_electronic_states",
        action="store_true",
        default=default_vals.write_electronic_states,
        help=(
            'Write eigenvalues etc. in "electronic_states.hdf5" instead of '
            'computing electronic free energies ("fe-v.dat")'
        ),
    )
    parser.add_argument(
        "filenames",
        nargs="*",
        help="Filenames: vasprun.xml's of all volumes in correct order",
    )
    args = parser.parse_args()
    return args


def get_free_energy_lines(temperatures: NDArray, free_energies: NDArray) -> list[str]:
    """Return Free energy lines."""
    lines = []
    n_vol = free_energies.shape[1]
    for t, fe in zip(temperatures, free_energies, strict=True):
        lines.append(("%10.4f " + " %15.8f" * n_vol) % ((t,) + tuple(fe)))
    return lines


def get_ev_lines(
    volumes: NDArray[np.double], energies: NDArray[np.double]
) -> list[str]:
    """Return e-v.dat lines."""
    lines_ev = ["#   cell volume        energy of cell other than phonon"]
    lines_ev += [
        "%20.8f %20.8f" % (v, e) for v, e in zip(volumes, energies, strict=True)
    ]
    return lines_ev


def _sampling_grid(vxml, use_kpoints_opt: bool) -> dict:
    """Return the kpoints, mesh and cell of a vasprun.xml, or nothing.

    What the tetrahedron method needs beyond the eigenvalues, as the keyword
    arguments of ElectronicStates. A file whose k-points are an explicit list
    rather than a generated mesh carries no divisions, and is left to the
    k-point sum.

    Whether the k-points can then be paired with a grid is not decided here;
    a half-shifted mesh is read off them later, and an irregular list fails
    that. See get_ir_kpoint_map.

    """
    try:
        mesh = vxml.k_mesh_kpoints_opt if use_kpoints_opt else vxml.k_mesh
        kpoints = vxml.kpointlist_kpoints_opt if use_kpoints_opt else vxml.kpointlist
    except (RuntimeError, ValueError, TypeError):
        return {}
    mesh = np.asarray(mesh)
    if mesh.shape != (3,) or (mesh < 1).any() or vxml.symbols is None:
        return {}
    return {
        "kpoints": np.array(kpoints, dtype="double"),
        "mesh": mesh.astype("int64"),
        "cell": PhonopyAtoms(
            symbols=vxml.symbols,
            cell=vxml.lattice[-1],
            scaled_positions=vxml.points[-1],
        ),
    }


def collect_electronic_states(
    args: argparse.Namespace | PhonopyVaspEfeMockArgs,
    verbose: bool = False,
) -> tuple[NDArray[np.double], NDArray[np.double], list[ElectronicStates]]:
    """Parse vasprun.xml files into volumes, energies, and electronic states.

    Returns (volumes (angstrom^3), energies (eV, sigma->0), electronic
    states) in the file order. When ``verbose`` is True, progress is
    printed to stdout: which file is being read and what is found in it
    (volume, NELECT, the k-point mesh used).

    """
    volumes = []
    energy_sigma0 = []
    states_list = []
    assert args.filenames is not None
    filenames = list(args.filenames)
    if verbose:
        print("Reading %d vasprun.xml file(s)" % len(filenames))
        sys.stdout.flush()
    for i, filename in enumerate(filenames):
        if verbose:
            print("  [%d/%d] reading %s" % (i + 1, len(filenames), filename))
            sys.stdout.flush()
        vxml = parse_vasprunxml(filename)
        # With KPOINTS_OPT the electronic DOS (hence the free energy) is
        # evaluated on the denser kpoints_opt mesh, so prefer it when present.
        if vxml.has_kpoints_opt:
            weights = vxml.k_weights_kpoints_opt
            eigenvalues = vxml.eigenvalues_kpoints_opt[:, :, :, 0]
            k_mesh = vxml.k_mesh_kpoints_opt
            kpoints_label = "KPOINTS_OPT mesh"
        else:
            weights = vxml.k_weights
            eigenvalues = vxml.eigenvalues[:, :, :, 0]
            k_mesh = vxml.k_mesh
            kpoints_label = "SCF mesh"
        grid = _sampling_grid(vxml, vxml.has_kpoints_opt)
        n_electrons = vxml.NELECT
        assert n_electrons is not None
        if verbose:
            k_mesh_str = "x".join("%d" % m for m in k_mesh)
            print(
                "        volume = %.4f A^3, NELECT = %g, "
                "electronic states on %s (%s)"
                % (vxml.volume[-1], n_electrons, kpoints_label, k_mesh_str)
            )
            sys.stdout.flush()
        states_list.append(
            ElectronicStates(
                eigenvalues=eigenvalues,
                weights=weights,
                n_electrons=n_electrons,
                spin_degeneracy=vxml.spin_degeneracy,
                fermi_energy=vxml.efermi,
                volume=vxml.volume[-1],
                internal_energy=vxml.energy_sigma0,
                **grid,
            )
        )
        volumes.append(vxml.volume[-1])
        energy_sigma0.append(vxml.energy_sigma0)
    if verbose:
        print("Done. %d volume(s) processed." % len(filenames))
        sys.stdout.flush()
    return (
        np.array(volumes, dtype="double"),
        np.array(energy_sigma0, dtype="double"),
        states_list,
    )


def _free_energy_of_one_volume(
    electronic_states: ElectronicStates,
    temperatures: NDArray[np.double],
    by_sum: bool = False,
    symmetrize_tetrahedra: bool = False,  # CHANGE-AT-V5: default True
    window: float | None = None,
    energy_spacing: float = 0.0005,
) -> tuple[NDArray[np.double], str, str]:
    """Return F_el(T) - F_el(0) of one volume in eV, how it was integrated, and why.

    The linear tetrahedron method unless the states carry no sampling grid or
    their k-points cannot be paired with one, and unless the k-point sum is
    asked for, which converges far more slowly. window and energy_spacing are
    passed to the tetrahedron method; the k-point sum does not use them.

    The reference is 0 K in both cases, which is what U(V) already holds.

    """
    if by_sum:
        reason = "asked for"
    else:
        try:
            properties = compute_thermal_properties_by_tetrahedron(
                electronic_states,
                temperatures,
                window=window,
                energy_spacing=energy_spacing,
                symmetrize_tetrahedra=symmetrize_tetrahedra,
            )
            return properties.free_energy, "linear tetrahedron method", ""
        except (ValueError, RuntimeError) as exc:
            reason = textwrap.shorten(str(exc), width=80, placeholder="...")
    properties = compute_thermal_properties_by_kpoint_sum(
        electronic_states, temperatures
    )
    return properties.free_energy, "k-point sum", reason


def _integration_summary(methods: Sequence[str]) -> str:
    """Return how the volumes were integrated, for the header of fe-v.dat.

    The file outlives the run that wrote it and is compared against others,
    so it says which route produced it. The routes are named per volume
    because a file without a sampling grid falls back on its own.

    """
    counted = {}
    for method in methods:
        counted[method] = counted.get(method, 0) + 1
    if len(counted) == 1:
        return next(iter(counted))
    return ", ".join(f"{method} ({n})" for method, n in counted.items())


def get_fe_ev_lines(
    args: argparse.Namespace | PhonopyVaspEfeMockArgs,
    verbose: bool = False,
) -> tuple[list[str], list[str]]:
    """Return Free energy vs volume lines.

    When ``verbose`` is True, progress is printed to stdout.

    """
    if verbose:
        print("T = %g..%g K step %g K" % (args.tmin, args.tmax, args.tstep))
        sys.stdout.flush()
    volumes, energy_sigma0, states_list = collect_electronic_states(
        args, verbose=verbose
    )

    n_vol = len(states_list)
    if verbose:
        print("Computing electronic free energies for %d volume(s)" % n_vol)
        sys.stdout.flush()
    temperatures = np.arange(args.tmin, args.tmax + 1e-8, args.tstep, dtype="double")
    free_energies = []
    methods = []
    for i, (energy, electronic_states) in enumerate(
        zip(energy_sigma0, states_list, strict=True)
    ):
        if verbose:
            print(
                "  [%d/%d] volume = %.4f A^3" % (i + 1, n_vol, electronic_states.volume)
            )
            sys.stdout.flush()
        fe, method, reason = _free_energy_of_one_volume(
            electronic_states,
            temperatures,
            by_sum=getattr(args, "k_point_sum", False),
            symmetrize_tetrahedra=getattr(args, "symmetrize_tetrahedra", False),
            window=getattr(args, "electronic_window", None),
            energy_spacing=getattr(args, "electronic_spacing", 0.0005),
        )
        if verbose:
            told = method if not reason else "%s (%s)" % (method, reason)
            print("        integrated by the %s" % told)
            sys.stdout.flush()
        free_energies.append(energy + fe)
        methods.append(method)
    if verbose:
        print("Done. %d volume(s) processed." % n_vol)
        sys.stdout.flush()

    scale_factor = args.scale_factor
    volumes = volumes * scale_factor
    energy_sigma0 = energy_sigma0 * scale_factor
    free_energies_arr = np.array(free_energies) * scale_factor

    lines_fe = []
    lines_fe.append(("# volume:  " + " %15.8f" * len(volumes)) % tuple(volumes))
    lines_fe.append("# integration: %s" % _integration_summary(methods))
    lines_fe.append("#    T(K)     Free energies")
    lines_fe += get_free_energy_lines(temperatures, free_energies_arr.T)

    lines_ev = get_ev_lines(volumes, energy_sigma0)

    return lines_fe, lines_ev


def main(**argparse_control: PhonopyVaspEfeMockArgs) -> None:
    """Run phonopy-vasp-efe."""
    args: PhonopyVaspEfeMockArgs | argparse.Namespace
    if argparse_control:
        args = argparse_control["args"]
    else:
        args = get_options()

    verbose = not getattr(args, "quiet", False)

    if getattr(args, "write_electronic_states", False):
        if args.scale_factor != 1.0:
            print("--scale-factor cannot be combined with --write-electronic-states.")
            sys.exit(1)
        volumes, energy_sigma0, states_list = collect_electronic_states(
            args, verbose=verbose
        )
        write_electronic_states_hdf5(states_list)
        print('* Electronic states are written in "electronic_states.hdf5".')

        with open("e-v.dat", "w") as w:
            w.write("\n".join(get_ev_lines(volumes, energy_sigma0)))
            w.write("\n")
            print('* energy (sigma->0) and volumes are written in "e-v.dat".')

        sys.exit(0)

    lines_fe, lines_ev = get_fe_ev_lines(args, verbose=verbose)

    with open("fe-v.dat", "w") as w:
        w.write("\n".join(lines_fe))
        w.write("\n")
        print('* Electronic free energies are written in "fe-v.dat".')

    with open("e-v.dat", "w") as w:
        w.write("\n".join(lines_ev))
        w.write("\n")
        print('* energy (sigma->0) and volumes are written in "e-v.dat".')

    sys.exit(0)
