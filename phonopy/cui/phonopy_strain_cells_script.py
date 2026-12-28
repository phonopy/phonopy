# SPDX-License-Identifier: BSD-3-Clause
"""Command to generate cells with sampled lattice parameters.

The free lattice-length degrees of freedom are determined from the
symmetry of the cell in the input phonopy(_disp).yaml. Run without ranges
to inspect the free DOF, then give a range per free parameter to sample
cells on a regular tensor grid with --grid. All lengths are in the native
length unit of the input cell.

"""

from __future__ import annotations

import os
import sys
from argparse import ArgumentParser, Namespace

import numpy as np

import phonopy
from phonopy.interface.calculator import write_crystal_structure
from phonopy.physical_units import get_calculator_physical_units
from phonopy.qha.lattice_sampling import (
    LatticeDOF,
    build_strain_cells_manifest,
    get_free_lattice_dof,
    grid_strained_cells,
    write_strain_cells_manifest,
)
from phonopy.structure.atoms import PhonopyAtoms

MANIFEST_FILENAME = "strain_cells.yaml"


def get_options() -> Namespace:
    """Parse command-line options."""
    parser = ArgumentParser(
        description=(
            "Generate cells with sampled lattice parameters (random or, with "
            "--grid, a regular tensor grid), preserving cell symmetry."
        )
    )
    parser.add_argument(
        "filename",
        nargs="?",
        default="phonopy_disp.yaml",
        help="phonopy(_disp).yaml providing the cell, supercell matrix and calculator",
    )
    for label in ("a", "b", "c"):
        parser.add_argument(
            f"--{label}",
            nargs=2,
            type=float,
            metavar=("MIN", "MAX"),
            help=f"range of lattice parameter {label}",
        )
    parser.add_argument(
        "--grid",
        type=int,
        nargs="+",
        required=False,
        default=None,
        metavar="N",
        help="number of points per free lattice DOF: one N (the same count on "
        "every free axis) or one N per free DOF. The cells are the tensor "
        "product",
    )
    parser.add_argument(
        "--symprec", type=float, default=1e-5, help="symmetry tolerance (default: 1e-5)"
    )
    return parser.parse_args()


def _print_dof(
    dof: LatticeDOF, volume: float, calculator: str, length_unit: str
) -> None:
    """Print the free lattice DOF and how to specify their ranges.

    For a few reference strains (+/-1, 2, 3 percent) the ready-to-copy
    ranges and the spanned min/max cell volume are shown. Because every
    lattice vector is scaled, the extreme volumes are the all-min and
    all-max corners, i.e. volume * (1 -/+ p)^3.

    """
    print(f"Calculator: {calculator}   Length unit: {length_unit}")
    print(
        f"Crystal system: {dof.crystal_system} "
        f"(space group No. {dof.spacegroup_number})"
    )
    tie = f"   ({dof.tie_description})" if dof.tie_description else ""
    print(f"Free lattice parameter(s): {', '.join(dof.labels)}{tie}")
    current = "   ".join(
        f"{label} = {dof.current_lengths[label]:.6f}" for label in dof.labels
    )
    print(f"  current: {current} {length_unit}   volume {volume:.4f} {length_unit}^3")
    print("Give a range per free parameter, e.g.")
    for percent in (1, 2, 3):
        factor = percent / 100
        ranges = "   ".join(
            f"--{label} {dof.current_lengths[label] * (1 - factor):.4f} "
            f"{dof.current_lengths[label] * (1 + factor):.4f}"
            for label in dof.labels
        )
        v_lo = volume * (1 - factor) ** 3
        v_hi = volume * (1 + factor) ** 3
        print(f"  +/-{percent}%   {ranges}   (volume {v_lo:.4f} .. {v_hi:.4f})")


def _resolve_grid_counts(values: list[int], dof: LatticeDOF) -> dict[str, int]:
    """Map the --grid values to a per-free-DOF point count.

    One value is broadcast to every free axis (a square grid); one value per
    free DOF sets each axis independently. Any other count is an error.

    """
    if len(values) == 1:
        return {label: values[0] for label in dof.labels}
    if len(values) == len(dof.labels):
        return dict(zip(dof.labels, values, strict=True))
    sys.exit(
        f"Error: --grid takes one value or one per free DOF {list(dof.labels)}, "
        f"but got {len(values)} values."
    )


def _strained_primitive(
    phonon: phonopy.Phonopy, unitcell: PhonopyAtoms
) -> PhonopyAtoms:
    """Return the primitive cell of one strained unit cell.

    The atoms are the primitive cell of phonopy_disp.yaml, taken as they are:
    the strain scales the crystal axes and leaves the fractional coordinates
    and the atom order alone. Only the lattice is rebuilt, by the relation
    Primitive is defined by, primitive_matrix.T . unitcell. Reading the atoms
    rather than searching for them again keeps one atom order across the whole
    grid, and keeps the cells independent of the symmetry tolerance.

    """
    primitive = phonon.primitive
    return PhonopyAtoms(
        cell=np.dot(np.array(phonon.primitive_matrix).T, np.array(unitcell.cell)),
        scaled_positions=primitive.scaled_positions,
        numbers=primitive.numbers,
        masses=primitive.masses,
        magnetic_moments=primitive.magnetic_moments,
    )


def main() -> None:
    """Run the phonopy-strain-cells command."""
    args = get_options()

    phonon = phonopy.load(args.filename, produce_fc=False, is_nac=False, log_level=0)
    cell = phonon.unitcell
    calculator = phonon.calculator or "vasp"
    length_unit = get_calculator_physical_units(calculator).length_unit

    try:
        dof = get_free_lattice_dof(cell, symprec=args.symprec)
    except ValueError as exc:
        sys.exit(f"Error: {exc}")

    provided = {
        label: (value[0], value[1])
        for label in ("a", "b", "c")
        if (value := getattr(args, label)) is not None
    }

    if not provided:
        _print_dof(dof, cell.volume, calculator, length_unit)
        return

    extra = [label for label in provided if label not in dof.labels]
    if extra:
        sys.exit(
            f"Error: {extra} are not free lattice parameters; "
            f"free DOF are {list(dof.labels)}."
        )
    missing = [label for label in dof.labels if label not in provided]
    if missing:
        sys.exit(f"Error: ranges are required for free DOF {missing}.")

    ranges = {label: provided[label] for label in dof.labels}

    if args.grid is None:
        sys.exit("Error: --grid is required to sample cells.")
    grid_counts = _resolve_grid_counts(args.grid, dof)
    unitcells = grid_strained_cells(cell, dof, ranges, num=grid_counts)

    cells = unitcells
    prefix = "unitcell"
    kind = "strained unit cell"

    # Same rule as the displaced supercells: three digits, widened to fit the
    # largest number.
    width = max(3, len(str(len(cells))))
    filenames = [f"{prefix}-{i + 1:0{width}d}" for i in range(len(cells))]
    for filename, structure in zip(filenames, cells, strict=True):
        write_crystal_structure(filename, structure, interface_mode=calculator)

    # The static single point may be run on either cell, so both are written
    # whenever the primitive matrix makes them different cells. The same test
    # as warn_if_primitive_matrix_auto_changed_cell, so a primitive cell taken
    # in an unusual setting counts even when it holds the same atoms.
    primitive_filenames: list[str] | None = None
    if not np.allclose(np.array(phonon.primitive_matrix), np.eye(3), atol=1e-5):
        primitive_filenames = [
            f"primcell-{i + 1:0{width}d}" for i in range(len(unitcells))
        ]
        for filename, unitcell in zip(primitive_filenames, unitcells, strict=True):
            write_crystal_structure(
                filename,
                _strained_primitive(phonon, unitcell),
                interface_mode=calculator,
            )

    grid_shape = [grid_counts[label] for label in dof.labels]

    manifest = build_strain_cells_manifest(
        phonopy_version=phonopy.__version__,
        calculator=calculator,
        length_unit=length_unit,
        source=args.filename,
        dof=dof,
        command_line=" ".join([os.path.basename(sys.argv[0]), *sys.argv[1:]]),
        ranges=ranges,
        grid_shape=grid_shape,
        symprec=args.symprec,
        prefix=prefix,
        kind=kind,
        unitcells=list(unitcells),
        filenames=filenames,
        primitive_filenames=primitive_filenames,
    )
    write_strain_cells_manifest(MANIFEST_FILENAME, manifest)

    print(
        f"Wrote {len(cells)} {kind}(s) as "
        f"{filenames[0]} .. {filenames[-1]} in {calculator} format."
    )
    if primitive_filenames is not None:
        print(
            f"Also wrote the primitive cell of each as "
            f"{primitive_filenames[0]} .. {primitive_filenames[-1]} "
            f"(primitive {len(phonon.primitive)} atoms, "
            f"unit cell {len(phonon.unitcell)} atoms). "
            f"The static single point may be run on either cell."
        )
    shape = " x ".join(str(grid_counts[label]) for label in dof.labels)
    print(f"Grid sampling: {shape} over ({', '.join(dof.labels)}).")
    print(f"Provenance written to {MANIFEST_FILENAME}")


if __name__ == "__main__":
    main()
