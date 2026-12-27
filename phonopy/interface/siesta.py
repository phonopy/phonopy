# SPDX-License-Identifier: BSD-3-Clause
"""SIESTA calculator interface."""

# Copyright (C) 2015 Henrique Pereira Coutada Miranda

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from phonopy.file_IO import iter_collect_forces
from phonopy.interface.vasp import check_forces, get_drift_forces
from phonopy.physical_units import get_physical_units
from phonopy.structure.atoms import PhonopyAtoms


def parse_set_of_forces(
    num_atoms: int,
    forces_filenames: Sequence[str | os.PathLike],
    verbose: bool = True,
) -> list[NDArray[np.double]]:
    """Parse forces from output files."""
    hook = ""  # Just for skipping the first line
    is_parsed = True
    force_sets = []
    for i, filename in enumerate(forces_filenames):
        if verbose:
            sys.stdout.write("%d. " % (i + 1))
        siesta_forces = iter_collect_forces(
            filename, num_atoms, hook, [1, 2, 3], word=""
        )
        if check_forces(siesta_forces, num_atoms, filename, verbose=verbose):
            drift_force = get_drift_forces(
                siesta_forces, filename=filename, verbose=verbose
            )
            force_sets.append(np.array(siesta_forces) - drift_force)
        else:
            is_parsed = False

    if is_parsed:
        return force_sets
    else:
        return []


def read_siesta(filename: str | os.PathLike) -> PhonopyAtoms:
    """Read crystal structure."""
    siesta_in = SiestaIn(open(filename).read())
    numbers = siesta_in._tags["atomicnumbers"]
    alat = siesta_in._tags["latticeconstant"]
    lattice = siesta_in._tags["latticevectors"]
    positions = siesta_in._tags["atomiccoordinates"]
    cell = PhonopyAtoms(numbers=numbers, cell=lattice, scaled_positions=positions)

    coordformat = siesta_in._tags["atomiccoordinatesformat"]
    if coordformat == "fractional" or coordformat == "scaledbylatticevectors":
        cell.scaled_positions = positions
    elif coordformat == "scaledcartesian":
        cell.positions = np.array(positions) * alat
    elif coordformat == "notscaledcartesianang" or coordformat == "ang":
        cell.positions = np.array(positions) / get_physical_units().Bohr
    elif coordformat == "notscaledcartesianbohr" or coordformat == "bohr":
        cell.positions = np.array(positions)
    else:
        print(
            "The format %s for the AtomicCoordinatesFormat is not "
            "implemented." % coordformat
        )
        sys.exit(1)

    return cell


def write_siesta(filename: str | os.PathLike, cell: PhonopyAtoms) -> None:
    """Write cell to file."""
    with open(filename, "w") as w:
        w.write(get_siesta_structure(cell))


def write_supercells_with_displacements(
    supercell: PhonopyAtoms,
    cells_with_displacements: Sequence[PhonopyAtoms],
    ids: NDArray[np.int64] | Sequence[int],
    pre_filename: str | os.PathLike = "supercell",
    width: int = 3,
) -> None:
    """Write supercells with displacements to files."""
    write_siesta("%s.fdf" % pre_filename, supercell)
    for i, cell in zip(ids, cells_with_displacements, strict=True):
        filename = "{pre_filename}-{0:0{width}}.fdf".format(
            i, pre_filename=pre_filename, width=width
        )
        write_siesta(filename, cell)


def get_siesta_structure(cell: PhonopyAtoms) -> str:
    """Return SIESTA structure in text."""
    lattice = cell.cell
    positions = cell.scaled_positions
    chemical_symbols = cell.symbols
    nums = cell.numbers

    lines = ""

    species = {}  # {symbol: num} in first-occurrence order
    for symbol, num in zip(chemical_symbols, nums, strict=True):
        if symbol not in species:
            species[symbol] = num

    lines += "NumberOfSpecies %d\n" % len(species)
    lines += "%block ChemicalSpeciesLabel\n"
    atypes = {}
    for i, (symbol, num) in enumerate(species.items(), start=1):
        atypes[symbol] = i
        lines += "%4d %4d %s\n" % (i, num, symbol)
    lines += "%endblock ChemicalSpeciesLabel\n\n"

    lines += "%block LatticeVectors\n"
    lines += ((" %21.16f" * 3 + "\n") * 3) % tuple(lattice.ravel())
    lines += "%endblock LatticeVectors\n\n"

    lines += "AtomicCoordinatesFormat  Fractional\n\n"

    lines += "LatticeConstant 1.0 Bohr\n\n"

    lines += "%block AtomicCoordinatesAndAtomicSpecies\n"
    for pos, i in zip(positions, chemical_symbols, strict=True):  # type: ignore[assignment]
        lines += ("%21.16lf" * 3 + " %d\n") % tuple(pos.tolist() + [atypes[i]])  # type: ignore[index]
    lines += "%endblock AtomicCoordinatesAndAtomicSpecies\n"

    return lines


class SiestaIn:
    """Class to create SIESTA input file."""

    _num_regex: str = r"([+-]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"

    def __init__(self, lines: str) -> None:
        """Init method."""
        self._tags: dict[str, Any] = {
            "latticeconstant": 1.0,
            "latticeconstantunit": None,
            "chemicalspecieslabel": None,
            "atomiccoordinatesformat": None,
            "atomicnumbers": None,
            "atomicspecies": None,
            "atomiccoordinates": None,
            "latticevectors": None,
        }
        self._collect(lines)

    def _collect(self, lines: str) -> None:
        """Collect values.

        This routine reads the following from the Siesta file:
        - atomic positions
        - cell_parameters
        - atomic_species

        A tag, its value, and its unit are searched for in one line, so that a
        tag is not taken as the unit of the value in the preceding line.

        """
        for tag, value, unit in re.findall(
            r"([\.A-Za-z]+)[ \t]+%s(?:[ \t]+([A-Za-z]+))?" % self._num_regex, lines
        ):
            tag = tag.lower()
            unit = unit.lower()
            if tag == "latticeconstant":
                self._tags["latticeconstantunit"] = unit.capitalize()
                if unit == "ang":
                    self._tags[tag] = float(value) / get_physical_units().Bohr
                elif unit == "bohr":
                    self._tags[tag] = float(value)
                else:
                    raise ValueError(f"Unknown LatticeConstant unit: {unit}")

        for tag, value in re.findall(r"([\.A-Za-z]+)[ \t]+([a-zA-Z]+)", lines):
            tag = tag.replace("_", "").lower()
            if tag == "atomiccoordinatesformat":
                self._tags[tag] = value.strip().lower()

        # check if the necessary tags are present
        self._check_present("atomiccoordinatesformat")
        acell = self._tags["latticeconstant"]

        # capture the blocks
        blocks = re.findall(
            r"%block\s+([A-Za-z_]+)\s*\n((?:.+\n)+?(?=(?:\s+)?%endblock))",
            lines,
            re.MULTILINE,
        )
        for tag, block in blocks:
            tag = tag.replace("_", "").lower()
            if tag == "chemicalspecieslabel":
                block_array = block.split("\n")[:-1]
                self._tags["atomicnumbers"] = dict(
                    [map(int, species.split()[:2]) for species in block_array]  # type: ignore[misc]
                )
                self._tags[tag] = dict(
                    [
                        (lambda x: (x[2], int(x[0])))(species.split())
                        for species in block_array
                    ]
                )
            elif tag == "latticevectors":
                self._tags[tag] = [
                    [float(v) * acell for v in vector.split()]
                    for vector in block.split("\n")[:3]
                ]
            elif tag == "atomiccoordinatesandatomicspecies":
                block_array = block.split("\n")[:-1]
                self._tags["atomiccoordinates"] = [
                    [float(x) for x in atom.split()[:3]] for atom in block_array
                ]
                self._tags["atomicspecies"] = [
                    int(atom.split()[3]) for atom in block_array
                ]

        # check if the block are present
        self._check_present("atomicspecies")
        self._check_present("atomiccoordinates")
        self._check_present("latticevectors")
        self._check_present("chemicalspecieslabel")

        # translate the atomicspecies to atomic numbers
        self._tags["atomicnumbers"] = [
            self._tags["atomicnumbers"][atype] for atype in self._tags["atomicspecies"]
        ]

    def _check_present(self, tag: str) -> None:
        if not self._tags[tag]:
            print("%s not present" % tag)
            sys.exit(1)

    def __str__(self) -> str:
        """Return tags."""
        return self._tags  # type: ignore[return-value]


if __name__ == "__main__":
    from phonopy.structure.symmetry import Symmetry

    cell = read_siesta(sys.argv[1])
    symmetry = Symmetry(cell)
    print("# %s" % symmetry.get_international_table())
    print(get_siesta_structure(cell))
