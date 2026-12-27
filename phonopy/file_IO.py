# SPDX-License-Identifier: BSD-3-Clause
"""File I/O related routines."""

from __future__ import annotations

import io
import os
import pathlib
import sys
import typing
import warnings
from collections.abc import Sequence
from types import ModuleType
from typing import Literal

import numpy as np
import yaml  # type: ignore[import-untyped]
from numpy.typing import NDArray

try:
    from yaml import CSafeLoader as Loader  # type: ignore[import-untyped]
except ImportError:
    from yaml import SafeLoader as Loader  # type: ignore[import-untyped]

from phonopy.cui.settings import fracval
from phonopy.exception import BORNFileParseError
from phonopy.harmonic.displacement import (
    DisplacementDataset,
    Type1DisplacementDataset,
    Type2DisplacementDataset,
)
from phonopy.structure.atoms import PhonopyAtoms
from phonopy.structure.dataset import get_displacements_and_forces
from phonopy.structure.symmetry import Symmetry, elaborate_borns_and_epsilon
from phonopy.utils import similarity_transformation

if typing.TYPE_CHECKING:
    from phonopy.harmonic.dynamical_matrix import NacParams


#
# FORCE_SETS
#
def write_FORCE_SETS(
    dataset: DisplacementDataset, filename: str | os.PathLike = "FORCE_SETS"
) -> None:
    """Write FORCE_SETS from dataset.

    See more detail in ``get_FORCE_SETS_lines``.

    """
    lines = get_FORCE_SETS_lines(dataset)
    with open(filename, "w") as w:
        w.write("\n".join(lines))
        w.write("\n")


def get_FORCE_SETS_lines(
    dataset: DisplacementDataset, forces: NDArray[np.double] | None = None
) -> list[str]:
    """Generate FORCE_SETS string.

    See the format of dataset in the docstring of
    Phonopy.dataset. Optionally, sets of forces of supercells
    can be given. In this case, these forces are unnecessary to be stored
    in the dataset.

    """
    if "first_atoms" in dataset:
        return _get_FORCE_SETS_lines_type1(dataset, forces=forces)
    elif "displacements" in dataset:
        if forces is not None:
            dataset["forces"] = forces
        return _get_FORCE_SETS_lines_type2(dataset)
    else:
        raise RuntimeError("Unknown dataset format.")


def _get_FORCE_SETS_lines_type1(
    dataset: Type1DisplacementDataset, forces: NDArray[np.double] | None = None
) -> list[str]:
    num_atom = dataset["natom"]
    displacements = dataset["first_atoms"]
    if forces is None:
        forces_list: list[NDArray] = [x["forces"] for x in dataset["first_atoms"]]
    else:
        forces_list = list(forces)

    # For mixed-species (site-mixture) supercells, per-disp forces carry
    # one row per expanded constituent, which exceeds the supercell site
    # count stored in ``natom``. Write the row count actually present in
    # the force block on line 1 (n_expanded) so the parser can detect
    # expanded mode by comparing it against the supercell size.
    header_atom_count = num_atom
    if forces_list:
        header_atom_count = max(num_atom, forces_list[0].shape[0])

    lines = []
    lines.append("%-5d" % header_atom_count)
    lines.append("%-5d" % len(displacements))
    for count, disp in enumerate(displacements):
        lines.append("")
        lines.append("%-5d" % (disp["number"] + 1))
        lines.append("%20.16f %20.16f %20.16f" % tuple(disp["displacement"]))
        for f in forces_list[count]:
            lines.append("%15.10f %15.10f %15.10f" % tuple(f))

    return lines


def _get_FORCE_SETS_lines_type2(dataset: Type2DisplacementDataset) -> list[str]:
    disps_shape = np.shape(dataset["displacements"])
    forces_shape = np.shape(dataset["forces"])
    if disps_shape != forces_shape:
        raise ValueError(
            f"Shape mismatch between displacements {disps_shape} and forces "
            f"{forces_shape} in type-2 dataset."
        )
    lines = []
    for displacements, forces in zip(
        dataset["displacements"], dataset["forces"], strict=True
    ):
        for d, f in zip(displacements, forces, strict=True):
            lines.append(("%15.8f" * 6) % (tuple(d) + tuple(f)))

    return lines


def parse_FORCE_SETS(
    filename: str | os.PathLike = "FORCE_SETS",
    *,
    natom: int | None = None,
    to_type2: bool | None = None,
) -> DisplacementDataset:
    """Parse FORCE_SETS from file.

    The type of FORCE_SETS is decided from its first line (see
    ``get_FORCE_SETS_type``).

    Parameters
    ----------
    filename : str or os.PathLike, optional
        FORCE_SETS file. Default is "FORCE_SETS".
    natom : int or None, optional
        Number of forces of each supercell calculated by the calculator.
        Default is None.

        For type-1 FORCE_SETS, ``natom`` is usually None, and the number of
        forces on its first line is used as ``"natom"`` of the dataset. When
        ``natom`` is given, it has to be the number on the first line.

        Type-2 FORCE_SETS has no number of forces, and ``natom`` is given to
        group its lines into the supercells. With the merge scheme of site
        mixture, it is the number of atoms of the unmerged supercell. With
        None, the lines are not grouped, and the displacements and the forces
        have the shape (number of lines, 3).
    to_type2 : bool, optional
        Deprecated. When True, type-1 FORCE_SETS is returned as a type-2
        dataset. Use ``phonopy.structure.dataset.get_displacements_and_forces``
        instead. Default is None, which is False.

    Returns
    -------
    dataset : DisplacementDataset
        Displacement dataset. See Phonopy.dataset.

    """
    # REMOVE-AT-V5
    if isinstance(filename, (int, np.integer)):
        warnings.warn(
            "The first argument of parse_FORCE_SETS is filename. Give natom as "
            "a keyword argument.",
            DeprecationWarning,
            stacklevel=2,
        )
        natom = int(filename)
        filename = "FORCE_SETS"
    with open(filename) as f:
        return _get_dataset(
            f,
            natom=natom,
            to_type2=_get_to_type2(to_type2, "parse_FORCE_SETS"),
        )


def get_FORCE_SETS_type(filename: str | os.PathLike = "FORCE_SETS") -> Literal[1, 2]:
    """Return type of FORCE_SETS, 1 or 2, from its first line.

    The first line of type-1 FORCE_SETS has the number of atoms, and each line
    of type-2 FORCE_SETS has a displacement and a force.

    """
    with open(filename) as f:
        return _get_dataset_type(_get_line_ignore_blank(f).split())


def parse_FORCE_SETS_from_strings(
    strings: str, *, natom: int | None = None, to_type2: bool | None = None
) -> DisplacementDataset:
    """Parse FORCE_SETS from strings.

    See ``parse_FORCE_SETS`` for the parameters.

    """
    return _get_dataset(
        io.StringIO(strings),
        natom=natom,
        to_type2=_get_to_type2(to_type2, "parse_FORCE_SETS_from_strings"),
    )


def _get_to_type2(to_type2: bool | None, func_name: str) -> bool:
    """Return to_type2, warning that the parameter is deprecated when given."""
    if to_type2 is None:
        return False
    # REMOVE-AT-V5
    warnings.warn(
        f"to_type2 of {func_name} is deprecated. Use "
        "phonopy.structure.dataset.get_displacements_and_forces instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    return to_type2


def _get_dataset(
    f: typing.TextIO, natom: int | None = None, to_type2: bool = False
) -> DisplacementDataset:
    first_line_ary = _get_line_ignore_blank(f).split()
    f.seek(0)
    if _get_dataset_type(first_line_ary) == 1:
        file_natom = int(first_line_ary[0])
        if natom is not None and file_natom != natom:
            raise RuntimeError(
                f"Number of atoms in FORCE_SETS ({file_natom}) is not {natom}."
            )
        dataset = _get_dataset_type1(f)

        if to_type2:
            disps, forces = get_displacements_and_forces(dataset)  # type: ignore[arg-type]
            return {"displacements": disps, "forces": forces}
        else:
            return dataset

    return get_dataset_type2(f, natom)


def _get_dataset_type(first_line_ary: list[str]) -> Literal[1, 2]:
    if len(first_line_ary) == 1:
        return 1
    if len(first_line_ary) == 6:
        return 2
    raise RuntimeError("Unknown dataset format.")


def _get_dataset_type1(f: typing.TextIO) -> Type1DisplacementDataset:
    set_of_forces = []
    num_atom = int(_get_line_ignore_blank(f))
    num_displacements = int(_get_line_ignore_blank(f))

    for _ in range(num_displacements):
        atom_number = int(_get_line_ignore_blank(f))
        disp_tokens = _get_line_ignore_blank(f).split()
        displacement = np.array([float(x) for x in disp_tokens])
        forces_rows: list[list[float]] = []
        for _ in range(num_atom):
            force_tokens = _get_line_ignore_blank(f).split()
            forces_rows.append([float(x) for x in force_tokens])
        forces_tmp = np.array(forces_rows, dtype="double")
        forces = {
            "number": atom_number - 1,
            "displacement": displacement,
            "forces": forces_tmp,
        }
        set_of_forces.append(forces)

    dataset = {"natom": num_atom, "first_atoms": set_of_forces}

    return dataset


def get_dataset_type2(
    f: typing.TextIO, natom: int | None = None
) -> Type2DisplacementDataset:
    """Parse type2 FORCE_SETS text and return dataset."""
    data = np.loadtxt(f, dtype="double")
    if data.shape[1] != 6 or (natom and data.shape[0] % natom != 0):
        msg = "Data shape of forces and displacements is incorrect."
        raise RuntimeError(msg)
    if natom:
        data = data.reshape(-1, natom, 6)
        displacements = data[:, :, :3]
        forces = data[:, :, 3:]
    else:
        displacements = data[:, :3]
        forces = data[:, 3:]
    dataset = {
        "displacements": np.array(displacements, dtype="double", order="C"),
        "forces": np.array(forces, dtype="double", order="C"),
    }
    return dataset


def _get_line_ignore_blank(f: typing.TextIO) -> str:
    line = f.readline().strip()
    if line == "":
        line = _get_line_ignore_blank(f)
    return line


def collect_forces(
    f: typing.TextIO,
    num_atom: int,
    hook: str,
    force_pos: Sequence[int],
    word: str | None = None,
) -> list[list[float]]:
    """General function to collect forces from lines of a text file.

    Parameters
    ----------
    f :
        Text file pointer such as that returned by ``open(filename)``.
    num_atom : int
        Number of atoms in cell. Quit parsing when number of forces reaches this
        number.
    hook : str
        When this word is found at a line, parsing will start from the next line.
    force_pos : list
        Positions of force values in `line.split()`.
    word : str, optional
        Lines containing this word is only parsed. Default is None.

    Example
    -------
    The following is the abinit output.

    ...
    cartesian forces (hartree/bohr) at end:
    1     -0.00093686935947    -0.00000000000000    -0.00000000000000
    2      0.00015427277409    -0.00000000000000    -0.00000000000000
    3     -0.00000200377550    -0.00000000000000    -0.00000000000000
    4      0.00000619017547    -0.00000000000000    -0.00000000000000
    ...

    hook = "cartesian forces (eV/Angstrom)"
    force_pos = [1, 2, 3]

    """
    for line in f:
        if hook in line:
            break

    forces = []
    for line in f:
        if line.strip() == "":
            continue
        if word is not None:
            if word not in line:
                continue

        elems = line.split()
        if len(elems) > force_pos[2]:
            try:
                forces.append([float(elems[i]) for i in force_pos])
            except ValueError:
                forces = []
                break
        else:
            return []

        if len(forces) == num_atom:
            break

    return forces


def iter_collect_forces(
    filename: str | os.PathLike,
    num_atom: int,
    hook: str,
    force_pos: Sequence[int],
    word: str | None = None,
    max_iter: int = 1000,
) -> list[list[float]]:
    """Repeat ``collect_forces`` to get the last set of forces in the file.

    Details of parameters are explained in ``collect_forces``.

    """
    with open(filename) as f:
        forces: list[list[float]] = []
        prev_forces: list[list[float]] = []

        for i in range(max_iter):  # noqa B007
            forces = collect_forces(f, num_atom, hook, force_pos, word=word)
            if not forces:
                forces = prev_forces[:]
                break
            else:
                prev_forces = forces[:]

        if i == max_iter - 1:
            sys.stderr.write("Reached to max number of iterations (%d).\n" % max_iter)

        return forces


#
# FORCE_CONSTANTS, force_constants.hdf5
#
def write_FORCE_CONSTANTS(
    force_constants: NDArray[np.double],
    filename: str | os.PathLike = "FORCE_CONSTANTS",
    p2s_map: NDArray[np.int64] | None = None,
) -> None:
    """Write force constants in text file format.

    Parameters
    ----------
    force_constants: ndarray
        Force constants
        shape=(n_satom,n_satom,3,3) or (n_patom,n_satom,3,3)
        dtype=double
    filename: str
        Filename to be saved
    p2s_map: ndarray
        Primitive atom indices in supercell index system
        dtype=int64

    """
    lines = get_FORCE_CONSTANTS_lines(force_constants, p2s_map=p2s_map)
    with open(filename, "w") as w:
        w.write("\n".join(lines))


def get_FORCE_CONSTANTS_lines(
    force_constants: NDArray[np.double], p2s_map: NDArray[np.int64] | None = None
) -> list[str]:
    """Return text in FORCE_CONSTANTS format.

    See also ``write_FORCE_CONSTANTS``.

    """
    if p2s_map is not None and len(p2s_map) == force_constants.shape[0]:
        indices = p2s_map
    else:
        indices = np.arange(force_constants.shape[0], dtype="int64")

    lines = []
    fc_shape = force_constants.shape
    lines.append("%4d %4d" % fc_shape[:2])
    for i, s_i in enumerate(indices):
        for j in range(fc_shape[1]):
            lines.append("%d %d" % (s_i + 1, j + 1))
            for vec in force_constants[i][j]:
                lines.append(("%22.15f" * 3) % tuple(vec))

    return lines


def write_force_constants_to_hdf5(
    force_constants: NDArray[np.double],
    filename: str = "force_constants.hdf5",
    p2s_map: NDArray[np.int64] | None = None,
    physical_unit: str | None = None,
    compression: Literal["gzip", "lzf"] | int | None = None,
) -> None:
    """Write force constants in hdf5 format.

    Parameters
    ----------
    force_constants: ndarray
        Force constants
        shape=(n_satom,n_satom,3,3) or (n_patom,n_satom,3,3)
        dtype=double
    filename: str
        Filename to be saved
    p2s_map: ndarray
        Primitive atom indices in supercell index system
        shape=(n_patom,)
        dtype=int64
    physical_unit : str, optional
        Physical unit used for force constants. Default is None.
    compression : str or int, optional
        h5py's lossless compression filters (e.g., "gzip", "lzf").
        See the detail at docstring of h5py.Group.create_dataset. Default is
        None.

    """
    try:
        import h5py  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ModuleNotFoundError("You need to install python-h5py.") from exc

    with h5py.File(filename, "w") as w:
        w.create_dataset(
            "force_constants", data=force_constants, compression=compression
        )
        if p2s_map is not None:
            w.create_dataset("p2s_map", data=p2s_map)
        if physical_unit is not None:
            w.create_dataset("physical_unit", data=[physical_unit])


def parse_FORCE_CONSTANTS(
    filename: str | os.PathLike = "FORCE_CONSTANTS", p2s_map: NDArray | None = None
) -> NDArray:
    """Parse FORCE_CONSTANTS.

    Parameters
    ----------
    filename : str, optional
        Filename.
    p2s_map : ndarray, optional
        Primitive.p2s_map. Supplied, this is used to check file format consistency.

    """
    with open(filename) as fcfile:
        idx1 = []

        line = fcfile.readline()
        idx = [int(x) for x in line.split()]
        if len(idx) == 1:
            idx = [idx[0], idx[0]]
        force_constants = np.zeros((idx[0], idx[1], 3, 3), dtype="double")
        for i in range(idx[0]):
            for j in range(idx[1]):
                s_i = int(fcfile.readline().split()[0]) - 1
                if s_i not in idx1:
                    idx1.append(s_i)
                tensor = []
                for _ in range(3):
                    tensor.append([float(x) for x in fcfile.readline().split()])
                force_constants[i, j] = tensor

        check_force_constants_indices(
            tuple(idx), np.array(idx1, dtype="int64"), p2s_map, filename
        )

        return force_constants


def read_force_constants_hdf5(
    filename: str | os.PathLike = "force_constants.hdf5",
    p2s_map: NDArray | None = None,
    return_physical_unit: bool = False,
) -> NDArray | tuple[NDArray, str | None]:
    """Parse force_constants.hdf5.

    Parameters
    ----------
    filename : str, optional
        Filename.
    p2s_map : ndarray, optional
        Primitive.p2s_map. Supplied, this is used to check file format consistency.
    return_physical_unit : bool, optional
        When True and physical_unit is in file, physical unit is returned.
        Default is False.

    """
    try:
        import h5py  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ModuleNotFoundError("You need to install python-h5py.") from exc

    with h5py.File(filename, "r") as f:
        if "fc2" in f:
            key = "fc2"
        elif "force_constants" in f:
            key = "force_constants"
        else:
            raise RuntimeError("%s doesn't contain necessary information" % filename)

        fc = f[key][:]
        if "p2s_map" in f:
            p2s_map_in_file = f["p2s_map"][:]
            check_force_constants_indices(
                fc.shape[:2], p2s_map_in_file, p2s_map, filename
            )

        if return_physical_unit:
            if "physical_unit" in f:
                physical_unit = f["physical_unit"][0].decode("utf-8")
            else:
                physical_unit = None
            return fc, physical_unit
        else:
            return fc


def check_force_constants_indices(
    shape: tuple[int, ...],
    indices: NDArray[np.int64],
    p2s_map: NDArray[np.int64] | None,
    filename: str | os.PathLike,
) -> None:
    """Check consistency of force constants data type."""
    if shape[0] != shape[1] and p2s_map is not None:
        if len(p2s_map) != len(indices) or (p2s_map != indices).any():
            lines = [
                f"{filename} file is inconsistent with the calculation setting. "
                "PRIMITIVE_AXIS may not be set correctly.",
                "p2s_map in primitive != p2s_map in file",
                f"{p2s_map} != {indices}",
            ]
            raise RuntimeError("\n".join(lines))


def parse_disp_yaml(
    filename: str | os.PathLike = "disp.yaml", return_cell: bool = False
) -> dict | tuple[dict, PhonopyAtoms]:
    """Read disp.yaml or phonopy_disp.yaml.

    This method was originally made for parsing disp.yaml. Later this
    started to work for phonopy_disp.yaml, too. But now this method is not
    allowed to read phonopy_disp.yaml because of existence of PhonopyYaml
    class.

    """
    with open(filename) as f:
        new_dataset = {}
        dataset = yaml.load(f, Loader=Loader)
        if "phonopy" in dataset and "calculator" in dataset["phonopy"]:
            new_dataset["calculator"] = dataset["phonopy"]["calculator"]
        if "natom" in dataset:
            natom = dataset["natom"]
        elif "supercell" and "points" in dataset["supercell"]:
            natom = len(dataset["supercell"]["points"])
        else:
            raise RuntimeError("%s doesn't contain necessary information.")
        new_dataset["natom"] = natom
        new_first_atoms = []

        try:
            displacements = dataset["displacements"]
        except KeyError:
            raise

        if isinstance(displacements[0], dict):
            for first_atoms in displacements:
                first_atoms["atom"] -= 1
                atom1 = first_atoms["atom"]
                disp1 = first_atoms["displacement"]
                new_first_atoms.append({"number": atom1, "displacement": disp1})
            new_dataset["first_atoms"] = new_first_atoms

        if return_cell:
            cell = get_cell_from_disp_yaml(dataset)
            return new_dataset, cell
        else:
            return new_dataset


def write_disp_yaml_from_dataset(
    dataset: dict, supercell: PhonopyAtoms, filename: str | os.PathLike = "disp.yaml"
) -> None:
    """Write disp.yaml from dataset.

    This function is obsolete, because disp.yaml is obsolete.

    """
    displacements = [
        (d["number"],) + tuple(d["displacement"]) for d in dataset["first_atoms"]
    ]
    write_disp_yaml(displacements, supercell, filename=filename)


def write_disp_yaml(
    displacements: list,
    supercell: PhonopyAtoms,
    filename: str | os.PathLike = "disp.yaml",
) -> None:
    """Write disp.yaml from displacements.

    This function is obsolete, because disp.yaml is obsolete.

    """
    lines = []
    lines.append("natom: %4d" % len(supercell))
    lines += _get_disp_yaml_lines(displacements)
    lines.append(str(supercell))

    with open(filename, "w") as w:
        w.write("\n".join(lines))


def _get_disp_yaml_lines(displacements: list) -> list[str]:
    lines = []
    lines.append("displacements:")
    for _, disp in enumerate(displacements):
        lines.append("- atom: %4d" % (disp[0] + 1))
        lines.append("  displacement:")
        lines.append(f"    [ {disp[1]:z20.16f},{disp[2]:z20.16f},{disp[3]:z20.16f} ]")
    return lines


#
# DISP (old phonopy displacement format)
#
def parse_DISP(filename: str | os.PathLike = "DISP") -> list[list[float]]:
    """Parse DISP file.

    This function is obsolete, because DISP is obsolete.

    """
    with open(filename) as disp:
        displacements = []
        for line in disp:
            if line.strip() != "":
                a = line.split()
                displacements.append(
                    [int(a[0]) - 1, float(a[1]), float(a[2]), float(a[3])]
                )
        return displacements


#
# Parse supercell in disp.yaml
#
def get_cell_from_disp_yaml(dataset: dict) -> PhonopyAtoms:
    """Read cell from disp.yaml like file."""
    if "lattice" in dataset:
        lattice = dataset["lattice"]
        if "points" in dataset:
            data_key = "points"
            pos_key = "coordinates"
        elif "atoms" in dataset:
            data_key = "atoms"
            pos_key = "position"
        else:
            data_key = None
            pos_key = None

        try:
            positions = [x[pos_key] for x in dataset[data_key]]
        except KeyError as exc:
            msg = (
                '"disp.yaml" format is too old. '
                'Please re-create it as "phonopy_disp.yaml" to contain '
                "supercell crystal structure information."
            )
            raise RuntimeError(msg) from exc
        symbols = [x["symbol"] for x in dataset[data_key]]
        cell = PhonopyAtoms(cell=lattice, scaled_positions=positions, symbols=symbols)
        return cell
    else:
        return get_cell_from_disp_yaml(dataset["supercell"])


#
# QPOINTS
#
def parse_QPOINTS(filename: str | os.PathLike = "QPOINTS") -> NDArray[np.double]:
    """Read QPOINTS file."""
    with open(filename) as f:
        num_qpoints = int(f.readline().strip())
        qpoints = []
        for _ in range(num_qpoints):
            qpoints.append([fracval(x) for x in f.readline().strip().split()])
        return np.array(qpoints)


#
# BORN
#
def write_BORN(
    primitive: PhonopyAtoms,
    borns: NDArray[np.double],
    epsilon: NDArray[np.double],
    filename: str | os.PathLike = "BORN",
) -> None:
    """Write BORN from NAC parameters."""
    lines = get_BORN_lines(primitive, borns, epsilon)
    with open(filename, "w") as w:
        w.write("\n".join(lines))


def get_BORN_lines(
    unitcell: PhonopyAtoms,
    borns: NDArray[np.double],
    epsilon: NDArray[np.double],
    factor: float | None = None,
    primitive_matrix: NDArray[np.double] | None = None,
    supercell_matrix: NDArray[np.int64] | None = None,
    symprec: float = 1e-5,
) -> list[str]:
    """Generate text of BORN file."""
    borns, epsilon, atom_indices = elaborate_borns_and_epsilon(
        unitcell,
        borns,
        epsilon,
        symmetrize_tensors=True,
        primitive_matrix=primitive_matrix,
        supercell_matrix=supercell_matrix,
        symprec=symprec,
    )

    text = "# epsilon and Z* of atoms "
    text += " ".join(["%d" % n for n in atom_indices + 1])
    lines = [
        text,
    ]
    lines.append(("%13.8f " * 9) % tuple(epsilon.flatten()))
    for z in borns:
        lines.append(("%13.8f " * 9) % tuple(z.flatten()))
    return lines


def parse_BORN(
    primitive: PhonopyAtoms,
    symprec: float = 1e-5,
    is_symmetry: bool = True,
    filename: str | os.PathLike = "BORN",
    lang: Literal["C", "Rust"] = "Rust",
) -> NacParams:
    """Parse BORN file.

    Parameters
    ----------
    primitive : PhonopyAtoms
        Primitive cell.
    symprec : float, optional
        Symmetry tolerance. Default is 1e-5.
    is_symmetry : bool, optional
        When True, parse values are symmetrized. Default is True.
    filename : str, optional
        Filename.
    lang : Literal["C", "Rust"], optional
        Backend used by the internal ``Symmetry`` construction
        (atomic-permutation matcher). Default is "C".

    """
    with open(filename) as f:
        return _parse_BORN_from_file_object(
            f, primitive, symprec, is_symmetry, lang=lang
        )


def parse_BORN_from_strings(
    strings: str,
    primitive: PhonopyAtoms,
    symprec: float = 1e-5,
    is_symmetry: bool = True,
    lang: Literal["C", "Rust"] = "Rust",
) -> NacParams:
    """Parse BORN file text.

    See `parse_BORN` for parameters.

    """
    f = io.StringIO(strings)
    return _parse_BORN_from_file_object(f, primitive, symprec, is_symmetry, lang=lang)


def _parse_BORN_from_file_object(
    f: typing.TextIO,
    primitive: PhonopyAtoms,
    symprec: float,
    is_symmetry: bool,
    lang: Literal["C", "Rust"] = "Rust",
) -> NacParams:
    symmetry = Symmetry(primitive, symprec=symprec, is_symmetry=is_symmetry, lang=lang)
    return get_born_parameters(f, primitive, symmetry)


def get_born_parameters(
    f: typing.TextIO, primitive: PhonopyAtoms, prim_symmetry: Symmetry
) -> NacParams:
    """Parse BORN file text.

    The file has Born effective charges of all atoms in the primitive cell or
    only those of the symmetry-independent atoms. The two are distinguished by
    the number of atoms in the file. The former are used as they are written.
    From the latter, those of the other atoms are made by the symmetry of the
    primitive cell.

    Parameters
    ----------
    f :
        File pointer of BORN file.
    primitive : Primitive
        Primitive cell.
    prim_symmetry : Symmetry
        Symmetry of primitive cell.

    """
    line_arr = f.readline().split()
    if len(line_arr) < 1:
        msg = "BORN file format of line 1 is incorrect"
        raise BORNFileParseError(msg)

    factor = None
    G_cutoff = None
    Lambda = None

    if len(line_arr) > 0:
        try:
            factor = float(line_arr[0])
        except (ValueError, TypeError):
            factor = None
    if len(line_arr) > 1:
        try:
            G_cutoff = float(line_arr[1])
        except (ValueError, TypeError):
            G_cutoff = None
    if len(line_arr) > 2:
        try:
            Lambda = float(line_arr[2])
        except (ValueError, TypeError):
            Lambda = None

    # Read dielectric constant
    line = f.readline().split()
    if not len(line) == 9:
        raise BORNFileParseError("BORN file format of line 2 is incorrect")
    dielectric = np.reshape([float(x) for x in line], (3, 3))

    # Read Born effective charges
    tensors = []
    while line := f.readline().split():
        if not len(line) == 9:
            raise BORNFileParseError(
                "BORN file format of line %d is incorrect" % (len(tensors) + 3)
            )
        tensors.append(np.reshape([float(x) for x in line], (3, 3)))

    independent_atoms = prim_symmetry.get_independent_atoms()
    borns = np.zeros((len(primitive), 3, 3), dtype="double", order="C")
    if len(tensors) == len(primitive):
        borns[:] = tensors
    elif len(tensors) == len(independent_atoms):
        borns[independent_atoms] = tensors
        _expand_borns(borns, primitive, prim_symmetry)
    else:
        raise BORNFileParseError(
            f"BORN file has Born effective charges of {len(tensors)} atoms. It has "
            f"to have those of all {len(primitive)} atoms in the primitive cell or "
            f"those of the {len(independent_atoms)} symmetry-independent atoms."
        )

    non_anal: NacParams = {
        "born": borns,
        "dielectric": dielectric,
    }
    if factor is not None:
        non_anal["factor"] = factor
    if G_cutoff is not None:
        non_anal["G_cutoff"] = G_cutoff
    if Lambda is not None:
        non_anal["Lambda"] = Lambda

    return non_anal


def _expand_borns(
    borns: NDArray[np.double], primitive: PhonopyAtoms, prim_symmetry: Symmetry
) -> None:
    # Expand Born effective charges to all atoms in the primitive cell
    rotations = prim_symmetry.symmetry_operations["rotations"]
    map_operations = prim_symmetry.get_map_operations()
    map_atoms = prim_symmetry.get_map_atoms()

    for i in range(len(primitive)):
        # R_cart = L R L^-1
        rot_cartesian = similarity_transformation(
            primitive.cell.T, rotations[map_operations[i]]
        )
        # R_cart^T B R_cart^-T (inverse rotation is required to transform)
        borns[i] = similarity_transformation(rot_cartesian.T, borns[map_atoms[i]])


#
# phonopy.yaml
#
def is_file_phonopy_yaml(
    filename: str | os.PathLike,
    keyword: str | None = None,
    yaml_dict_keys: Sequence[str] | None = None,
) -> bool:
    """Check whether the file is phonopy.yaml like file or not.

    Parameters
    ----------
    filename : str
        Filename.
    keyword : str, optional
        Deprecated and ignored. DeprecationWarning is issued when it is given.
        Use yaml_dict_keys instead. Default is None.
    yaml_dict_keys : list-like, optional
        List of necessary keys in the yaml file. Default is None, which means
        ("supercell_matrix", "unit_cell").

    """
    # REMOVE-AT-V5
    if keyword is not None:
        warnings.warn(
            "keyword of is_file_phonopy_yaml is deprecated and ignored. "
            "Use yaml_dict_keys instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    def keys_exist(yaml_data: dict, keys: Sequence[str]) -> bool:
        for key in keys:
            if key not in yaml_data:
                return False
        return True

    myio = get_io_module_to_decompress(filename)
    with myio.open(filename, "rb") as f:
        try:
            data = yaml.load(f, Loader=Loader)
            if not isinstance(data, dict):
                return False
            keys: Sequence[str] = (
                yaml_dict_keys
                if yaml_dict_keys is not None
                else ("supercell_matrix", "unit_cell")
            )
            return keys_exist(data, keys)
        except yaml.YAMLError:
            return False


#
# e-v.dat, thermal_properties.yaml
#
def read_thermal_properties_yaml(
    filenames,
) -> tuple[NDArray, NDArray, NDArray, NDArray, list, list]:
    """Read thermal_properties.yaml."""
    thermal_properties = []
    num_modes = []
    num_integrated_modes = []
    for filename in filenames:
        myio = get_io_module_to_decompress(filename)
        with myio.open(filename, "rb") as f:
            tp_yaml = yaml.load(f, Loader=Loader)
            thermal_properties.append(tp_yaml["thermal_properties"])
            if "num_modes" in tp_yaml and "num_integrated_modes" in tp_yaml:
                num_modes.append(tp_yaml["num_modes"])
                num_integrated_modes.append(tp_yaml["num_integrated_modes"])

    temperatures_list = [v["temperature"] for v in thermal_properties[0]]
    temp: list[list[float]] = []
    cv_list: list[list[float]] = []
    entropy_list: list[list[float]] = []
    fe_phonon_list: list[list[float]] = []
    for _, tp in enumerate(thermal_properties):
        temp.append([v["temperature"] for v in tp])
        if not np.allclose(temperatures_list, temp):
            msg = [
                "",
            ]
            msg.append("Check your input files")
            msg.append("Disagreement of temperature range or step")
            for t, fname in zip(temp, filenames, strict=True):
                msg.append(
                    "%s: Range [ %d, %d ], Step %f"
                    % (fname, int(t[0]), int(t[-1]), t[1] - t[0])
                )
            msg.append("")
            msg.append("Stop phonopy-qha")
            raise RuntimeError(msg)
        cv_list.append([v["heat_capacity"] for v in tp])
        entropy_list.append([v["entropy"] for v in tp])
        fe_phonon_list.append([v["free_energy"] for v in tp])

    # shape=(temperatures, volumes)
    cv = np.array(cv_list).T
    entropy = np.array(entropy_list).T
    fe_phonon = np.array(fe_phonon_list).T
    temperatures = np.array(temperatures_list)

    return temperatures, cv, entropy, fe_phonon, num_modes, num_integrated_modes


def read_v_e(
    filename: str | os.PathLike,
) -> tuple[NDArray[np.double], NDArray[np.double]]:
    """Read v-e.dat file."""
    data = _parse_QHA_data(filename)
    if data.shape[1] != 2:
        msg = "File format of %s is incorrect for reading e-v data." % filename
        raise RuntimeError(msg)
    volumes, electronic_energies = data.T
    return volumes, electronic_energies


def read_efe(
    filename: str | os.PathLike,
) -> tuple[NDArray[np.double], NDArray[np.double]]:
    """Read fe-v.dat (efe) file."""
    data = _parse_QHA_data(filename)
    temperatures = data[:, 0]
    free_energies = data[:, 1:]
    return temperatures, free_energies


def _parse_QHA_data(filename: str | os.PathLike) -> NDArray[np.double]:
    data = []
    with open(filename) as f:
        for line in f:
            if line.strip() == "" or line.strip()[0] == "#":
                continue
            if "#" in line:
                data.append([float(x) for x in line.split("#")[0].split()])
            else:
                data.append([float(x) for x in line.split()])
        return np.array(data)


def get_io_module_to_decompress(filename: str | os.PathLike) -> ModuleType:
    """Return io-module to decompress file.

    Filename extensions of lzma, xz, gzip, bz2 are supported.

    It is supported to use it like `returned_module.open(filename)`.

    """
    ext = pathlib.Path(filename).suffix
    if ext == ".xz" or ext == ".lzma":
        import lzma

        return lzma
    elif ext == ".gz":
        import gzip

        return gzip
    elif ext == ".bz2":
        import bz2

        return bz2
    else:
        import io

        return io


def get_supported_file_extensions_for_compression() -> tuple[str, ...]:
    """Return file extensions for compression.

    This function must be coupled with `get_io_module_to_decompress`.

    """
    return "", ".xz", ".lzma", ".gz", ".bz2"
