# SPDX-License-Identifier: BSD-3-Clause
"""phonopy.yaml reader and writer."""

from __future__ import annotations

import dataclasses
import io
import os
import typing
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import yaml
from numpy.typing import NDArray

from phonopy.structure.cells import Primitive, Supercell, merge_weighted_species
from phonopy.structure.symmetry import Symmetry

try:
    from yaml import CSafeLoader as Loader
except ImportError:
    from yaml import SafeLoader as Loader

from spglib import SpglibDataset, SpglibMagneticDataset

from phonopy.file_IO import get_io_module_to_decompress
from phonopy.harmonic.displacement import (
    DisplacementDataset,
    Type1DisplacementDataset,
    Type2DisplacementDataset,
)
from phonopy.physical_units import (
    CalculatorPhysicalUnits,
    get_calculator_physical_units,
)
from phonopy.structure.atoms import CellDict, PhonopyAtoms, parse_cell_dict
from phonopy.structure.dataset import forces_in_dataset

if TYPE_CHECKING:
    from phonopy.harmonic.dynamical_matrix import NacParams


@dataclasses.dataclass
class PhonopyYamlData:
    """PhonopyYaml data structure."""

    configuration: dict | None = None
    calculator: str | None = None
    site_mixture_scheme: Literal["merge", "split"] | None = None
    physical_units: CalculatorPhysicalUnits | None = None
    unitcell: PhonopyAtoms | None = None
    primitive: Primitive | PhonopyAtoms | None = None
    supercell: Supercell | PhonopyAtoms | None = None
    dataset: DisplacementDataset | None = None
    supercell_matrix: NDArray[np.int64] | None = None
    primitive_matrix: NDArray[np.double] | None = None
    nac_params: NacParams | None = None
    force_constants: NDArray[np.double] | None = None
    symmetry: Symmetry | None = None  # symmetry of supercell
    frequency_unit_conversion_factor: float | None = None
    version: str | None = None
    command_name: str = "phonopy"


class PhonopyYamlLoaderBase(ABC):
    """Base class of PhonopyYaml loader."""

    def __init__(
        self,
        yaml_data: dict,
        configuration: dict | None = None,
        calculator: str | None = None,
        physical_units: CalculatorPhysicalUnits | None = None,
    ):
        """Init method.

        Parameters
        ----------
        yaml_data : dict
            Data in dict, which is normally obtained parsing ``phonopy.yaml``
            like file using pyyaml.
        configuration : dict, optional
            Phonopy calculation configuration. Default is None.
        calculator : str, optional
            Force calculator. Default is None.
        physical_units : dict, optional
            Physical units used for the phonopy calculation.

        """
        self._yaml = yaml_data
        self._data = PhonopyYamlData(
            configuration=configuration,
            calculator=calculator,
            physical_units=_as_physical_units(physical_units),
        )

    @property
    def data(self) -> PhonopyYamlData:
        """Return PhonopyYamlData instance."""
        return self._data

    def parse(self) -> PhonopyYamlLoaderBase:
        """Parse raw yaml data."""
        self._parse_command_header()
        self._parse_calculator()
        self._parse_site_mixture_scheme()
        self._parse_physical_units()
        self._parse_transformation_matrices()
        self._parse_all_cells()
        self._parse_force_constants()
        self._parse_dataset()
        self._parse_nac()
        return self

    def _parse_command_header(self) -> None:
        if self._data.command_name in self._yaml:
            if self._data.command_name in self._yaml:
                header = self._yaml[self._data.command_name]
                if "version" in header:
                    self._data.version = header["version"]

    def _parse_physical_units(self) -> None:
        if "physical_unit" in self._yaml:
            physical_units = {}
            for key, val in self._yaml["physical_unit"].items():
                if key == "atomic_mass":
                    continue
                if key in ["length", "force", "force_constants"]:
                    physical_units[key + "_unit"] = val
                else:
                    physical_units[key] = val

            calc_units = get_calculator_physical_units(self._data.calculator)
            for key, val in physical_units.items():
                if getattr(calc_units, key, None) != val:
                    msg = [
                        "physical_unit in YAML conflicts with calculator settings.",
                        "YAML: %s = %s" % (key, val),
                        "Calculator: %s = %s" % (key, getattr(calc_units, key, None)),
                    ]
                    raise ValueError("\n".join(msg))
            self._data.physical_units = calc_units

    def _parse_transformation_matrices(self) -> None:
        if "supercell_matrix" in self._yaml:
            self._data.supercell_matrix = np.array(
                self._yaml["supercell_matrix"], dtype="int64", order="C"
            )
        if "primitive_matrix" in self._yaml:
            self._data.primitive_matrix = np.array(
                self._yaml["primitive_matrix"], dtype="double", order="C"
            )

    def _parse_all_cells(self) -> None:
        if "unit_cell" in self._yaml:
            self._data.unitcell = self._parse_cell(
                cast(CellDict, self._yaml["unit_cell"])
            )
        if "primitive_cell" in self._yaml:
            self._data.primitive = self._parse_cell(
                cast(CellDict, self._yaml["primitive_cell"])
            )
        if "supercell" in self._yaml:
            self._data.supercell = self._parse_cell(
                cast(CellDict, self._yaml["supercell"])
            )
        if self._data.unitcell is None:
            if "lattice" in self._yaml and (
                "points" in self._yaml or "atoms" in self._yaml
            ):
                self._data.unitcell = parse_cell_dict(cast(CellDict, self._yaml))

    def _parse_cell(self, cell_dict: CellDict) -> PhonopyAtoms | None:
        return parse_cell_dict(cell_dict)

    def _parse_force_constants(self) -> None:
        if "force_constants" in self._yaml:
            shape = tuple(self._yaml["force_constants"]["shape"]) + (3, 3)
            fc = np.reshape(self._yaml["force_constants"]["elements"], shape)
            self._data.force_constants = np.array(fc, dtype="double", order="C")

    @abstractmethod
    def _parse_dataset(self) -> None:
        pass

    def _get_dataset(
        self, supercell: PhonopyAtoms | None, key_prefix: str = ""
    ) -> DisplacementDataset | None:
        dataset = None
        if f"{key_prefix}displacements" in self._yaml:
            if supercell is not None:
                natom = len(supercell)
            else:
                natom = None

            disp = self._yaml[f"{key_prefix}displacements"][0]
            if isinstance(disp, dict):  # type1
                dataset = self._parse_force_sets_type1(
                    natom=natom, key_prefix=key_prefix
                )
            elif isinstance(disp, list):  # type2
                if "displacement" in disp[0]:
                    dataset = self._parse_force_sets_type2_v223(key_prefix=key_prefix)
        elif f"{key_prefix}dataset" in self._yaml:
            dataset = self._parse_force_sets_type2(key_prefix=key_prefix)
        return dataset

    def _parse_force_sets_type1(
        self, natom: int | None = None, key_prefix: str = ""
    ) -> Type1DisplacementDataset:
        key = f"{key_prefix}displacements"
        # Prefer the supercell-derived ``natom`` over the per-disp force
        # row count: for mixed-species (site-mixture) supercells the
        # forces block carries n_expanded rows, but the dataset's
        # ``natom`` must be the supercell site count.
        if natom is not None:
            _natom = natom
        elif "forces" in self._yaml[key][0]:
            _natom = len(self._yaml[key][0]["forces"])
        elif "natom" in self._yaml:
            _natom = self._yaml["natom"]
        else:
            raise RuntimeError("Number of atoms in supercell could not be found.")

        first_atoms = []
        for d in self._yaml[key]:
            data = {
                "number": d["atom"] - 1,
                "displacement": np.array(d["displacement"], dtype="double"),
            }
            if "forces" in d:
                data["forces"] = np.array(d["forces"], dtype="double", order="C")
            if "supercell_energy" in d:
                data["supercell_energy"] = d["supercell_energy"]
            first_atoms.append(data)

        dataset = {"first_atoms": first_atoms, "natom": _natom}

        return Type1DisplacementDataset(**dataset)

    def _parse_force_sets_type2(self, key_prefix: str = "") -> Type2DisplacementDataset:
        """Parse displacements, forces and energies in type2 format.

        This is the format >= v2.24.0 as follows:

        dataset:
          displacements:
            ...
          forces:
            ...
          supercell_energies:
            ...

        """
        key = f"{key_prefix}dataset"
        dataset = {}
        if "displacements" in self._yaml[key]:
            dataset["displacements"] = np.array(
                self._yaml[key]["displacements"], dtype="double", order="C"
            )
        if "forces" in self._yaml[key]:
            dataset["forces"] = np.array(
                self._yaml[key]["forces"], dtype="double", order="C"
            )
        if "supercell_energies" in self._yaml[key]:
            dataset["supercell_energies"] = np.array(
                self._yaml[key]["supercell_energies"], dtype="double"
            )

        return Type2DisplacementDataset(**dataset)

    def _parse_force_sets_type2_v223(
        self, key_prefix: str = ""
    ) -> Type2DisplacementDataset:
        """Parse displacements, forces and energies in type2 legacy format.

        This is the format < v2.24 as follows:

        displacements:
        - # 1
          - displacement: # 1
              [  -0.0201336051051884,  0.0137526506253330,  0.0174786311319239 ]
              force:
              [   0.0551556600000000, -0.0257346500000000, -0.0282983400000000 ]
          ...
        ...
        supercell_energies:
        - -216.84472784 # 1
        ...

        """
        dataset: dict
        key = f"{key_prefix}displacements"
        nsets = len(self._yaml[key])
        natom = len(self._yaml[key][0])
        forces: NDArray[np.double] | None = None
        if "force" in self._yaml[key][0][0]:
            with_forces = True
            forces = np.zeros((nsets, natom, 3), dtype="double", order="C")
        else:
            with_forces = False
        displacements = np.zeros((nsets, natom, 3), dtype="double", order="C")
        for i, dfset in enumerate(self._yaml[key]):
            for j, df in enumerate(dfset):
                if with_forces and forces is not None:
                    forces[i, j] = df["force"]
                displacements[i, j] = df["displacement"]

        if with_forces and forces is not None:
            dataset = {"forces": forces, "displacements": displacements}
        else:
            dataset = {"displacements": displacements}

        if "supercell_energies" in self._yaml:
            dataset["supercell_energies"] = np.array(
                self._yaml[f"{key_prefix}supercell_energies"], dtype="double"
            )

        return Type2DisplacementDataset(**dataset)

    def _parse_nac(self) -> None:
        """Parse NAC parameters.

        Older than v2.18, keys below "nac" are put on top level.

        nac:
          born_effective_charge:
            ...
          dielectric_constant:
            ...
          unit_conversion_factor:
            ...
          method:
            ...

        """
        nac_params = self._parse_nac_params(self._yaml)  # older than v2.18
        if "nac" in self._yaml:
            nac_params = self._parse_nac_params(self._yaml["nac"])
        if "born" in nac_params and "dielectric" in nac_params:
            self._data.nac_params = cast("NacParams", nac_params)

    def _parse_nac_params(self, nac_yaml: dict) -> dict:
        nac_params = {}
        if "born_effective_charge" in nac_yaml:
            nac_params["born"] = np.array(
                nac_yaml["born_effective_charge"], dtype="double", order="C"
            )
        if "dielectric_constant" in nac_yaml:
            nac_params["dielectric"] = np.array(
                nac_yaml["dielectric_constant"], dtype="double", order="C"
            )
        if (  # older than v2.18
            self._data.command_name in nac_yaml
            and "nac_unit_conversion_factor" in nac_yaml[self._data.command_name]
        ):
            nac_params["factor"] = nac_yaml[self._data.command_name][
                "nac_unit_conversion_factor"
            ]
        if "unit_conversion_factor" in nac_yaml:
            nac_params["factor"] = nac_yaml["unit_conversion_factor"]
        if "nac" in self._yaml and "method" in nac_yaml:
            nac_params["method"] = nac_yaml["method"].lower()
        return nac_params

    def _parse_calculator(self) -> None:
        if (
            self._data.command_name in self._yaml
            and "calculator" in self._yaml[self._data.command_name]
        ):
            self._data.calculator = self._yaml[self._data.command_name]["calculator"]

    def _parse_site_mixture_scheme(self) -> None:
        header = self._yaml.get(self._data.command_name)
        if not isinstance(header, dict) or "site_mixture_scheme" not in header:
            return
        scheme = header["site_mixture_scheme"]
        if scheme not in ("merge", "split"):
            raise ValueError(
                f'site_mixture_scheme must be "merge" or "split", got "{scheme}".'
            )
        self._data.site_mixture_scheme = scheme

    def _get_site_supercell(self) -> PhonopyAtoms | None:
        """Return supercell whose atoms are those of the dataset.

        With the merge scheme of site mixture, displacements are of the sites,
        whose number is smaller than that of the atoms in the yaml supercell.

        """
        supercell = self._data.supercell
        if (
            supercell is not None
            and supercell.has_weighted_species
            and self._data.site_mixture_scheme != "split"
        ):
            supercell, _ = merge_weighted_species(supercell)
        return supercell


class PhonopyYamlLoader(PhonopyYamlLoaderBase):
    """PhonopyYaml loader."""

    def _parse_dataset(self) -> None:
        self._data.dataset = self._get_dataset(self._get_site_supercell())


class PhonopyYamlDumperBase(ABC):
    """Base class of PhonopyYaml dumper."""

    _default_dumper_settings = {
        "force_sets": True,
        "displacements": True,
        "force_constants": False,
        "born_effective_charge": True,
        "dielectric_constant": True,
    }

    def __init__(self, data: PhonopyYamlData, dumper_settings: dict | None = None):
        """Init method."""
        self._data = data
        self._init_dumper_settings(dumper_settings)

    def get_yaml_lines(self) -> list[str]:
        """Return yaml string lines as a list."""
        lines = self._header_yaml_lines()
        lines += self._physical_units_yaml_lines()
        lines += self._symmetry_yaml_lines()
        lines += self._cell_info_yaml_lines()
        lines += self._nac_yaml_lines()
        lines += self._dataset_yaml_lines()
        lines += self._force_constants_yaml_lines()
        return lines

    def _header_yaml_lines(self) -> list[str]:
        lines = []
        lines.append("%s:" % self._data.command_name)
        if self._data.version is None:
            from phonopy import __version__

            version = __version__
        else:
            version = self._data.version
        lines.append(f'  version: "{version}"')
        if self._data.calculator:
            lines.append("  calculator: %s" % self._data.calculator)
        if self._data.site_mixture_scheme:
            lines.append(
                f"  site_mixture_scheme: {self._data.site_mixture_scheme}"
                "  # merge or split"
            )
        if self._data.frequency_unit_conversion_factor:
            lines.append(
                "  frequency_unit_conversion_factor: %f"
                % self._data.frequency_unit_conversion_factor
            )
        if self._data.symmetry:
            lines.append("  symmetry_tolerance: %.5e" % self._data.symmetry.tolerance)
        if self._data.configuration is not None:
            lines.append("  configuration:")
            for key in self._data.configuration:
                val = self._data.configuration[key]
                if isinstance(val, str):
                    val = val.replace("\\", "\\\\")
                lines.append('    %s: "%s"' % (key, val))
        lines.append("")
        return lines

    def _physical_units_yaml_lines(self) -> list[str]:
        lines = []
        units = self._data.physical_units
        if units is not None:
            lines.append("physical_unit:")
            lines.append('  atomic_mass: "AMU"')
            length_unit = units.length_unit
            force_unit = units.force_unit
            fc_unit = units.force_constants_unit
            if length_unit is not None:
                lines.append(f'  length: "{length_unit}"')
            if force_unit is not None and forces_in_dataset(self._data.dataset):
                lines.append(f'  force: "{force_unit}"')
            if self._data.command_name == "phonopy":
                if fc_unit is not None and self._data.force_constants is not None:
                    lines.append(f'  force_constants: "{fc_unit}"')
            lines.append("")
        return lines

    def _symmetry_yaml_lines(self) -> list[str]:
        lines = []
        if self._data.symmetry is None:
            return lines

        dataset = self._data.symmetry.dataset
        if isinstance(dataset, SpglibMagneticDataset):
            uni_number = dataset.uni_number  # type: ignore
            lines.append("magnetic_space_group:")
            lines.append(f"  uni_number: {uni_number}")
            lines.append(f"  msg_type: {dataset.msg_type}")  # type: ignore
            lines.append("")
        if isinstance(dataset, SpglibDataset):
            lines.append("space_group:")
            spg_type = dataset.international  # type: ignore[union-attr]
            lines.append(f'  type: "{spg_type}"')
            lines.append(f"  number: {dataset.number}")  # type: ignore[union-attr]
            hall_symbol = dataset.hall  # type: ignore[union-attr]
            if '"' in hall_symbol:
                hall_symbol = hall_symbol.replace('"', '\\"')
            lines.append(f'  Hall_symbol: "{hall_symbol}"')
            lines.append("")
        return lines

    def _cell_info_yaml_lines(self) -> list[str]:
        lines = self._primitive_matrix_yaml_lines(
            self._data.primitive_matrix, "primitive_matrix"
        )
        lines += self._supercell_matrix_yaml_lines(
            self._data.supercell_matrix, "supercell_matrix"
        )
        lines += self._primitive_yaml_lines(self._data.primitive, "primitive_cell")
        lines += self._unitcell_yaml_lines()
        lines += self._supercell_yaml_lines()
        return lines

    def _primitive_matrix_yaml_lines(
        self, matrix: NDArray[np.double] | None, name: str
    ) -> list[str]:
        lines = []
        if matrix is not None:
            lines.append(f"{name}:")
            for v in matrix:
                lines.append(f"- [ {v[0]:z18.15f}, {v[1]:z18.15f}, {v[2]:z18.15f} ]")
            lines.append("")
        return lines

    def _supercell_matrix_yaml_lines(
        self, matrix: NDArray[np.int64] | None, name: str
    ) -> list[str]:
        lines = []
        if matrix is not None:
            lines.append(f"{name}:")
            for v in matrix:
                lines.append("- [ %3d, %3d, %3d ]" % tuple(v))
            lines.append("")
        return lines

    def _primitive_yaml_lines(
        self, primitive: PhonopyAtoms | None, name: str
    ) -> list[str]:
        lines = []
        if primitive is not None:
            lines += self._cell_yaml_lines(primitive, name, None)
            lines.append("  reciprocal_lattice: # without 2pi")
            rec_lat = np.linalg.inv(primitive.cell)
            for v, a in zip(rec_lat.T, ("a*", "b*", "c*"), strict=True):  # type: ignore[call-overload]
                lines.append(
                    f"  - [ {v[0]:z21.15f}, {v[1]:z21.15f}, {v[2]:z21.15f} ] # {a}"
                )
            lines.append("")
        return lines

    def _unitcell_yaml_lines(self) -> list[str]:
        lines = []
        if self._data.unitcell is not None:
            if isinstance(self._data.primitive, Primitive) and isinstance(
                self._data.supercell, Supercell
            ):
                s2p_map = self._data.primitive.s2p_map
                u2s_map = self._data.supercell.u2s_map
                u2u_map = self._data.supercell.u2u_map
                s2u_map = self._data.supercell.s2u_map
                u2p_map = [u2u_map[i] for i in (s2u_map[s2p_map])[u2s_map]]
            else:
                u2p_map = None
            lines += self._cell_yaml_lines(self._data.unitcell, "unit_cell", u2p_map)
            lines.append("")
        return lines

    def _supercell_yaml_lines(self) -> list[str]:
        lines = []
        if self._data.supercell is not None:
            s2p_map = getattr(self._data.primitive, "s2p_map", None)
            lines += self._cell_yaml_lines(self._data.supercell, "supercell", s2p_map)
            lines.append("")
        return lines

    def _cell_yaml_lines(
        self,
        cell: PhonopyAtoms,
        name: str,
        map_to_primitive: list[int] | None = None,
    ) -> list[str]:
        lines = []
        lines.append("%s:" % name)
        count = 0
        for line in cell.get_yaml_lines():
            lines.append("  " + line)
            if map_to_primitive is not None and "mass" in line:
                lines.append("    reduced_to: %d" % (map_to_primitive[count] + 1))
                count += 1
        return lines

    @abstractmethod
    def _nac_yaml_lines(self) -> list[str]:
        pass

    def _nac_yaml_lines_given_symbols(
        self, symbols: list[str] | None = None
    ) -> list[str]:
        lines = []
        if self._data.nac_params is not None:
            if self._dumper_settings["born_effective_charge"]:
                lines.append("  born_effective_charge:")
                borns = self._data.nac_params["born"]
                # Symbols of the atoms of an unmerged primitive cell of site
                # mixture are not those of the sites of the Born charges.
                if symbols is not None and len(symbols) != len(borns):
                    symbols = None
                for i, z in enumerate(borns):
                    text = "  - # %d" % (i + 1)
                    if symbols:
                        text += " (%s)" % symbols[i]
                    lines.append(text)
                    for v in z:
                        lines.append(
                            f"    - [ {v[0]:z18.15f}, {v[1]:z18.15f}, {v[2]:z18.15f} ]"
                        )
            if self._dumper_settings["dielectric_constant"]:
                lines.append("  dielectric_constant:")
                for v in self._data.nac_params["dielectric"]:
                    lines.append(
                        f"    - [ {v[0]:z18.15f}, {v[1]:z18.15f}, {v[2]:z18.15f} ]"
                    )
            if lines:
                if "method" in self._data.nac_params:
                    if self._data.nac_params["method"].lower() == "gonze":
                        lines.append('  method: "Gonze"')
                    if self._data.nac_params["method"].lower() == "wang":
                        lines.append('  method: "Wang"')
                if "factor" in self._data.nac_params:
                    factor = self._data.nac_params["factor"]
                    # if factor is not None:
                    lines.append("  unit_conversion_factor: %f" % factor)
                lines.insert(0, "nac:")
                lines.append("")
        return lines

    def _dataset_yaml_lines(self) -> list[str]:
        lines = []
        if (
            self._dumper_settings["force_sets"]
            or self._dumper_settings["displacements"]
        ):
            disp_yaml_lines = self._displacements_yaml_lines(
                with_forces=self._dumper_settings["force_sets"]
            )
            lines += disp_yaml_lines
        return lines

    @abstractmethod
    def _displacements_yaml_lines(self, with_forces: bool = False) -> list[str]:
        pass

    def _displacements_yaml_lines_2types(
        self,
        dataset: DisplacementDataset | None,
        with_forces: bool = False,
        key_prefix: str = "",
    ) -> list[str]:
        """Choose yaml writer depending on the dataset type.

        See type1 and type2 at Phonopy.dataset.

        """
        if dataset is not None:
            if "first_atoms" in dataset:
                return self._displacements_yaml_lines_type1(
                    dataset, with_forces=with_forces, key_prefix=key_prefix
                )
            elif "displacements" in dataset:
                return self._displacements_yaml_lines_type2(
                    dataset, with_forces=with_forces, key_prefix=key_prefix
                )
        return []

    def _displacements_yaml_lines_type1(
        self,
        dataset: Type1DisplacementDataset,
        with_forces: bool = False,
        key_prefix: str = "",
    ) -> list[str]:
        """Return type1 dataset in yaml.

        See data structure at Phonopy.dataset.

        """
        return _displacements_yaml_lines_type1(
            dataset, with_forces=with_forces, key_prefix=key_prefix
        )

    def _displacements_yaml_lines_type2(
        self,
        dataset: Type2DisplacementDataset,
        with_forces: bool = False,
        key_prefix: str = "",
    ) -> list[str]:
        """Return type2 dataset in yaml.

        This is the format >= v2.24.

        See data structure at Phonopy.dataset.

        """
        lines = [f"{key_prefix}dataset:"]
        if "random_seed" in dataset:
            lines.append("  random_seed: {:d}".format(dataset["random_seed"]))
        if "cutoff_distance" in dataset:
            lines.append("  cutoff_distance: {:5f}".format(dataset["cutoff_distance"]))
        for key in ("displacements", "forces"):
            if key not in dataset:
                continue
            if key == "forces" and not with_forces:
                continue
            lines.append(f"  {key}:")
            for i, dset in enumerate(dataset[key]):  # type: ignore
                lines.append(f"  - # {i + 1}")
                for _, d in enumerate(dset):
                    lines.append(
                        f"    - [ {d[0]:z21.16f}, {d[1]:z21.16f}, {d[2]:z21.16f} ]"
                    )

        if "supercell_energies" in dataset:
            lines.append("  supercell_energies:")
            for i, energy in enumerate(dataset["supercell_energies"]):
                lines.append(f"  - {energy:.16f} # {i + 1}")
            lines.append("")

        return lines

    def _force_constants_yaml_lines(self) -> list[str]:
        lines = []
        if (
            self._dumper_settings["force_constants"]
            and self._data.force_constants is not None
        ):
            shape = self._data.force_constants.shape[:2]
            lines = [
                "force_constants:",
            ]
            if shape[0] == shape[1]:
                lines.append('  format: "full"')
            else:
                lines.append('  format: "compact"')
            lines.append("  shape: [ %d, %d ]" % shape)
            lines.append("  elements:")
            for i, j in list(np.ndindex(shape)):
                lines.append("  - # (%d, %d)" % (i + 1, j + 1))
                for v in self._data.force_constants[i, j]:
                    lines.append(
                        f"    - [ {v[0]:z21.15f}, {v[1]:z21.15f}, {v[2]:z21.15f} ]"
                    )
        return lines

    def _init_dumper_settings(self, dumper_settings: dict | None) -> None:
        self._dumper_settings = self._default_dumper_settings.copy()
        if isinstance(dumper_settings, dict):
            self._dumper_settings.update(dumper_settings)


class PhonopyYamlDumper(PhonopyYamlDumperBase):
    """Base class of PhonopyYaml dumper."""

    def _displacements_yaml_lines(self, with_forces: bool = False) -> list[str]:
        return self._displacements_yaml_lines_2types(
            self._data.dataset, with_forces=with_forces
        )

    def _nac_yaml_lines(self) -> list[str]:
        if self._data.primitive is None:
            symbols = []
        else:
            symbols = self._data.primitive.symbols
        return self._nac_yaml_lines_given_symbols(symbols)


class PhonopyYaml:
    """PhonopyYaml is a container of phonopy setting.

    This contains the writer (__str__) and reader (read) of phonopy.yaml type
    file.

    Methods
    -------
    __str__
        Return string of phonopy.yaml.
    get_yaml_lines
        Return a list of string lines of phonopy.yaml.
    read
        Read specific properties written in phonopy.yaml.

    Attributes
    ----------
    configuration : dict
        Phonopy setting tags or options (e.g., {"DIM": "2 2 2", ...})
    calculator : str
        Force calculator.
    physical_units : dict
        Set of physical units used in this phonon calculation.
    unitcell : PhonopyAtoms
        Unit cell.
    primitive : Primitive
        Primitive cell. The instance of Primitive class is necessary has to
        be created from the instance of Supercell class with
        np.dot(np.linalg.inv(supercell_matrix), primitive_matrix).
    supercell : Supercell
        Supercell. The instance of Supercell class is necessary has to be
        created from unitcell with supercel_matrix.
    dataset
    supercell_matrix
    primitive_matrix
    nac_params
    force_constants
    symmetry
    frequency_unit_conversion_factor
    version
    settings
    command_name
    default_filenames

    """

    default_filenames = ("phonopy_disp.yaml", "phonopy.yaml")
    command_name = "phonopy"

    def __init__(
        self,
        configuration: dict | None = None,
        calculator: str | None = None,
        physical_units: CalculatorPhysicalUnits | None = None,
        settings: dict | None = None,
    ):
        """Init method.

        Parameters
        ----------
        configuration : dict
            Key-value pairs of phonopy calculation settings.
        calculator : str
            Force calculator name.
        physical_units : CalculatorPhysicalUnits
            Physical units used for the calculation.
        settings : dict
            This controls amount of information in yaml output. See Phonopy.save().

        """
        self._data = PhonopyYamlData(
            configuration=configuration,
            calculator=calculator,
            physical_units=physical_units,
        )
        self._dumper_settings = settings

    @property
    def configuration(self) -> dict | None:
        """Return configuration of phonopy calculation."""
        return self._data.configuration

    @configuration.setter
    def configuration(self, value: dict) -> None:
        """Set configuration of phonopy calculation."""
        self._data.configuration = value

    @property
    def calculator(self) -> str | None:
        """Return calculator of phonopy calculation."""
        return self._data.calculator

    @calculator.setter
    def calculator(self, value: str | None) -> None:
        """Set calculator of phonopy calculation."""
        self._data.calculator = value

    @property
    def site_mixture_scheme(self) -> Literal["merge", "split"] | None:
        """Return scheme of site mixture, "merge" or "split", or None."""
        return self._data.site_mixture_scheme

    @site_mixture_scheme.setter
    def site_mixture_scheme(self, value: Literal["merge", "split"] | None) -> None:
        """Set scheme of site mixture."""
        self._data.site_mixture_scheme = value

    @property
    def physical_units(self) -> CalculatorPhysicalUnits | None:
        """Return physical units of phonopy calculation."""
        return self._data.physical_units

    @physical_units.setter
    def physical_units(self, value: CalculatorPhysicalUnits | dict | None) -> None:
        """Set physical units of phonopy calculation."""
        self._data.physical_units = _as_physical_units(value)

    @property
    def unitcell(self) -> PhonopyAtoms | None:
        """Return unit cell of phonopy calculation."""
        return self._data.unitcell

    @unitcell.setter
    def unitcell(self, value: PhonopyAtoms) -> None:
        """Set unit cell of phonopy calculation."""
        self._data.unitcell = value

    @property
    def primitive(self) -> PhonopyAtoms | None:
        """Return primitive cell of phonopy calculation."""
        return self._data.primitive

    @primitive.setter
    def primitive(self, value: PhonopyAtoms) -> None:
        """Set primitive cell of phonopy calculation."""
        self._data.primitive = value

    @property
    def supercell(self) -> PhonopyAtoms | None:
        """Return supercell of phonopy calculation."""
        return self._data.supercell

    @supercell.setter
    def supercell(self, value: PhonopyAtoms) -> None:
        """Set supercell of phonopy calculation."""
        self._data.supercell = value

    @property
    def dataset(self) -> DisplacementDataset | None:
        """Return dataset of phonopy calculation."""
        return self._data.dataset

    @dataset.setter
    def dataset(self, value: DisplacementDataset) -> None:
        """Set dataset of phonopy calculation."""
        self._data.dataset = value

    @property
    def supercell_matrix(self) -> NDArray[np.int64] | None:
        """Return supercell matrix of phonopy calculation."""
        return self._data.supercell_matrix

    @supercell_matrix.setter
    def supercell_matrix(
        self, value: Sequence[Sequence[int]] | NDArray[np.int64]
    ) -> None:
        """Set supercell matrix of phonopy calculation."""
        self._data.supercell_matrix = np.array(value, dtype="int64", order="C")

    @property
    def primitive_matrix(self) -> NDArray[np.double] | None:
        """Return primitive matrix of phonopy calculation."""
        return self._data.primitive_matrix

    @primitive_matrix.setter
    def primitive_matrix(
        self, value: Sequence[Sequence[float]] | NDArray[np.double] | None
    ) -> None:
        """Set primitive matrix of phonopy calculation."""
        if value is not None:
            self._data.primitive_matrix = np.array(value, dtype="double", order="C")
        else:
            self._data.primitive_matrix = None

    @property
    def nac_params(self) -> NacParams | None:
        """Return non-analytical term correction parameters."""
        return self._data.nac_params

    @nac_params.setter
    def nac_params(self, value: NacParams | None) -> None:
        """Set non-analytical term correction parameters."""
        if value is not None:
            _value: dict = {}
            if "born" in value:
                _value["born"] = np.array(value["born"], dtype="double", order="C")
            if "dielectric" in value:
                _value["dielectric"] = np.array(
                    value["dielectric"], dtype="double", order="C"
                )
            if "factor" in value:
                _value["factor"] = value["factor"]
            if "method" in value:
                _value["method"] = value["method"]
            self._data.nac_params = cast("NacParams", _value)
        else:
            self._data.nac_params = value

    @property
    def force_constants(self) -> NDArray[np.double] | None:
        """Return force constants of phonopy calculation."""
        return self._data.force_constants

    @force_constants.setter
    def force_constants(self, value: NDArray[np.double]) -> None:
        """Set force constants of phonopy calculation."""
        self._data.force_constants = np.array(value, dtype="double", order="C")

    @property
    def symmetry(self) -> Symmetry | None:
        """Return symmetry of phonopy calculation."""
        return self._data.symmetry

    @symmetry.setter
    def symmetry(self, value: Symmetry) -> None:
        """Set symmetry of phonopy calculation."""
        self._data.symmetry = value

    @property
    def frequency_unit_conversion_factor(self) -> float | None:
        """Return frequency unit conversion factor."""
        return self._data.frequency_unit_conversion_factor

    @frequency_unit_conversion_factor.setter
    def frequency_unit_conversion_factor(self, value: float) -> None:
        """Set frequency unit conversion factor."""
        self._data.frequency_unit_conversion_factor = value

    @property
    def version(self) -> str | None:
        """Return version of phonopy calculation."""
        return self._data.version

    @version.setter
    def version(self, value: str) -> None:
        """Set version of phonopy calculation."""
        self._data.version = value

    def __str__(self) -> str:
        """Return string text of yaml output."""
        phyml_dumper = PhonopyYamlDumper(
            self._data, dumper_settings=self._dumper_settings
        )
        return "\n".join(phyml_dumper.get_yaml_lines())

    def read(self, filename: str | os.PathLike | typing.IO) -> PhonopyYaml:
        """Read PhonopyYaml file."""
        self._data = read_phonopy_yaml(
            filename,
            configuration=self._data.configuration,
            calculator=self._data.calculator,
            physical_units=self._data.physical_units,
        )
        return self


def read_phonopy_yaml(
    filename: str | os.PathLike | typing.IO,
    configuration: dict | None = None,
    calculator: str | None = None,
    physical_units: CalculatorPhysicalUnits | None = None,
) -> PhonopyYamlData:
    """Read phonopy.yaml like file."""
    yaml_data = load_yaml(filename)
    if isinstance(yaml_data, str):
        if isinstance(filename, io.IOBase):
            msg = "Could not load stream properly."
        else:
            msg = f'Could not load "{filename}" properly.'
        raise TypeError(msg)

    if isinstance(filename, (str, os.PathLike)):
        _check_mixture_tag(yaml_data, filename)
    return load_phonopy_yaml(
        yaml_data,
        configuration=configuration,
        calculator=calculator,
        physical_units=physical_units,
    )


def load_phonopy_yaml(
    yaml_data: dict,
    configuration: dict | None = None,
    calculator: str | None = None,
    physical_units: CalculatorPhysicalUnits | None = None,
) -> PhonopyYamlData:
    """Return PhonopyYamlData instance loading yaml data.

    Parameters
    ----------
    yaml_data : dict

    """
    _check_mixture_tag(yaml_data)
    phyml_loader = PhonopyYamlLoader(
        yaml_data,
        configuration=configuration,
        calculator=calculator,
        physical_units=physical_units,
    )
    phyml_loader.parse()
    return phyml_loader.data


def _check_mixture_tag(
    yaml_data: dict, filename: str | os.PathLike | None = None
) -> None:
    """Raise ValueError if a cell in yaml_data has the "mixture" tag.

    A site mixture is written by the atoms of the input structure with weights,
    and "site_mixture_scheme" in the header.

    """
    cells = [yaml_data] + [v for v in yaml_data.values() if isinstance(v, dict)]
    for cell in cells:
        points = cell.get("points")
        if isinstance(points, list) and any(
            isinstance(point, dict) and "mixture" in point for point in points
        ):
            if filename is None:
                name = "The yaml data"
            else:
                name = f'"{filename}"'
            raise ValueError(
                f'{name} contains the "mixture" tag, which is not supported.'
            )


def _as_physical_units(
    value: CalculatorPhysicalUnits | dict | None,
) -> CalculatorPhysicalUnits | None:
    if value is None:
        return None
    if isinstance(value, CalculatorPhysicalUnits):
        return value
    # REMOVE-AT-V5
    if isinstance(value, dict):
        warnings.warn(
            "Dict input for physical_units is deprecated. "
            "Use CalculatorPhysicalUnits instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        allowed_keys = CalculatorPhysicalUnits.field_names()
        missing_keys = [key for key in allowed_keys if key not in value]
        if missing_keys:
            msg = "physical_units dict is missing keys: %s"
            raise ValueError(msg % ", ".join(missing_keys))
        none_keys = [key for key in allowed_keys if value.get(key) is None]
        if none_keys:
            msg = "physical_units dict has None values for: %s"
            raise ValueError(msg % ", ".join(none_keys))
        filtered = {key: value[key] for key in allowed_keys}
        return CalculatorPhysicalUnits(**filtered)
    msg = "physical_units has to be CalculatorPhysicalUnits, dict, or None."
    raise TypeError(msg)


def read_cell_yaml(
    filename: str | os.PathLike | typing.IO,
    cell_type: Literal["unitcell", "primitive", "supercell"] = "unitcell",
) -> PhonopyAtoms:
    """Read crystal structure from a phonopy.yaml or PhonopyAtoms.__str__ like file.

    phonopy.yaml like file can contain several different cells, e.g., unit cell,
    primitive cell, or supercell. ``cell_type`` specifies which cell to return.
    If the requested cell is not found, RuntimeError is raised.

    When output of PhonopyAtoms.__str__ is given (like below), this file is
    parsed and its cell is returned.

    lattice:
    - [     0.000000000000000,     2.845150738087836,     2.845150738087836 ] # a
    - [     2.845150738087836,     0.000000000000000,     2.845150738087836 ] # b
    - [     2.845150738087836,     2.845150738087836,     0.000000000000000 ] # c
    points:
    - symbol: Na # 1
      coordinates: [  0.000000000000000,  0.000000000000000,  0.000000000000000 ]
      mass: 22.989769
    - symbol: Cl # 2
      coordinates: [  0.500000000000000,  0.500000000000000,  0.500000000000000 ]
      mass: 35.453000

    Parameters
    ----------
    filename : str, os.PathLike, typing.IO
        File name or file stream.
    cell_type : str
        Cell to return: "unitcell", "primitive", or "supercell".
        Default is "unitcell".

    """
    ph_yaml = PhonopyYaml()
    ph_yaml.read(filename)
    if ph_yaml.unitcell and cell_type == "unitcell":
        return ph_yaml.unitcell
    elif ph_yaml.primitive and cell_type == "primitive":
        return ph_yaml.primitive
    elif ph_yaml.supercell and cell_type == "supercell":
        return ph_yaml.supercell
    else:
        if isinstance(filename, io.IOBase):
            raise RuntimeError("Crystal structure data was not found in stream.")
        else:
            raise RuntimeError(f'Crystal structure data was not found in "{filename}".')


def load_yaml(fp: str | os.PathLike | typing.IO) -> dict:
    """Load yaml file.

    Parameters
    ----------
    fp : str, os.PathLike or typing.IO
        Filename, file path, or file stream.

    lzma and gzip comppressed non-stream files can be loaded.

    """
    if isinstance(fp, (str, os.PathLike)):
        myio = get_io_module_to_decompress(fp)
        with myio.open(fp, "rb") as f:
            yaml_data = yaml.load(f, Loader=Loader)
    else:
        yaml_data = yaml.load(fp, Loader=Loader)

    return yaml_data


def _displacements_yaml_lines_type1(
    dataset: Type1DisplacementDataset, with_forces: bool = False, key_prefix: str = ""
) -> list:
    """Return type1 dataset in yaml.

    See data structure at Phonopy.dataset.

    """
    lines = [
        f"{key_prefix}displacements:",
    ]
    for d in dataset["first_atoms"]:
        lines.append("- atom: %4d" % (d["number"] + 1))
        lines.append("  displacement:")
        u = d["displacement"]
        lines.append(f"    [ {u[0]:z20.16f},{u[1]:z20.16f},{u[2]:z20.16f} ]")
        if with_forces and "forces" in d:
            lines.append("  forces:")
            for f in d["forces"]:
                lines.append(f"  - [ {f[0]:z20.16f},{f[1]:z20.16f},{f[2]:z20.16f} ]")
        if "supercell_energy" in d:
            lines.append(
                "  supercell_energy: {energy:.8f}".format(energy=d["supercell_energy"])
            )
    lines.append("")
    return lines
