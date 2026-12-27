# SPDX-License-Identifier: BSD-3-Clause
"""Phonopy command user interface."""

from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import sys
import textwrap
import warnings
from typing import Literal

import numpy as np
import spglib

from phonopy._lang import c_omp_max_threads, have_c_ext, rust_rayon_max_threads
from phonopy.structure.symmetry import Symmetry

try:
    spglib.error.OLD_ERROR_HANDLING = False
except AttributeError:
    pass

from phonopy import Phonopy, __version__
from phonopy.cui.collect_cell_info import PhonopyCellInfoResult, get_cell_info
from phonopy.cui.create_force_sets import create_FORCE_SETS
from phonopy.cui.load_helper import (
    develop_or_load_pypolymlp,
    get_nac_params,
    move_force_dataset_to_mlp_dataset,
    produce_force_constants,
    select_and_extract_force_constants,
    select_and_load_dataset,
)
from phonopy.cui.phonopy_argparse import (
    PhonopyMockArgs,
    get_collect_parser,
    get_parser,
    get_symmetry_parser,
    resolve_collect_args,
    resolve_symmetry_args,
    show_deprecated_option_warnings,  # REMOVE-AT-V5
)
from phonopy.cui.plot_helper import require_matplotlib
from phonopy.cui.settings import (
    PhonopyConfParser,
    PhonopySettings,
    Settings,
)
from phonopy.cui.show_symmetry import check_symmetry
from phonopy.exception import (
    CellNotFoundError,
    ForceConstantsCalculatorNotFoundError,
    MagmomValueError,
    NotPhonopyYamlError,
    PypolymlpDevelopmentError,
    PypolymlpFileNotFoundError,
    PypolymlpRelaxationError,
    PypolymlpTrainingDatasetNotFoundError,
)
from phonopy.file_IO import (
    get_supported_file_extensions_for_compression,
    is_file_phonopy_yaml,
    parse_QPOINTS,
    write_FORCE_CONSTANTS,
    write_force_constants_to_hdf5,
)
from phonopy.harmonic.dynamical_matrix import DynamicalMatrixNAC
from phonopy.interface.calculator import (
    StructureInfo,
    get_default_displacement_distance,
    write_supercells_with_displacements,
)
from phonopy.interface.fc_calculator import (
    check_and_cast_fc_calculator_name,
    fc_calculator_names,
)
from phonopy.interface.phonopy_yaml import PhonopyYaml
from phonopy.interface.pypolymlp import get_change_in_positions, relax_atomic_positions
from phonopy.interface.vasp import create_FORCE_CONSTANTS
from phonopy.phonon.band_structure import get_band_qpoints, get_band_qpoints_by_seekpath
from phonopy.phonon.mesh import Mesh
from phonopy.phonon.symmetry_adapted_modes import (
    get_symmetry_adapted_unavailable_reason,
)
from phonopy.physical_units import (
    CalculatorPhysicalUnits,
    get_calculator_physical_units,
    get_physical_units,
)
from phonopy.sscha.core import MLPSSCHA
from phonopy.sscha.output import write_sscha_yaml  # REMOVE-AT-V5
from phonopy.structure.atomic_data import (
    get_atomic_data,
    set_ASE_atomic_masses_iupac2016,
)
from phonopy.structure.cells import isclose as cells_isclose
from phonopy.structure.cells import print_cell
from phonopy.structure.dataset import forces_in_dataset

# Width of the horizontal rules and centered headers in the console log.
_LOG_WIDTH = 76

# Run modes that perform a phonon calculation, and how a user asks for each.
# "band_mesh" has no entry of its own: it is what --band and --mesh together
# resolve to, never requested directly.
_PHONON_RUN_MODES = (
    "band",
    "mesh",
    "band_mesh",
    "anime",
    "modulation",
    "irreps",
    "qpoints",
)
_PHONON_RUN_MODE_OPTIONS = (
    "Mesh sampling (MESH, --mesh)",
    "Q-points (QPOINTS, --qpoints)",
    "Band structure (BAND, --band)",
    "Animation (ANIME, --anime)",
    "Modulation (MODULATION, --modulation)",
    "Characters of Irreps (IRREPS, --irreps)",
)


# AA is created at http://www.network-science.de/ascii/ with standard.
def _print_phonopy():
    """Show phonopy logo."""
    print(
        r"""        _
  _ __ | |__   ___  _ __   ___   _ __  _   _
 | '_ \| '_ \ / _ \| '_ \ / _ \ | '_ \| | | |
 | |_) | | | | (_) | | | | (_) || |_) | |_| |
 | .__/|_| |_|\___/|_| |_|\___(_) .__/ \__, |
 |_|                            |_|    |___/"""
    )
    print_version(__version__)
    print_time()


def _print_phonopy_end():
    print_time()
    print_end()


def print_version(version: str, package_name: str = "phonopy", rjust_length: int = 44):
    """Show phonopy version number."""
    # Show only the public version, dropping any local segment that
    # setuptools_scm appends to dev builds (e.g. "+g1234abcd.d20260525").
    print(version.split("+")[0].rjust(rjust_length))
    print("")


def print_end():
    """Show end banner."""
    print(
        r"""                 _
   ___ _ __   __| |
  / _ \ '_ \ / _` |
 |  __/ | | | (_| |
  \___|_| |_|\__,_|
"""
    )


def print_error():
    """Show error banner."""
    print(
        r"""  ___ _ __ _ __ ___  _ __
 / _ \ '__| '__/ _ \| '__|
|  __/ |  | | | (_) | |
 \___|_|  |_|  \___/|_|
"""
    )


def print_warning():
    """Show warning banner."""
    print(
        r"""                          _
__      ____ _ _ __ _ __ (_)_ __   __ _
\ \ /\ / / _` | '__| '_ \| | '_ \ / _` |
 \ V  V / (_| | |  | | | | | | | | (_| |
  \_/\_/ \__,_|_|  |_| |_|_|_| |_|\__, |
                                  |___/
"""
    )


def print_attention(attention_text: str):
    """Show attentinal information."""
    print("*" * 67)
    print(attention_text)
    print("*" * 67)
    print("")


def print_error_message(message: str):
    """Show error message."""
    print("")
    print(message)


def print_time():
    """Print current time."""
    print(
        "-------------------------"
        f"[time {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
        "-------------------------"
    )


def file_exists(
    filename: str | os.PathLike,
    log_level: int = 0,
    is_any: bool = False,
    check_file_extensions: bool = False,
) -> str | None:
    """Check existence of file.

    Parameters
    ----------
    is_any : bool
        When False, the error message is shown and the program is terminated.
    check_file_extensions : bool
        By True, the existence of files having file
        extensions of compression extensions is checked.

    Returns
    -------
    str or None
        If the file exists, the filename is returned. Otherwise, None is
        returned.

    """
    if check_file_extensions:
        file_extensions = get_supported_file_extensions_for_compression()
    else:
        file_extensions = [""]
    for ext in file_extensions:
        _filename = pathlib.Path(filename) / ext
        if _filename.exists():
            return str(_filename)

    if is_any:
        return None
    else:
        error_text = '"%s" was not found.' % filename
        print_error_message(error_text)
        if log_level > 0:
            print_error()
        sys.exit(1)


def files_exist(
    filename_list: list[str] | list[os.PathLike],
    log_level: int = 0,
    is_any: bool = False,
    check_file_extensions: bool = True,
) -> list[str]:
    """Check existence of files.

    Parameters
    ----------
    check_file_extensions : bool
        By True, the existence of files having file extensions of compression
        extensions is checked.

    Returns
    -------
    list[str]
        If the files exist, a list of the filenames that are found in
        considiering file extensions is returned.

    """
    filenames = []
    for filename in filename_list:
        _filename = file_exists(
            filename,
            log_level=log_level,
            is_any=is_any,
            check_file_extensions=check_file_extensions,
        )
        if _filename is not None:
            filenames.append(_filename)
            break

    if filenames:
        return filenames

    all_filenames = ", ".join(['"%s"' % fn for fn in filename_list[:-1]])
    all_filenames += ' or "%s"' % filename_list[-1]
    error_text = "Any of %s was not found." % all_filenames
    print_error_message(error_text)
    if log_level > 0:
        print_error()
    sys.exit(1)


def _finalize_phonopy(
    log_level: int,
    settings: PhonopySettings,
    confs: dict,
    phonon: Phonopy,
    filename: str = "phonopy.yaml",
):
    """Finalize phonopy."""
    if settings.save_params:
        exists_fc_only = (
            not forces_in_dataset(phonon.dataset) and phonon.force_constants is not None
        )
        yaml_settings = {
            "displacements": not exists_fc_only,
            "force_sets": not exists_fc_only,
            "force_constants": exists_fc_only,
            "born_effective_charge": True,
            "dielectric_constant": True,
        }
        _filename = "phonopy_params.yaml"
    else:
        yaml_settings = {
            "force_sets": settings.include_force_sets,
            "force_constants": settings.include_force_constants,
            "born_effective_charge": settings.include_nac_params,
            "dielectric_constant": settings.include_nac_params,
            "displacements": settings.include_displacements,
        }
        _filename = filename

    phpy_yaml = phonon.to_phonopy_yaml(configuration=confs, settings=yaml_settings)
    with open(_filename, "w") as w:
        w.write(str(phpy_yaml))

    if log_level > 0:
        print("")
        if settings.save_params:
            print(
                "Summary of calculation and parameters were written "
                'in "%s".' % _filename
            )
        else:
            print('Summary of calculation was written in "%s".' % _filename)
        _print_phonopy_end()
    sys.exit(0)


def _print_cells(phonon: Phonopy):
    """Show cells."""
    supercell = phonon.supercell
    unitcell = phonon.unitcell
    primitive = phonon.primitive
    p2p_map = primitive.p2p_map
    mapping = np.array([p2p_map[x] for x in primitive.s2p_map], dtype="int64")
    s_indep_atoms = phonon.symmetry.independent_atoms
    p_indep_atoms = mapping[s_indep_atoms]
    u2s_map = supercell.u2s_map
    print("-" * 30 + " primitive cell " + "-" * 30)
    print_cell(primitive, stars=p_indep_atoms)
    print("-" * 32 + " unit cell " + "-" * 33)  # 32 + 11 + 33 = 76
    u2u_map = supercell.u2u_map
    u_indep_atoms = [u2u_map[x] for x in s_indep_atoms]
    print_cell(unitcell, mapping=mapping[u2s_map], stars=u_indep_atoms)
    print(" super cell ".center(_LOG_WIDTH, "-"))
    print_cell(supercell, mapping=mapping, stars=s_indep_atoms)
    print("-" * _LOG_WIDTH)


def _print_settings(
    settings: PhonopySettings,
    phonon: Phonopy,
    is_primitive_axes_auto: bool,
    unitcell_filename: str | os.PathLike,
    load_phonopy_yaml: bool,
):
    """Show setting info."""
    primitive_matrix = phonon.primitive_matrix
    supercell_matrix = phonon.supercell_matrix
    interface_mode = phonon.calculator
    run_mode = settings.run_mode
    if interface_mode:
        print(f"Calculator interface: {interface_mode}")
    print(f'Crystal structure was read from "{unitcell_filename}".')
    if (
        settings.cell_filename is not None
        and settings.cell_filename != unitcell_filename
    ):
        print(f'("{settings.cell_filename}" was not used though specified.)')
    units = get_calculator_physical_units(interface_mode)
    print("Unit of length: %s" % units.length_unit)
    if _is_band_auto(settings) and not _auto_primitive_axes(settings.primitive_matrix):
        print("PRIMITIVE_AXES (--pa) is not used, because BAND = AUTO (--band auto)")
        print("chooses the primitive matrix automatically.")
    if run_mode == "band":
        if _is_band_auto(settings):
            print("Band structure mode (Auto)")
        else:
            print("Band structure mode")
    if run_mode == "mesh":
        print("Mesh sampling mode")
    if run_mode == "band_mesh":
        print("Band structure and mesh sampling mode")
    if run_mode == "anime":
        print("Animation mode")
    if run_mode == "modulation":
        print("Modulation mode")
    if run_mode == "irreps":
        print("Ir-representation mode")
    if run_mode == "qpoints":
        if settings.write_dynamical_matrices:
            print("QPOINTS mode (dynamical matrices written out)")
        else:
            print("QPOINTS mode")
    if (
        run_mode == "band" or run_mode == "mesh" or run_mode == "qpoints"
    ) and settings.is_group_velocity:  # noqa 129
        gv_delta_q = settings.group_velocity_delta_q
        if gv_delta_q is not None:  # REMOVE-AT-V5
            print("  With group velocity calculation (dq=%3.1e)" % gv_delta_q)
        else:
            print("")
    if settings.create_displacements or settings.random_displacements:
        if settings.use_pypolymlp:
            print("Pypolymlp displacements creation mode")
        else:
            print("Displacements creation mode")
        if settings.random_displacements is not None:
            print("  Random displacements")
        elif settings.create_displacements:
            print("  Systematic displacements")
        if not settings.is_plusminus_displacement == "auto":
            if settings.is_plusminus_displacement:
                print("  Plus Minus displacement: full plus minus directions")
            else:
                print("  Plus Minus displacement: only one direction")
        if not settings.is_diagonal_displacement:
            print("  Diagonal displacement: off")

        if settings.random_displacements is not None:
            rd = settings.random_displacements
            print(f"  Number of supercells with random displacements: {rd}")
            if settings.random_displacement_temperature is not None:
                print(
                    "  Temperatuere to generate random displacements: "
                    f"{settings.random_displacement_temperature}"
                )
            else:
                if settings.displacement_distance_max is None:
                    if settings.displacement_distance is not None:
                        print(
                            f"  Displacement distance: {settings.displacement_distance}"
                        )
                else:
                    if settings.displacement_distance is not None:
                        print(
                            "  Min displacement distance: "
                            f"{settings.displacement_distance}"
                        )
                    print(
                        "  Max displacement distance: "
                        f"{settings.displacement_distance_max}"
                    )
                    if settings.displacement_distance_sampling == "atom":
                        print("  Displacement distance drawn per atom: on")
            if settings.random_seed is not None:
                print("  Random seed: %d" % settings.random_seed)
        elif settings.displacement_distance is not None:
            print(f"Displacement distance: {settings.displacement_distance}")

    print("Settings:")
    if load_phonopy_yaml:
        if not settings.is_nac:
            print("  Non-analytical term correction (NAC): off")
    else:
        if settings.is_nac:
            print("  Non-analytical term correction (NAC): on")
            if settings.nac_q_direction is not None:
                print("  NAC q-direction: %s" % settings.nac_q_direction)
    if settings.fc_spg_symmetry:
        print("  Enforce space group symmetry to force constants: on")
    if load_phonopy_yaml:
        if not settings.fc_symmetry:
            print("  Force constants symmetrization: off")
    else:
        if settings.fc_symmetry:
            print("  Force constants symmetrization: on")
    if settings.symmetry_tolerance is not None:
        print("  Symmetry tolerance: %5.2e" % settings.symmetry_tolerance)
    if settings.is_symmetry_adapted:
        print("  Diagonalization by symmetry (SYMMETRY_ADAPTED): on")
    if run_mode == "mesh" or run_mode == "band_mesh":
        mesh = settings.mesh_numbers
        if isinstance(mesh, float):
            print("  Length for sampling mesh: %.1f" % mesh)
        elif mesh is not None:
            print("  Sampling mesh: %s" % np.array(mesh))
        if settings.is_thermal_properties:
            cutoff_freq = settings.cutoff_frequency
            if cutoff_freq is None:
                pass
            else:
                print(
                    "  - Phonon frequencies > %5.3f are used to calculate "
                    "thermal properties." % cutoff_freq
                )
            if settings.classical:
                print(
                    "  - Classical statistics are used to calculate"
                    " thermodynamic properties."
                )
        elif (
            settings.is_thermal_displacements
            or settings.is_thermal_displacement_matrices
        ):
            fmin = settings.min_frequency
            fmax = settings.max_frequency
            text = None
            if (fmin is not None) and (fmax is not None):
                text = "  - Phonon frequency from %5.3f to %5.3f" % (fmin, fmax)
                text += " are used to calculate\n"
                text += "    thermal displacements."
            elif (fmin is None) and (fmax is not None):
                text = "Phonon frequency < %5.3f" % fmax
                text = "  - %s are used to calculate thermal displacements." % text
            elif (fmin is not None) and (fmax is None):
                text = "Phonon frequency > %5.3f" % fmin
                text = "  - %s are used to calculate thermal displacements." % text
            if text:
                print(text)
    if (np.diag(np.diag(supercell_matrix)) - supercell_matrix).any():
        print("  Supercell matrix:")
        for v in supercell_matrix:
            print("    %s" % v)
    else:
        print("  Supercell: %s" % np.diag(supercell_matrix))
    if primitive_matrix is not None:
        # Drop round-off such as 5e-17 in spglib's transformation matrix, and -0.
        primitive_matrix = np.round(primitive_matrix, 10) + 0.0
    if is_primitive_axes_auto:
        print("  Primitive matrix (Auto):")
        assert primitive_matrix is not None
        for v in primitive_matrix:
            print("    %s" % v)
    elif primitive_matrix is not None:
        print("  Primitive matrix:")
        for v in primitive_matrix:
            print("    %s" % v)


def _get_pdos_indices(symmetry: Symmetry) -> list[list[int]]:
    """Return atomic indieces grouped by symmetry."""
    mapping = symmetry.map_atoms
    return [list(np.where(mapping == i)[0]) for i in symmetry.independent_atoms]


def _write_displacements_files_then_exit(
    phonon: Phonopy,
    settings: PhonopySettings,
    confs: dict,
    optional_structure_info: StructureInfo,
    log_level: int,
    disp_filename: str = "phonopy_disp.yaml",
):
    """Write supercells with displacements and displacement dataset.

    Note
    ----
    From phonopy v1.15.0, displacement dataset is written into
    phonopy_disp.yaml.

    """
    cells_with_disps = phonon.supercells_with_displacements
    assert cells_with_disps is not None
    additional_info = {"supercell_matrix": phonon.supercell_matrix}
    if phonon.unmerged_supercell is None:
        supercell = phonon.supercell
    else:
        supercell = phonon.unmerged_supercell
    write_supercells_with_displacements(
        phonon.calculator,
        supercell,
        cells_with_disps,
        optional_structure_info=optional_structure_info,
        additional_info=additional_info,
    )

    if log_level > 0:
        print(f'"{disp_filename}" and supercells have been created.')

    _finalize_phonopy(log_level, settings, confs, phonon, filename=disp_filename)


def _create_FORCE_SETS_from_settings(
    settings: PhonopySettings,
    cell_filename: str | None,
    symprec: float,
    log_level: int,
):
    """Create FORCE_SETS."""
    if settings.create_force_sets:
        filenames = settings.create_force_sets
        force_sets_zero_mode = False
    elif settings.create_force_sets_zero:
        filenames = settings.create_force_sets_zero
        force_sets_zero_mode = True
    else:
        print_error_message("Something wrong for parsing arguments.")
        sys.exit(0)

    if cell_filename is None:
        disp_filename_candidates = []
    else:
        disp_filename_candidates = [cell_filename]
    disp_filename_candidates += ["phonopy_disp.yaml", "disp.yaml"]

    disp_filenames = files_exist(
        disp_filename_candidates, log_level=log_level, is_any=True
    )
    disp_filename = disp_filenames[0]

    interface_mode = settings.calculator
    phpy_yaml = None
    if disp_filename != "disp.yaml":
        phpy_yaml = PhonopyYaml()
        phpy_yaml.read(disp_filename)
        if phpy_yaml.calculator is not None:
            interface_mode = phpy_yaml.calculator  # overwrite interface_mode
        units = get_calculator_physical_units(interface_mode)
        if phpy_yaml.physical_units is None:
            phpy_yaml.physical_units = units
        else:
            unit_keys = CalculatorPhysicalUnits.field_names()
            if all(
                getattr(units, key) == getattr(phpy_yaml.physical_units, key)
                for key in unit_keys
            ):
                phpy_yaml.physical_units = units

    files_exist(filenames, log_level=log_level)
    create_FORCE_SETS(
        interface_mode,
        filenames,
        phpy_yaml=phpy_yaml,
        symmetry_tolerance=symprec,
        force_sets_zero_mode=force_sets_zero_mode,
        disp_filename=disp_filename,
        save_params=settings.save_params,
        log_level=log_level,
    )


def _prepare_dataset_by_pypolymlp(
    phonon: Phonopy,
    settings: PhonopySettings,
    log_level: int,
) -> None:
    """Generate displacements and evaluate their forces by pypolymlp.

    The displacements are shaped by the same options as elsewhere
    (``--amplitude``, ``--amax``, ``--pm``, ``--rd``), with the same 'auto'
    plus-minus default: MLP forces are numerically cleaner than calculator
    ones, so there is no reason to force plus-minus pairs here. Only the
    displacement distance has its own default, 0.01, which suits the harmonic
    force constants an MLP is usually asked for.

    The effective distance and plus-minus choice are printed, because they are
    what shapes the supercells the MLP is about to be evaluated on.

    """
    distance = (
        0.01
        if settings.displacement_distance is None
        else (settings.displacement_distance)
    )
    is_plusminus = settings.is_plusminus_displacement
    number_of_snapshots = settings.random_displacements

    if log_level:
        if number_of_snapshots:
            print("Generate random displacements")
            if is_plusminus is True:
                print(
                    "  Twice of number of snapshots will be generated "
                    "for plus-minus displacements."
                )
        else:
            print("Generate displacements")
        if settings.displacement_distance_max is None:
            print(f"  Displacement distance: {_format_distance(distance)}")
        else:
            print(
                f"  Displacement distance: {_format_distance(distance)} - "
                f"{_format_distance(settings.displacement_distance_max)}"
            )
            if settings.displacement_distance_sampling == "atom":
                print("  Displacement distance drawn per atom: on")
        print(f"  Plus-minus displacements: {is_plusminus}")

    phonon.generate_displacements(
        distance=distance,
        is_plusminus=is_plusminus,
        max_distance=settings.displacement_distance_max,
        distance_sampling=settings.displacement_distance_sampling,
        number_of_snapshots=number_of_snapshots,
        random_seed=settings.random_seed,
        number_estimation_factor=settings.rd_number_estimation_factor,
    )
    assert phonon.supercells_with_displacements is not None

    if log_level and number_of_snapshots == "auto":
        print(
            "  Number of generated supercells with random displacements: "
            f"{len(phonon.supercells_with_displacements)}",
        )

    if log_level:
        print(
            f"Evaluate forces in {len(phonon.displacements)} supercells by pypolymlp",
            flush=True,
        )

    phonon.evaluate_mlp()


def _format_distance(distance: float) -> str:
    """Return a displacement distance without trailing zeros."""
    return f"{distance:.5f}".rstrip("0").rstrip(".")


def _get_force_constants_not_found_message(
    phonon: Phonopy,
    settings: PhonopySettings,
    phonopy_yaml_filename: str | os.PathLike | None,
) -> str:
    """Return message telling what was not found when force constants are missing.

    phonopy_yaml_filename is None unless the cell was read from a
    phonopy.yaml-like file. FORCE_SETS is not found when this is called,
    because forces found in it would have been used.

    """
    msg_list = []
    if settings.read_force_constants:
        msg_list.append(
            'Neither "FORCE_CONSTANTS" nor "force_constants.hdf5" was found.'
        )
    if phonon.dataset is None:
        msg_list += [
            'Displacement dataset was not found, and "FORCE_SETS" was not found.',
            'Supercells with displacements are generated by "phonopy-init -d".',
        ]
    elif phonopy_yaml_filename is None:
        msg_list.append('"FORCE_SETS" was not found.')
    else:
        msg_list.append(
            f'"{phonopy_yaml_filename}" has no forces, and "FORCE_SETS" was not found.'
        )
    msg_list += [
        "FORCE_SETS is created from the calculator outputs of the supercells with",
        'displacements by "phonopy-init -f", e.g., '
        '"phonopy-init -f disp-*/vasprun.xml".',
    ]
    return "\n".join(msg_list)


def _produce_force_constants(
    phonon: Phonopy,
    settings: PhonopySettings,
    confs: dict,
    log_level: int,
):
    """Calculate or read force constants.

    Return True if force constants are created.

    """
    if settings.use_pypolymlp:
        if settings.create_displacements or settings.random_displacements is not None:
            _prepare_dataset_by_pypolymlp(phonon, settings, log_level)
        else:
            if log_level:
                print(
                    "Use --rd or -d option for running phonon "
                    "calculations with pypolymlp."
                )

            _finalize_phonopy(log_level, settings, confs, phonon)

        if phonon.dataset is not None:
            mlp_eval_filename = "phonopy_mlp_eval_dataset.yaml"
            if log_level:
                print(
                    "Dataset generated using MLPs was written in "
                    f'"{mlp_eval_filename}".'
                )
            phonon.save(mlp_eval_filename)

    if forces_in_dataset(phonon.dataset):
        is_full_fc = settings.fc_spg_symmetry or settings.is_full_fc
        fc_calculator, fc_calculator_options = (
            _get_fc_calculator_and_options_from_settings(settings, log_level=log_level)
        )
        # A type-II dataset without an explicit fc-calculator is handled by
        # produce_force_constants, which falls back to symfc.
        produce_force_constants(
            phonon,
            fc_calculator=fc_calculator,
            fc_calculator_options=fc_calculator_options,
            symmetrize_fc=False,  # treated in _post_process_force_constants
            is_compact_fc=(not is_full_fc),
            log_level=log_level,
        )


def _get_fc_calculator_and_options_from_settings(
    settings: Settings, log_level: int = 0
) -> tuple[Literal["traditional", "symfc", "alm"] | None, str | None]:
    fc_calculator, fc_calculator_options = _get_fc_calculator_params(settings)

    try:
        fc_calculator = check_and_cast_fc_calculator_name(fc_calculator)
    except ForceConstantsCalculatorNotFoundError as e:
        print_error_message(str(e))
        if log_level:
            print_error()
        sys.exit(1)

    return fc_calculator, fc_calculator_options


def _prepare_pypolymlp(phonon: Phonopy, settings: PhonopySettings, log_level: int):
    """Load an existing polynomial MLP or develop one from the dataset.

    A dataset carrying forces is moved to mlp_dataset for training; a
    displacement-only dataset, or none at all, leaves an existing polymlp.yaml
    as the only source, which develop_or_load_pypolymlp tries first. A type-1
    dataset carrying forces is an error.

    """
    try:
        move_force_dataset_to_mlp_dataset(phonon)
        develop_or_load_pypolymlp(
            phonon, mlp_params=settings.mlp_params, log_level=log_level
        )
    except (
        PypolymlpDevelopmentError,
        PypolymlpFileNotFoundError,
        PypolymlpTrainingDatasetNotFoundError,
    ) as e:
        print_error_message(str(e))
        if log_level:
            print_error()
        sys.exit(1)


# REMOVE-AT-V5
def _run_MLPSSCHA(phonon: Phonopy, settings: PhonopySettings, log_level: int):
    if log_level:
        print(
            "------------------------------- SSCHA start "
            "--------------------------------"
        )

    assert phonon.mlp is not None
    sscha = MLPSSCHA(
        phonon,
        phonon.mlp,
        temperature=settings.random_displacement_temperature,
        number_of_snapshots=settings.random_displacements,
        max_iterations=settings.sscha_iterations,
        mesh=settings.mesh_numbers,
        random_seed=settings.random_seed,
        log_level=log_level,
    )
    fc_filenames: dict[int, str] = {}
    yaml_filename = ""
    for iter_num in sscha:
        ph = sscha.phonopy
        out_filename = ph.save(
            filename=f"phonopy_sscha_fc_{iter_num}.yaml",
            settings={
                "force_sets": False,
                "displacements": False,
                "force_constants": True,
            },
            compression=True,
        )
        fc_filenames[iter_num] = out_filename
        # Rewritten after every iteration, so that a run stopped part way
        # leaves the free energies it did reach.
        yaml_filename = write_sscha_yaml(sscha, fc_filenames)
        if log_level:
            # The initialization step has no free energy; see MLPSSCHA.history.
            if sscha.history and sscha.history[-1].iteration == iter_num:
                result = sscha.history[-1]
                print(
                    f"SSCHA free energy: {result.free_energy * 1000:.3f} "
                    f"+/- {result.free_energy_error * 1000:.3f} meV"
                )
            if iter_num == 0:
                print("Initial ", end="")
            else:
                print("SSCHA ", end="")
            print(f'force constants are written into "{out_filename}".')
            print("", flush=True)

    phonon.force_constants = ph.force_constants

    if log_level:
        print(f'SSCHA free energies are written into "{yaml_filename}".')
        print(
            "-------------------------------- SSCHA end "
            "---------------------------------"
        )


def _post_process_force_constants(
    phonon: Phonopy, settings: PhonopySettings, log_level: int, load_phonopy_yaml: bool
):
    assert phonon.force_constants is not None

    units = get_calculator_physical_units(phonon.calculator)
    p2s_map = phonon.primitive.p2s_map
    fc_unit = units.force_constants_unit

    # REMOVE-AT-V5
    # Impose cutoff radius on force constants
    cutoff_radius = settings.cutoff_radius
    if cutoff_radius:
        phonon.set_force_constants_zero_with_radius(cutoff_radius)

    # This enforces space group symmetry to force constants.
    # The force constants are supposed to be read from a file since otherwise
    # the force constants are considered to follow space group symmetry.
    if settings.fc_spg_symmetry:
        if log_level:
            print("Force constants are symmetrized by space group operations.")
            print("This may take some time...")
        phonon.symmetrize_force_constants_by_space_group()
        if not load_phonopy_yaml:
            write_FORCE_CONSTANTS(
                phonon.force_constants, filename="FORCE_CONSTANTS_SPG"
            )
            if log_level:
                print(
                    "Symmetrized force constants are written into "
                    '"FORCE_CONSTANTS_SPG".'
                )

    # Impose symmetry to force constants
    # For phonopy-load, symfc projector is used otherwise traditional symmetrization.
    fc_calculator, _ = _get_fc_calculator_and_options_from_settings(
        settings, log_level=log_level
    )
    if settings.fc_symmetry:
        if fc_calculator == "traditional":
            phonon.symmetrize_force_constants(use_symfc_projector=False)
        elif fc_calculator is None:
            phonon.symmetrize_force_constants(use_symfc_projector=load_phonopy_yaml)

    # Write FORCE_CONSTANTS
    if settings.write_force_constants:
        if settings.is_hdf5 or settings.writefc_format == "hdf5":
            fc_unit = units.force_constants_unit
            write_force_constants_to_hdf5(
                phonon.force_constants,
                p2s_map=p2s_map,
                physical_unit=fc_unit,
                compression=settings.hdf5_compression,
            )
            if log_level:
                print('Force constants are written into "force_constants.hdf5".')
        else:
            fc = phonon.force_constants
            write_FORCE_CONSTANTS(fc, p2s_map=p2s_map)
            if log_level:
                print('Force constants are written into "FORCE_CONSTANTS".')
                print("  Array shape of force constants is %s." % str(fc.shape))
                if fc.shape[0] != fc.shape[1]:
                    print("  Use --full-fc option for full array of force constants.")

    if log_level:
        print("")


def _create_random_displacements_at_finite_temperature(
    phonon: Phonopy,
    settings: PhonopySettings,
    confs: dict,
    optional_structure_info: StructureInfo,
    log_level: int,
):
    if log_level:
        print(
            "Generate random displacements at "
            f"T={settings.random_displacement_temperature}."
        )

    default_disp_filename = "phonopy_disp.yaml"
    if file_exists(default_disp_filename, log_level=log_level, is_any=True):
        if log_level:
            print(
                f'"{default_disp_filename}" is already existing in the '
                "current directory."
            )
            disp_filename = "phonopy_rd_disp.yaml"
            if file_exists(disp_filename, log_level=log_level, is_any=True):
                print(
                    f'"{disp_filename}" is already existing in the current directory.'
                )
                print(f'Please rename "{default_disp_filename}" or "{disp_filename}".')
                print_error()
                sys.exit(1)
            print(
                f"Random displacements at T={settings.random_displacement_temperature} "
                "were not generated."
            )
            print(
                f'Please rename "{disp_filename}" to "{default_disp_filename}" '
                "when using"
            )
            print("generated displacements.")
            print("")
    else:
        disp_filename = default_disp_filename

    phonon.generate_displacements(
        number_of_snapshots=settings.random_displacements,
        random_seed=settings.random_seed,
        temperature=settings.random_displacement_temperature,
        cutoff_frequency=settings.cutoff_frequency,
        exclude_gamma_acoustic=settings.exclude_gamma_acoustic,
    )

    if log_level:
        assert phonon.random_displacements is not None
        rd_comm_points = phonon.random_displacements.qpoints
        rd_integrated_modes = phonon.random_displacements.integrated_modes
        rd_frequencies = phonon.random_displacements.frequencies
        print(
            "Sampled q-points for generating displacements "
            "(number of integrated modes):"
        )
        for q, integrated_modes, freqs in zip(
            rd_comm_points, rd_integrated_modes, rd_frequencies, strict=True
        ):
            print(f"{q} ({integrated_modes.sum()})")
            if log_level > 1:
                print("  ", " ".join([f"{f:.3f}" for f in freqs]))
        if np.prod(rd_integrated_modes.shape) - rd_integrated_modes.sum() != 3:
            msg_lines = [
                "*************************************************************",
                "Tiny frequencies can induce unexpectedly large displacements.",
                "Please check force constants symmetry, e.g., --symfc option. ",
                "*************************************************************",
            ]
            print("\n".join(msg_lines))
        if log_level < 2:
            print('Phonon frequencies can be shown by "-v" option.')
        print()

    _write_displacements_files_then_exit(
        phonon,
        settings,
        confs,
        optional_structure_info,
        log_level,
        disp_filename=disp_filename,
    )


def store_nac_params(
    phonon: Phonopy,
    settings: Settings,
    phpy_yaml: PhonopyYaml | None,
    unitcell_filename: str | os.PathLike,
    log_level: int,
    nac_factor: float | None = None,
):
    """Calculate or read NAC params."""
    if nac_factor is None:
        units = get_calculator_physical_units(phonon.calculator)
        _nac_factor = units.nac_factor
    else:
        _nac_factor = nac_factor

    if phpy_yaml is None:
        phpy_yaml_nac_params = None
    else:
        phpy_yaml_nac_params = phpy_yaml.nac_params
    nac_params = get_nac_params(
        primitive=phonon.primitive,
        nac_params=phpy_yaml_nac_params,
        nac_params_source=unitcell_filename,
        log_level=log_level,
    )

    if nac_params is not None:
        if "factor" not in nac_params or nac_params["factor"] is None:
            nac_params["factor"] = _nac_factor
        if settings.nac_method is not None:
            nac_params["method"] = settings.nac_method
        phonon.nac_params = nac_params
        if log_level:
            dm = phonon.dynamical_matrix
            if dm is not None:
                if isinstance(dm, DynamicalMatrixNAC):
                    dm.show_nac_message()
                print("")

        if log_level > 1:
            print("-" * 27 + " Dielectric constant " + "-" * 28)
            for v in nac_params["dielectric"]:
                print("         %12.7f %12.7f %12.7f" % tuple(v))
            print("-" * 26 + " Born effective charges " + "-" * 26)
            symbols = phonon.primitive.symbols
            for i, (z, s) in enumerate(zip(nac_params["born"], symbols, strict=True)):
                for j, v in enumerate(z):
                    if j == 0:
                        text = "%5d %-2s" % (i + 1, s)
                    else:
                        text = "        "
                    print("%s %12.7f %12.7f %12.7f" % ((text,) + tuple(v)))
            print("-" * _LOG_WIDTH)


def _run_qpoints(phonon: Phonopy, settings: PhonopySettings, log_level: int) -> None:
    """Run q-points mode calculation."""
    if settings.read_qpoints:
        q_points = parse_QPOINTS()
        if log_level:
            print("Frequencies at q-points given by QPOINTS:")
    elif settings.qpoints is not None:
        q_points = settings.qpoints
        if log_level:
            print("Q-points that will be calculated at:")
            for q in q_points:
                print("    %s" % q)
    else:
        print_error_message("Q-points are not properly specified.")
        if log_level:
            print_error()
        sys.exit(1)
    phonon.run_qpoints(
        q_points,
        with_eigenvectors=settings.is_eigenvectors,
        with_group_velocities=settings.is_group_velocity,
        with_dynamical_matrices=settings.write_dynamical_matrices,
        nac_q_direction=settings.nac_q_direction,
    )
    if settings.is_hdf5 or settings.qpoints_format == "hdf5":
        phonon.write_hdf5_qpoints_phonon(compression=settings.hdf5_compression)
    else:
        phonon.write_yaml_qpoints_phonon()


def _run_band_structure(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run band structure calculation."""
    run_mode = settings.run_mode
    npoints = settings.band_points if settings.band_points is not None else 51
    band_paths = settings.band_paths
    assert band_paths is not None

    if _is_band_auto(settings):
        print("SeeK-path is used to generate band paths.")
        print("  About SeeK-path https://seekpath.readthedocs.io/ (citation there-in)")
        is_legacy_plot = False
        bands, labels, path_connections = get_band_qpoints_by_seekpath(
            phonon.primitive,
            npoints,
            is_const_interval=settings.is_band_const_interval,
        )
    else:
        if isinstance(band_paths, str):
            if log_level:
                print_error_message(f'Incorrect band paths "{band_paths}" specified.')
            print_error()
            sys.exit(1)
        is_legacy_plot = settings.is_legacy_plot
        if settings.is_band_const_interval:
            reclat = np.linalg.inv(phonon.primitive.cell)
            bands = get_band_qpoints(band_paths, npoints=npoints, rec_lattice=reclat)
        else:
            bands = get_band_qpoints(band_paths, npoints=npoints)
        path_connections = []
        for paths in band_paths:
            path_connections += [True] * (len(paths) - 2)
            path_connections.append(False)
        labels = settings.band_labels

    if log_level:
        print("Reciprocal space paths in reduced coordinates:")
        for band in bands:
            print(
                "[%6.3f %6.3f %6.3f] --> [%6.3f %6.3f %6.3f]"
                % (tuple(band[0]) + tuple(band[-1])),
                end="",
            )
            if settings.is_band_const_interval:
                print(f"   ({len(band)} points)")
            else:
                print("")

    phonon.run_band_structure(
        bands,
        with_eigenvectors=settings.is_eigenvectors,
        with_group_velocities=settings.is_group_velocity,
        is_band_connection=settings.is_band_connection,
        path_connections=path_connections,
        labels=labels,
        is_legacy_plot=is_legacy_plot,
    )

    interface_mode = phonon.calculator
    if interface_mode is None:
        comment = None
    else:
        units = get_calculator_physical_units(interface_mode)
        comment = {"calculator": interface_mode, "length_unit": units.length_unit}

    if settings.is_hdf5 or settings.band_format == "hdf5":
        phonon.write_hdf5_band_structure(
            comment=comment, compression=settings.hdf5_compression
        )
    else:
        phonon.write_yaml_band_structure(comment=comment)

    if plot_conf["plot_graph"] and run_mode != "band_mesh":
        plot = phonon.plot_band_structure()
        if plot_conf["save_graph"]:
            plot.savefig("band.pdf")
            if log_level:
                print('Plot has been saved to "band.pdf".')
        else:
            plot.show()


def _init_mesh_sampling(
    phonon: Phonopy, settings: PhonopySettings, log_level: int
) -> None:
    """Initialise mesh sampling and run the mesh if not using iter_mesh."""
    mesh_numbers = settings.mesh_numbers if settings.mesh_numbers is not None else 50.0
    mesh_shift = settings.mesh_shift
    t_symmetry = settings.is_time_reversal_symmetry
    q_symmetry = settings.is_mesh_symmetry
    is_gamma_center = settings.is_gamma_center

    if settings.is_thermal_displacements or settings.is_thermal_displacement_matrices:
        if settings.cutoff_frequency is not None:
            if log_level:
                print_error_message(
                    "Use FMIN (--fmin) instead of CUTOFF_FREQUENCY (--cutoff-freq)."
                )
                print_error()
            sys.exit(1)
        if settings.min_frequency is not None and settings.min_frequency < 0:
            if log_level:
                print_error_message(
                    "FMIN (--fmin) has to be 0 or larger for thermal displacements, "
                    f"but {settings.min_frequency} was given."
                )
                print_error()
            sys.exit(1)
        phonon.init_mesh(
            mesh=mesh_numbers,
            shift=mesh_shift,
            is_time_reversal=t_symmetry,
            is_mesh_symmetry=q_symmetry,
            with_eigenvectors=settings.is_eigenvectors,
            is_gamma_center=is_gamma_center,
            use_iter_mesh=True,
        )
        if log_level:
            print("Mesh numbers: %s" % phonon.mesh_numbers)
    else:
        phonon.init_mesh(
            mesh=mesh_numbers,
            shift=mesh_shift,
            is_time_reversal=t_symmetry,
            is_mesh_symmetry=q_symmetry,
            with_eigenvectors=settings.is_eigenvectors,
            with_group_velocities=settings.is_group_velocity,
            is_gamma_center=is_gamma_center,
        )
        assert isinstance(phonon.mesh, Mesh)
        assert phonon.mesh is not None
        assert phonon.mesh_numbers is not None
        if log_level:
            print(f"Mesh numbers: {phonon.mesh_numbers}")
            weights = phonon.mesh.weights
            if q_symmetry:
                print(
                    "Number of irreducible q-points on sampling mesh: "
                    "%d/%d" % (weights.shape[0], np.prod(phonon.mesh_numbers))
                )
            else:
                print("Number of q-points on sampling mesh: %d" % weights.shape[0])
            print("Calculating phonons on sampling mesh...")
        phonon.mesh.run()
        if settings.write_mesh:
            if settings.is_hdf5 or settings.mesh_format == "hdf5":
                phonon.write_hdf5_mesh(compression=settings.hdf5_compression)
            else:
                phonon.write_yaml_mesh()


def _run_thermal_properties(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run thermal properties calculation."""
    if log_level:
        print("Calculating thermal properties...")
    phonon.run_thermal_properties(
        t_min=settings.min_temperature,
        t_max=settings.max_temperature,
        t_step=settings.temperature_step,
        cutoff_frequency=settings.cutoff_frequency,
        pretend_real=settings.pretend_real,
        band_indices=settings.band_indices,  # REMOVE-AT-V5
        classical=settings.classical,
        exclude_gamma_acoustic=settings.exclude_gamma_acoustic,
    )
    phonon.write_yaml_thermal_properties()
    if log_level:
        assert phonon.thermal_properties is not None
        cutoff_freq = phonon.thermal_properties.cutoff_frequency
        cutoff_freq /= get_physical_units().THzToEv
        print("Cutoff frequency: %.5f" % cutoff_freq)
        if phonon.thermal_properties.exclude_gamma_acoustic:
            print(
                "The three acoustic modes at Gamma are excluded from the sums "
                "(EXCLUDE_GAMMA_ACOUSTIC)."
            )
        num_ignored_modes = (
            phonon.thermal_properties.number_of_modes
            - phonon.thermal_properties.number_of_integrated_modes
        )
        print(
            "Number of phonon frequencies less than cutoff "
            "frequency: %d/%d"
            % (num_ignored_modes, phonon.thermal_properties.number_of_modes)
        )
        print(
            "#%11s %15s%15s%15s%15s"
            % ("T [K]", "F [kJ/mol]", "S [J/K/mol]", "C_v [J/K/mol]", "E [kJ/mol]")
        )
        tp = phonon.thermal_properties
        assert tp is not None
        temps = tp.temperatures
        fe = tp.free_energy
        entropy = tp.entropy
        heat_capacity = tp.heat_capacity
        for T, F, S, CV in zip(temps, fe, entropy, heat_capacity, strict=True):
            print(("%12.3f " + "%15.7f" * 4) % (T, F, S, CV, F + T * S / 1000))
    if plot_conf["plot_graph"]:
        plot = phonon.plot_thermal_properties()
        if plot_conf["save_graph"]:
            plot.savefig("thermal_properties.pdf")
            if log_level:
                print('Plot has been saved to "thermal_properties.pdf".')
        else:
            plot.show()


def _run_thermal_displacements(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run thermal displacements calculation."""
    p_direction = settings.projection_direction
    if log_level and p_direction is not None:
        c_direction = np.dot(p_direction, phonon.primitive.cell)
        c_direction /= np.linalg.norm(c_direction)
        print(
            "Projection direction: [%6.3f %6.3f %6.3f] (fractional)"
            % tuple(p_direction)
        )
        print(
            "                      [%6.3f %6.3f %6.3f] (Cartesian)" % tuple(c_direction)
        )
    if log_level:
        print("Calculating thermal displacements...")
    phonon.run_thermal_displacements(
        t_min=settings.min_temperature,
        t_max=settings.max_temperature,
        t_step=settings.temperature_step,
        direction=p_direction,
        freq_min=settings.min_frequency,
        freq_max=settings.max_frequency,
        exclude_gamma_acoustic=settings.exclude_gamma_acoustic,
    )
    if log_level and settings.exclude_gamma_acoustic:
        print(
            "The three acoustic modes at Gamma are excluded from the sums "
            "(EXCLUDE_GAMMA_ACOUSTIC)."
        )
    phonon.write_yaml_thermal_displacements()
    if plot_conf["plot_graph"]:
        plot = phonon.plot_thermal_displacements(plot_conf["with_legend"])
        if plot_conf["save_graph"]:
            plot.savefig("thermal_displacement.pdf")
            if log_level:
                print('Plot has been saved to "thermal_displacement.pdf".')
        else:
            plot.show()


def _run_thermal_displacement_matrices(
    phonon: Phonopy, settings: PhonopySettings, log_level: int
) -> None:
    """Run thermal displacement matrices calculation."""
    if log_level:
        print("Calculating thermal displacement matrices...")
    t_cif = settings.thermal_displacement_matrix_temperature
    temperatures = [t_cif] if t_cif is not None else None
    phonon.run_thermal_displacement_matrices(
        t_step=settings.temperature_step,
        t_max=settings.max_temperature,
        t_min=settings.min_temperature,
        temperatures=temperatures,
        freq_min=settings.min_frequency,
        freq_max=settings.max_frequency,
        exclude_gamma_acoustic=settings.exclude_gamma_acoustic,
    )
    if log_level and settings.exclude_gamma_acoustic:
        print(
            "The three acoustic modes at Gamma are excluded from the sums "
            "(EXCLUDE_GAMMA_ACOUSTIC)."
        )
    phonon.write_yaml_thermal_displacement_matrices()
    if t_cif is not None:
        phonon.write_thermal_displacement_matrix_to_cif(0)


def _run_projected_dos(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run projected DOS calculation."""
    run_mode = settings.run_mode
    p_direction = settings.projection_direction
    if log_level and p_direction is not None and not settings.xyz_projection:
        c_direction = np.dot(p_direction, phonon.primitive.cell)
        c_direction /= np.linalg.norm(c_direction)
        print(
            "Projection direction: [%6.3f %6.3f %6.3f] (fractional)"
            % tuple(p_direction)
        )
        print(
            "                      [%6.3f %6.3f %6.3f] (Cartesian)" % tuple(c_direction)
        )
    if log_level and phonon.primitive.mixture_weights is not None:
        print("Projected DOS is scaled by per-atom site-mixture concentration weights.")
    if log_level:
        print("Calculating projected DOS...")
    phonon.run_projected_dos(
        sigma=settings.sigma,
        freq_min=settings.min_frequency,
        freq_max=settings.max_frequency,
        freq_pitch=settings.frequency_pitch,
        use_tetrahedron_method=settings.is_tetrahedron_method,
        direction=p_direction,
        xyz_projection=settings.xyz_projection,
        symmetrize_tetrahedra=settings.symmetrize_tetrahedra,
    )
    phonon.write_projected_dos()
    if plot_conf["plot_graph"] and run_mode != "band_mesh":
        _pdos_indices, legend = _get_pdos_indices_and_legend(settings, phonon)
        plot = phonon.plot_projected_dos(pdos_indices=_pdos_indices, legend=legend)
        if plot_conf["save_graph"]:
            plot.savefig("projected_dos.pdf")
            if log_level:
                print('Plot has been saved to "projected_dos.pdf".')
        else:
            plot.show()


def _run_total_dos(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run total DOS calculation."""
    run_mode = settings.run_mode
    if log_level and phonon.primitive.mixture_weights is not None:
        print("Total DOS is NOT scaled by site-mixture concentration weights.")
    phonon.run_total_dos(
        sigma=settings.sigma,
        freq_min=settings.min_frequency,
        freq_max=settings.max_frequency,
        freq_pitch=settings.frequency_pitch,
        use_tetrahedron_method=settings.is_tetrahedron_method,
        symmetrize_tetrahedra=settings.symmetrize_tetrahedra,
    )
    if log_level:
        print("Calculating DOS...")
    if settings.fits_Debye_model:
        phonon.total_dos.run_debye_frequency()
        if log_level:
            print("Debye frequency: %10.5f" % phonon.total_dos.debye_frequency)
    phonon.write_total_dos()
    if plot_conf["plot_graph"] and run_mode != "band_mesh":
        plot = phonon.plot_total_dos()
        if plot_conf["save_graph"]:
            plot.savefig("total_dos.pdf")
            if log_level:
                print('Plot has been saved to "total_dos.pdf".')
        else:
            plot.show()


def _run_moment(phonon: Phonopy, settings: PhonopySettings, log_level: int) -> None:
    """Run phonon moment calculation."""
    freq_min = settings.min_frequency
    freq_max = settings.max_frequency
    if log_level:
        text = "Calculating moment of phonon states distribution"
        if freq_min is None and freq_max is None:
            text += "..."
        elif freq_min is None and freq_max is not None:
            text += "\nbelow frequency %.3f..." % freq_max
        elif freq_min is not None and freq_max is None:
            text += "\nabove frequency %.3f..." % freq_min
        else:
            text += "\nbetween frequencies %.3f and %.3f..." % (freq_min, freq_max)
        print(text)
        print("")
        print("Order|   Total   |   Projected to atoms")
    if settings.moment_order is not None:
        orders = [settings.moment_order]
    else:
        orders = list(range(3))
    for i in orders:
        total_moment = phonon.run_moment(
            order=i, freq_min=freq_min, freq_max=freq_max, is_projection=False
        ).moment
        text = " %3d |%10.5f | " % (i, total_moment)
        moments = phonon.run_moment(
            order=i, freq_min=freq_min, freq_max=freq_max, is_projection=True
        ).moment
        assert isinstance(moments, np.ndarray)
        for m in moments:
            text += "%10.5f " % m
        print(text)


def _run_mesh(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run mesh sampling mode calculation."""
    run_mode = settings.run_mode
    _init_mesh_sampling(phonon, settings, log_level)

    if settings.is_thermal_properties:
        _run_thermal_properties(phonon, settings, plot_conf, log_level)
    elif settings.is_thermal_displacements:
        _run_thermal_displacements(phonon, settings, plot_conf, log_level)
    elif settings.is_thermal_displacement_matrices:
        _run_thermal_displacement_matrices(phonon, settings, log_level)
    elif settings.pdos_indices is not None:
        _run_projected_dos(phonon, settings, plot_conf, log_level)
    elif (plot_conf["plot_graph"] or settings.is_dos_mode) and not _is_pdos_auto(
        settings
    ):
        _run_total_dos(phonon, settings, plot_conf, log_level)
    elif settings.is_moment:
        _run_moment(phonon, settings, log_level)

    if (
        run_mode == "band_mesh"
        and plot_conf["plot_graph"]
        and not settings.is_thermal_properties
        and not settings.is_thermal_displacements
        and not settings.is_thermal_displacement_matrices
        and not settings.is_thermal_distances
    ):
        if settings.pdos_indices is not None:
            _pdos_indices, legend = _get_pdos_indices_and_legend(settings, phonon)
            plot = phonon.plot_band_structure_and_dos(pdos_indices=_pdos_indices)
        else:
            plot = phonon.plot_band_structure_and_dos()
        if plot_conf["save_graph"]:
            plot.savefig("band_dos.pdf")
            if log_level:
                print('Plot has been saved to "band_dos.pdf".')
        else:
            plot.show()


def _run_animation(phonon: Phonopy, settings: PhonopySettings, log_level: int) -> None:
    """Run animation mode calculation."""
    anime_type = settings.anime_type
    if anime_type == "v_sim":
        q_point = settings.anime_qpoint
        assert q_point is not None
        amplitude = settings.anime_amplitude
        fname_out = phonon.write_animation(
            q_point=q_point, anime_type="v_sim", amplitude=amplitude
        )
        if log_level:
            print("Animation type: v_sim")
            print("q-point: [%6.3f %6.3f %6.3f]" % tuple(q_point))
    else:
        amplitude = settings.anime_amplitude
        band_index = settings.anime_band_index
        division = settings.anime_division
        shift = settings.anime_shift
        fname_out = phonon.write_animation(
            anime_type=anime_type,
            band_index=band_index,
            amplitude=amplitude,
            num_div=division,
            shift=shift,
        )
        if log_level:
            print("Animation type: %s" % anime_type)
            print("amplitude: %f" % amplitude)
            if anime_type != "jmol":
                print("band index: %d" % band_index)
                print("Number of images: %d" % division)
    if log_level:
        print('Animation was written in "%s". ' % fname_out)


def _run_modulation(phonon: Phonopy, settings: PhonopySettings, log_level: int) -> None:
    """Run modulation mode calculation."""
    mod_setting = settings.modulation
    assert mod_setting is not None
    phonon_modes = mod_setting["modulations"]
    dimension = mod_setting["dimension"]
    num_band = len(phonon.primitive) * 3

    if log_level:
        if len(phonon_modes) == 1:
            print("Modulated structure with %s multiplicity was created." % dimension)
        else:
            print("Modulated structures with %s multiplicity were created." % dimension)

    error_indices = []
    for i, ph_mode in enumerate(phonon_modes):
        if ph_mode[1] < 0 or ph_mode[1] >= num_band:
            error_indices.append(i)
        if log_level:
            text = "%d: q=%s, band index=%d, amplitude=%f" % (
                i + 1,
                ph_mode[0],
                ph_mode[1] + 1,
                ph_mode[2],
            )
            if len(ph_mode) > 3:
                text += ", phase=%f" % ph_mode[3]
            print(text)

    if error_indices:
        if log_level:
            lines = [
                "Band index of modulation %d is out of range." % (i + 1)
                for i in error_indices
            ]
            print_error_message("\n".join(lines))
        print_error()
        sys.exit(1)

    phonon.run_modulations(
        dimension,
        phonon_modes,
        nac_q_direction=settings.nac_q_direction,
    )
    phonon.write_modulations()
    phonon.write_yaml_modulations()


def _run_irreps(phonon: Phonopy, settings: PhonopySettings, log_level: int) -> None:
    """Run irreducible representations calculation."""
    irreps_q_point = settings.irreps_q_point
    assert irreps_q_point is not None
    irreps = phonon.run_irreps(
        irreps_q_point,
        is_little_cogroup=settings.is_little_cogroup,
        nac_q_direction=settings.nac_q_direction,
        degeneracy_tolerance=settings.irreps_tolerance,
        symmetry_adapted=settings.irreps_symmetry_adapted,  # REMOVE-AT-V5
    )
    if log_level and irreps.is_symmetry_adapted:
        print(
            "Degenerate bands are determined from the representation of the "
            "little group of q (SYMMETRY_ADAPTED)."
        )
    phonon.show_irreps(settings.show_irreps)
    phonon.write_yaml_irreps(settings.show_irreps)


def _run_calculation(
    phonon: Phonopy, settings: PhonopySettings, plot_conf: dict, log_level: int
) -> None:
    """Run phonon calculations."""
    run_mode = settings.run_mode

    if run_mode == "qpoints":
        _run_qpoints(phonon, settings, log_level)

    if run_mode in ("band", "band_mesh"):
        _run_band_structure(phonon, settings, plot_conf, log_level)

    if run_mode in ("mesh", "band_mesh"):
        _run_mesh(phonon, settings, plot_conf, log_level)
    elif run_mode == "anime":
        _run_animation(phonon, settings, log_level)
    elif run_mode == "modulation":
        _run_modulation(phonon, settings, log_level)
    elif run_mode == "irreps":
        _run_irreps(phonon, settings, log_level)


def _start_phonopy(load_phonopy_yaml: bool = False, mode: str | None = None):
    """Parse arguments and set some basic parameters."""
    # REMOVE-AT-V5: the parsers no longer return deprecated option names.
    if mode == "collect":
        parser, deprecated = get_collect_parser()
        args = parser.parse_args()
        resolve_collect_args(args, parser)
    elif mode == "symmetry":
        parser, deprecated = get_symmetry_parser()
        args = parser.parse_args()
        resolve_symmetry_args(args)
    else:
        parser, deprecated = get_parser(load_phonopy_yaml=load_phonopy_yaml)
        args = parser.parse_args()

    # Set log level. `is_check_symmetry` (phonopy-init only) and
    # `is_graph_save` (phonopy only) live on different parsers after the
    # v4 CLI split, so look them up defensively.
    log_level = 1
    if args.verbose:
        log_level = 2
    if args.quiet or getattr(args, "is_check_symmetry", False):
        log_level = 0
    if args.log_level is not None:
        log_level = args.log_level

    is_graph_save = getattr(args, "is_graph_save", False)
    if is_graph_save or getattr(args, "is_graph_plot", False):
        require_matplotlib()

    if is_graph_save:
        import matplotlib

        matplotlib.use("Agg")

    # Show phonopy logo
    if log_level:
        _print_phonopy()

        # Rust (phonors) is the default backend in v4. Only report OpenMP
        # threads when --legacy-backend was requested and the C extension
        # is available; otherwise report rayon threads from phonors.
        # REMOVE-AT-V5
        use_legacy = getattr(args, "use_legacy_backend", False)
        if use_legacy and have_c_ext():
            max_threads = c_omp_max_threads()
            if max_threads > 0:
                print(f"Compiled with OpenMP support (max {max_threads} threads).")
        else:
            rust_threads = rust_rayon_max_threads()
            if rust_threads > 0:
                print(f"Rust backend (phonors) using rayon ({rust_threads} threads).")

        if load_phonopy_yaml:
            print("Running in phonopy.load mode.")
        print("Python version %d.%d.%d" % sys.version_info[:3])
        print(f"Spglib version {spglib.spg_get_version()}")  # type: ignore

        print("")

        if deprecated:  # REMOVE-AT-V5
            show_deprecated_option_warnings(deprecated)
        if getattr(args, "use_rust", False):  # REMOVE-AT-V5
            message = (
                "WARNING: --rust is deprecated and will be removed in phonopy v5.0. "
                "It has no effect, because the Rust backend is the default. Remove "
                "--rust from the command."
            )
            print(textwrap.fill(message, width=_LOG_WIDTH))
            print("")

    return args, log_level


def _read_phonopy_settings(
    args, load_phonopy_yaml: bool, log_level: int
) -> tuple[PhonopySettings, dict, str | None]:
    """Read phonopy settings.

    Returns
    -------
    tuple
        settings : PhonopySettings
            Configurations set by user to run phonopy.
        confs : dict
            Raw phonopy configurations in str (value) for each configuration
            tag (key).
        cell_filename : str
            Filename that contains crystal structure information. When
            unspecified in command line tool, this is None.

    """
    conf_filename = None
    cell_filename = None

    if load_phonopy_yaml:
        if args.conf_filename:
            conf_filename = args.conf_filename
            phonopy_conf_parser = PhonopyConfParser(
                filename=args.conf_filename,
                args=args,
                load_phonopy_yaml=True,
            )
        else:
            phonopy_conf_parser = PhonopyConfParser(args=args, load_phonopy_yaml=True)
        if len(args.filename) > 0:
            file_exists(args.filename[0], log_level=log_level)
            cell_filename = args.filename[0]
        else:
            cell_filename = phonopy_conf_parser.settings.cell_filename
    else:
        if len(args.filename) > 0:
            file_exists(args.filename[0], log_level=log_level)
            if is_file_phonopy_yaml(args.filename[0]):
                phonopy_conf_parser = PhonopyConfParser(
                    args=args, load_phonopy_yaml=False
                )
                cell_filename = args.filename[0]
            else:
                conf_filename = args.filename[0]
                phonopy_conf_parser = PhonopyConfParser(
                    filename=args.filename[0],
                    args=args,
                    load_phonopy_yaml=False,
                )
                cell_filename = phonopy_conf_parser.settings.cell_filename
        else:
            phonopy_conf_parser = PhonopyConfParser(args=args, load_phonopy_yaml=False)
            cell_filename = phonopy_conf_parser.settings.cell_filename

    confs = phonopy_conf_parser.confs.copy()
    settings = phonopy_conf_parser.settings

    if log_level > 0 and conf_filename is not None:
        print(f'"{conf_filename}" was read as phonopy configuration file.')

    return settings, confs, cell_filename


def _is_band_auto(settings):
    """Check whether automatic band paths setting or not."""
    return isinstance(settings.band_paths, str) and settings.band_paths == "auto"


def _is_pdos_auto(settings):
    """Check whether automatic PDOS setting or not."""
    return settings.pdos_indices == "auto"


def _get_pdos_indices_and_legend(
    settings: PhonopySettings, phonon: Phonopy
) -> tuple[list, list]:
    """Return pdos_indices and legend from settings."""
    pdos_indices = settings.pdos_indices
    assert pdos_indices is not None
    if settings.xyz_projection:
        legend = []
        if _is_pdos_auto(settings):
            pdos_indices = _get_pdos_indices(phonon.primitive_symmetry)
        _pdos_indices = []
        for index_set in pdos_indices:
            xyz_set = []
            for idx in index_set:
                xyz_set += list(range(idx * 3, (idx + 1) * 3))
            xyz_set = np.array(xyz_set)
            legend.append(xyz_set + 1)
            _pdos_indices.append(xyz_set)
    elif _is_pdos_auto(settings):
        _pdos_indices = _get_pdos_indices(phonon.primitive_symmetry)
        legend = [phonon.primitive.symbols[x[0]] for x in _pdos_indices]
    else:
        legend = [np.array(x) + 1 for x in pdos_indices]
        _pdos_indices = pdos_indices
    return _pdos_indices, legend


def _auto_primitive_axes(primitive_matrix) -> bool:
    """Return whether the primitive matrix is chosen automatically.

    None means that the primitive matrix was given neither by the
    settings nor by phonopy.yaml. Phonopy then chooses it as with "auto".

    """
    return primitive_matrix is None or (
        isinstance(primitive_matrix, str) and primitive_matrix == "auto"
    )


def _get_fc_calculator_params(settings) -> tuple[str | None, str | None]:
    """Return fc_calculator and fc_calculator_params from settings."""
    fc_calculator = None
    if settings.fc_calculator is not None:
        if settings.fc_calculator.lower() in fc_calculator_names:
            fc_calculator = settings.fc_calculator.lower()

    fc_calculator_options = None
    if settings.fc_calculator_options is not None:
        fc_calculator_options = settings.fc_calculator_options

    return fc_calculator, fc_calculator_options


def _show_deprecated_settings(
    settings: PhonopySettings,
    confs: dict,
    args: argparse.Namespace | PhonopyMockArgs,
) -> None:
    """Show warnings for deprecated settings given by options or tags.

    They are printed, because the command does not show DeprecationWarning
    by default. A deprecated tag is found in ``confs``, which keeps the tags
    as written in the configuration file, and a deprecated option name in
    ``args.deprecated_aliases`` (see ``add_deprecated_alias``).

    """
    # REMOVE-AT-V5
    aliases = getattr(args, "deprecated_aliases", None) or []
    messages = []
    if settings.use_legacy_backend:
        messages.append(
            "WARNING: The legacy C-extension backend (--legacy-backend, "
            "USE_LEGACY_BACKEND) is deprecated, and the C extension will be "
            "removed in phonopy v5.0. Remove the option to use the Rust backend, "
            "the default."
        )
    if settings.is_trigonal_displacement is not None:
        messages.append(
            "WARNING: TRIGONAL (--trigonal) is deprecated and will be removed in "
            "phonopy v5.0. It was for development, and there is no replacement. "
            "Remove it from the input."
        )
    if settings.band_indices is not None:
        messages.append(
            "WARNING: BAND_INDICES (--band-indices) is deprecated and will be "
            "removed in phonopy v5.0. To select bands for the thermal properties, "
            "use the band_indices parameter of Phonopy.run_thermal_properties."
        )
    if settings.cutoff_radius is not None:
        messages.append(
            "WARNING: CUTOFF_RADIUS (--cutoff-radius) is deprecated and will be "
            "removed in phonopy v5.0. To set force constants to zero outside a "
            "cutoff radius, use cutoff_force_constants of "
            "phonopy.harmonic.force_constants in Python."
        )
    if settings.irreps_symmetry_adapted is not None:
        messages.append(
            "WARNING: IRREPS_SYMMETRY_ADAPTED (--irreps-symmetry-adapted) is "
            "deprecated and will be removed in phonopy v5.0. Use SYMMETRY_ADAPTED "
            "(--symmetry-adapted) instead."
        )
    if settings.frequency_conversion_factor is not None:
        messages.append(
            "WARNING: FREQUENCY_CONVERSION_FACTOR (--factor) is deprecated and will "
            "be removed in phonopy v5.0. To plot a band structure in another unit "
            "than THz, use the --factor option of phonopy-bandplot. In Python, use "
            "Phonopy.unit_conversion_factor."
        )
    if settings.sscha_iterations is not None:
        messages.append(
            "WARNING: SSCHA_ITERATIONS (--sscha) is deprecated and will be removed "
            "in phonopy v5.0. Use phonopy-mlpsscha instead. It reads the potential "
            "from polymlp.yaml, which phonopy --pypolymlp writes."
        )
    if getattr(args, "temperature", None) is not None:
        messages.append(
            "WARNING: --temperature is deprecated and will be removed in phonopy "
            "v5.0. Use --rd-temperature instead. It works the same."
        )
    if "mp" in confs or "--mp" in aliases:
        messages.append(
            "WARNING: MP (--mp) is deprecated and will be removed in phonopy v5.0. "
            "Use MESH (--mesh) instead. It works the same."
        )
    if "--amin" in aliases:
        messages.append(
            "WARNING: --amin is deprecated and will be removed in phonopy v5.0. "
            "Use --amplitude instead. It works the same."
        )
    for message in messages:
        print(textwrap.fill(message, width=_LOG_WIDTH, break_on_hyphens=False))
        print("")


def _show_symmetry_adapted_unavailable(
    phonon: Phonopy, settings: PhonopySettings
) -> bool:
    """Show why SYMMETRY_ADAPTED is not used, and return True in that case.

    The solvers of Phonopy give the same warning with the names of the Python
    API, so the caller silences those warnings when this returns True.

    """
    reason = None
    if phonon.is_symmetry_adapted and phonon.dynamical_matrix is not None:
        reason = get_symmetry_adapted_unavailable_reason(
            phonon.dynamical_matrix, phonon.primitive_symmetry
        )
    message = None
    if reason == "nac_wang":
        message = (
            "WARNING: SYMMETRY_ADAPTED is not used with NAC_METHOD = WANG. "
            "To use it, use NAC_METHOD = GONZE, which is the default."
        )
    elif reason == "not_primitive":
        num_ops = len(phonon.primitive_symmetry.symmetry_operations["rotations"])
        num_rotations = len(phonon.primitive_symmetry.pointgroup_operations)
        message = (
            "WARNING: SYMMETRY_ADAPTED is not used, because the cell used as the "
            f"primitive cell is not primitive. It has {num_ops} symmetry "
            f"operations and {num_rotations} rotations, so some of the "
            "operations are pure translations. To use SYMMETRY_ADAPTED, give "
            "the primitive cell by PRIMITIVE_AXES (--pa)."
        )
    elif _is_irreps_with_q_direction_at_gamma(phonon, settings):
        message = (
            "WARNING: SYMMETRY_ADAPTED is not used for IRREPS at Gamma with "
            "Q_DIRECTION (--q-direction). Degenerate bands are determined from "
            "the closeness of their frequencies."
        )
    if message is not None:
        print(textwrap.fill(message, width=_LOG_WIDTH))
        print("")
    return message is not None


def _is_irreps_with_q_direction_at_gamma(
    phonon: Phonopy, settings: PhonopySettings
) -> bool:
    """Return whether SYMMETRY_ADAPTED is given for IRREPS with Q_DIRECTION at Gamma."""
    is_symmetry_adapted = settings.irreps_symmetry_adapted  # REMOVE-AT-V5
    if is_symmetry_adapted is None:
        is_symmetry_adapted = phonon.is_symmetry_adapted
    if (
        not is_symmetry_adapted
        or settings.run_mode != "irreps"
        or settings.irreps_q_point is None
        or settings.nac_q_direction is None
    ):
        return False
    qpoint = np.array(settings.irreps_q_point, dtype="double")
    tolerance = phonon.primitive_symmetry.tolerance
    return bool((np.abs(qpoint - np.rint(qpoint)) < tolerance).all())


def _show_symmetry_info_then_exit(
    settings: PhonopySettings, cell_info: PhonopyCellInfoResult, symprec: float
):
    """Show crystal structure information in yaml style."""
    phonon = Phonopy(
        cell_info.unitcell,
        np.eye(3, dtype=int),
        primitive_matrix=cell_info.primitive_matrix,
        symprec=symprec,
        calculator=cell_info.interface_mode,
        log_level=0,
        site_mixture_scheme=_get_site_mixture_scheme(settings, cell_info),
    )
    check_symmetry(phonon, cell_info)
    sys.exit(0)


def _check_supercell_in_yaml(
    cell_info: PhonopyCellInfoResult, ph: Phonopy, log_level: int
):
    """Check supercell size consistency."""
    if (
        cell_info.phonopy_yaml is not None
        and cell_info.phonopy_yaml.supercell is not None
    ):
        if ph.unmerged_supercell is None:
            supercell = ph.supercell
        else:
            supercell = ph.unmerged_supercell
        if not cells_isclose(cell_info.phonopy_yaml.supercell, supercell):
            if log_level:
                print(
                    "Generated Supercell is inconsistent with that "
                    f'in "{cell_info.optional_structure_info.unitcell_filename}".'
                )
                print_error()
            sys.exit(1)


def _get_site_mixture_scheme(
    settings: PhonopySettings, cell_info: PhonopyCellInfoResult
) -> Literal["merge", "split"]:
    """Return scheme of site mixture from the yaml, or from the settings."""
    if (
        cell_info.phonopy_yaml is not None
        and cell_info.phonopy_yaml.site_mixture_scheme is not None
    ):
        return cell_info.phonopy_yaml.site_mixture_scheme
    if settings.merge_site_mixture:
        return "merge"
    return "split"


def _init_phonopy(
    settings: PhonopySettings,
    cell_info: PhonopyCellInfoResult,
    symprec: float,
    log_level: int,
):
    """Prepare phonopy object."""
    # REMOVE-AT-V5
    lang = "C" if settings.use_legacy_backend else "Rust"
    if (
        settings.create_displacements
        and settings.random_displacement_temperature is None
    ):
        phonon = Phonopy(
            cell_info.unitcell,
            cell_info.supercell_matrix,
            primitive_matrix=cell_info.primitive_matrix,
            symprec=symprec,
            is_symmetry=settings.is_symmetry,
            calculator=cell_info.interface_mode,
            log_level=log_level,
            lang=lang,
            site_mixture_scheme=_get_site_mixture_scheme(settings, cell_info),
            is_symmetry_adapted=settings.is_symmetry_adapted,
        )
    else:  # Read FORCE_SETS, FORCE_CONSTANTS, or force_constants.hdf5
        # REMOVE-AT-V5
        if settings.group_velocity_delta_q is not None:
            print("")
            print("WARNING: GV_DELTA_Q (--gv-delta-q) is deprecated and will be")
            print("removed in phonopy v5. Group velocities are calculated with")
            print("the analytical derivative of the dynamical matrix by default.")
            print("")
        phonon = Phonopy(
            cell_info.unitcell,
            cell_info.supercell_matrix,
            primitive_matrix=cell_info.primitive_matrix,
            group_velocity_delta_q=settings.group_velocity_delta_q,  # REMOVE-AT-V5
            symprec=symprec,
            is_symmetry=settings.is_symmetry,
            calculator=cell_info.interface_mode,
            log_level=log_level,
            lang=lang,
            site_mixture_scheme=_get_site_mixture_scheme(settings, cell_info),
            is_symmetry_adapted=settings.is_symmetry_adapted,
        )
        # REMOVE-AT-V5
        if settings.frequency_conversion_factor is not None:
            phonon.unit_conversion_factor = settings.frequency_conversion_factor

        _check_supercell_in_yaml(cell_info, phonon, log_level)

    if settings.masses is not None:
        phonon.masses = settings.masses

    # Atomic species without mass case. Mixture and weighted-species sites
    # carry derived masses already, so the per-symbol lookup (which would
    # fail on composite labels like "GeSn") is skipped for those cells.
    atom_data = get_atomic_data().atom_data
    symbol_map = get_atomic_data().symbol_map
    symbols_with_no_mass = []
    if phonon.primitive.masses is None and not phonon.primitive.has_mixtures:
        for s in phonon.primitive.symbols:
            if atom_data[symbol_map[s]][3] is None and s not in symbols_with_no_mass:
                symbols_with_no_mass.append(s)
                print_error_message(
                    "Atomic mass of '%s' is not implemented in phonopy." % s
                )
                print_error_message("MASS tag can be used to set atomic masses.")

    if len(symbols_with_no_mass) > 0:
        if log_level:
            _print_phonopy_end()
        sys.exit(1)

    return phonon


def _detect_collect_operation(settings: PhonopySettings) -> str | None:
    """Return a label of the collection operation requested, or None.

    The collection operations build a FORCE_SETS file from the forces of
    calculator output. They are what phonopy-collect offers. --fc is not
    among them: it reads the force constants of a vasprun.xml directly and
    looks at no displacement dataset.

    """
    if settings.create_force_sets or settings.create_force_sets_zero:
        return "-f / --fz"
    return None


def _detect_init_operation(
    run_symmetry_info: bool, settings: PhonopySettings
) -> str | None:
    """Return a label of the setup ('init') operation requested, or None.

    The setup operations are everything performed before phonon calculation
    that exits the program once done: symmetry display, FORCE_SETS /
    FORCE_CONSTANTS file creation from external calculator results, and
    pre-calculation displacement generation. Finite-temperature random
    displacements and pypolymlp-driven displacements (-d or --rd combined
    with --pypolymlp) need phonon information and are therefore not setup
    operations.

    """
    if run_symmetry_info:
        return "--symmetry"
    collect_op_label = _detect_collect_operation(settings)
    if collect_op_label is not None:
        return collect_op_label
    if settings.create_force_constants:
        return "--fc"
    if settings.create_displacements and not settings.use_pypolymlp:
        return "-d"
    if (
        settings.random_displacements is not None
        and settings.random_displacement_temperature is None
        and not settings.use_pypolymlp
    ):
        return "--rd"
    return None


def _install_cli_warning_formatter() -> None:
    """Render selected library warnings nicely instead of the default format.

    ``MeshSymmetryFallbackWarning`` and ``MeshGRGridFallbackWarning`` are
    special-cased: the default Python format prepends the source file path
    and line number, which clutters CLI output.  All other warnings keep
    their default formatting.

    """
    import textwrap
    import warnings

    from phonopy.phonon.mesh import (
        MeshGRGridFallbackWarning,
        MeshSymmetryFallbackWarning,
    )
    from phonopy.structure.cells import PrimitiveMatrixAutoDefaultWarning

    notice_classes = (
        MeshSymmetryFallbackWarning,
        MeshGRGridFallbackWarning,
        PrimitiveMatrixAutoDefaultWarning,
    )
    default_showwarning = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        is_notice = isinstance(message, notice_classes) or (
            isinstance(category, type) and issubclass(category, notice_classes)
        )
        if is_notice:
            stream = file if file is not None else sys.stderr
            print("WARNING:", file=stream)
            for raw_line in str(message).splitlines():
                if raw_line.startswith("  "):
                    # Preserve pre-formatted indented blocks (e.g. matrix rows).
                    print(f"  {raw_line}", file=stream)
                elif raw_line.strip() == "":
                    print("", file=stream)
                else:
                    for body in textwrap.wrap(raw_line, width=76):
                        print(f"  {body}", file=stream)
            print("", file=stream)
            return
        default_showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = showwarning


def main(**argparse_control: bool | PhonopyMockArgs):
    """Start phonopy.

    The argparse_control parameter is used to modify the behavior of this
    function between the traditional phonopy command and the phonopy-load
    command. The latter is considered more suitable for current use cases, while
    the former may still be necessary for compatibility to reproduce old
    results.

    In addition, the argparse_control parameter (argparse_control['args']) is
    implicitly used for running CUI tests via pytest. See test_phonopy_cui.py.

    For the phonopy command (phonon calculation from a phonopy.yaml file):
        argparse_control = {
            "load_phonopy_yaml": True,
            "mode": "run",
        }
    For the phonopy-init command (supercells / displacements / FORCE_SETS /
    FORCE_CONSTANTS file generation / symmetry display):
        argparse_control = {
            "load_phonopy_yaml": False,
            "mode": "init",
        }
    For the phonopy-collect command (experimental; FORCE_SETS file
    generation from calculator output):
        argparse_control = {
            "load_phonopy_yaml": False,
            "mode": "collect",
        }
    For the phonopy-symmetry command (experimental; crystal symmetry
    display):
        argparse_control = {
            "load_phonopy_yaml": False,
            "mode": "symmetry",
        }
    For the phonopy-load command (deprecated alias of phonopy):
        argparse_control = {
            "load_phonopy_yaml": True,
            "mode": "run",
            "deprecated_command": "phonopy-load",
        }

    """
    _install_cli_warning_formatter()
    # import warnings

    # warnings.simplefilter("error")

    ############################################
    # Parse phonopy conf and crystal structure #
    ############################################
    if "load_phonopy_yaml" in argparse_control:
        assert isinstance(argparse_control["load_phonopy_yaml"], bool)
        load_phonopy_yaml = argparse_control["load_phonopy_yaml"]
    else:
        load_phonopy_yaml = False

    # CLI mode. "init" handles operations that run before phonon calculation
    # and exit (displacement generation, FORCE_SETS/FORCE_CONSTANTS file
    # creation from external calculator results, symmetry display). "collect"
    # is the FORCE_SETS creation subset of "init", and "symmetry" its
    # symmetry display, offered separately by the experimental
    # phonopy-collect and phonopy-symmetry. "run" is the phonon-calculation
    # workflow.
    # When unset (e.g. from pytest harnesses that exercise either flow), no
    # mode-based enforcement happens.
    mode: Literal["init", "run", "collect", "symmetry"] | None = argparse_control.get(
        "mode"
    )
    deprecated_command = argparse_control.get("deprecated_command")  # REMOVE-AT-V5
    if deprecated_command is not None:  # REMOVE-AT-V5
        print("")
        print(
            f"WARNING: '{deprecated_command}' is deprecated. It will stop working "
            "in phonopy v5.0."
        )
        print("Run 'phonopy' with the same arguments instead. It works the same.")
        print("")

    if "args" in argparse_control:  # For pytest
        assert isinstance(argparse_control["args"], PhonopyMockArgs)
        args = argparse_control["args"]
        log_level = args.log_level
        if log_level is None:
            log_level = 1
    else:
        args, log_level = _start_phonopy(load_phonopy_yaml=load_phonopy_yaml, mode=mode)

    plot_conf = {
        "plot_graph": getattr(args, "is_graph_plot", False),
        "save_graph": getattr(args, "is_graph_save", False),
        "with_legend": getattr(args, "is_legend", False),
    }

    settings, confs, cell_filename = _read_phonopy_settings(
        args, load_phonopy_yaml, log_level
    )

    # Import masses from ASE based on IUPAC 2016
    if settings.import_ase_masses_iupac2016:
        set_ASE_atomic_masses_iupac2016()
        if log_level > 0:
            print("Atomic weights were imported from ASE based on IUPAC 2016.")
            print("https://ase-lib.org/ase/data.html#ase.data.atomic_masses_iupac2016")
            print(
                "ASE citation is found in "
                "https://ase-lib.org/faq.html#how-should-i-cite-ase"
            )
            print("IUPAC 2016: Meija, J., Coplen, T., Berglund, M., et al.,")
            print("Pure and Applied Chemistry, 88(3), 265-291 (2016).")
            print("")

    # phonopy-init --symmetry, and the whole of phonopy-symmetry.
    run_symmetry_info = getattr(args, "is_check_symmetry", False)

    ##################################################
    # Enforce CLI mode (phonopy / phonopy-init split) #
    ##################################################
    init_op_label = _detect_init_operation(run_symmetry_info, settings)
    if mode == "run" and init_op_label is not None:
        print_error_message(
            f"'{init_op_label}' is a setup operation. "
            "Use 'phonopy-init' for setup operations."
        )
        if log_level:
            print_error()
        sys.exit(1)
    if mode == "init" and init_op_label is None:
        print_error_message(
            "No setup operation requested. 'phonopy-init' requires one of: "
            "-d or --rd (without RANDOM_DISPLACEMENT_TEMPERATURE/PYPOLYMLP), "
            "-f, --fz, --fc, or --symmetry. "
            "For phonon calculations, use 'phonopy'."
        )
        if log_level:
            print_error()
        sys.exit(1)
    if mode == "collect" and _detect_collect_operation(settings) is None:
        print_error_message(
            "No collection operation requested. 'phonopy-collect' requires "
            "calculator output files as arguments."
        )
        if log_level:
            print_error()
        sys.exit(1)

    ###########################################
    # Check --amax-per-atom option dependency #
    ###########################################
    if settings.displacement_distance_sampling == "atom":
        if settings.displacement_distance_max is None:
            print_error_message("--amax-per-atom applies to --amax; add --amax.")
            if log_level:
                print_error()
            sys.exit(1)

    # -----------------------------------------------------------------------
    # ----------------- 'args' should not be used below. --------------------
    # -----------------------------------------------------------------------

    ###########################################################
    # Symmetry tolerance. Distance unit depends on interface. #
    ###########################################################
    if settings.symmetry_tolerance is None:
        symprec = 1e-5
    else:
        symprec = settings.symmetry_tolerance

    ##########################################
    # Create FORCE_SETS (-f or --force_sets) #
    ##########################################
    if settings.create_force_sets or settings.create_force_sets_zero:
        _create_FORCE_SETS_from_settings(settings, cell_filename, symprec, log_level)
        if log_level > 0:
            _print_phonopy_end()
        sys.exit(0)

    ####################################################################
    # Create FORCE_CONSTANTS (--fc or --force_constants) only for VASP #
    ####################################################################
    if settings.create_force_constants:
        filename = settings.create_force_constants
        file_exists(filename, log_level=log_level)
        write_hdf5 = settings.is_hdf5 or settings.writefc_format == "hdf5"
        is_error = create_FORCE_CONSTANTS(filename, write_hdf5, log_level)
        if log_level:
            _print_phonopy_end()
        sys.exit(is_error)

    #################################################################
    # Parse crystal structure and optionally phonopy.yaml-like file #
    #################################################################
    try:
        cell_info = get_cell_info(
            settings,
            cell_filename,
            log_level=log_level,
            load_phonopy_yaml=load_phonopy_yaml,
            enforce_primitive_matrix_auto=_is_band_auto(settings),
        )
    except (CellNotFoundError, MagmomValueError) as e:
        print_error_message(str(e))
        # In the phonopy.yaml mode, the positional argument is always taken as
        # a phonopy.yaml-like file, not as a configuration file.
        if isinstance(e, NotPhonopyYamlError) and load_phonopy_yaml and args.filename:
            print(
                f'If "{args.filename[0]}" is a configuration file, give it by --config.'
            )
        if log_level:
            print_error()
        sys.exit(1)

    unitcell_filename = cell_info.optional_structure_info.unitcell_filename

    ###########################################################
    # Show crystal symmetry information and exit (--symmetry) #
    ###########################################################
    if run_symmetry_info:
        _show_symmetry_info_then_exit(settings, cell_info, symprec)

    ######################
    # Initialize phonopy #
    ######################
    phonon = _init_phonopy(settings, cell_info, symprec, log_level)

    ################################################
    # Show phonopy settings and crystal structures #
    ################################################
    if log_level:
        _print_settings(
            settings,
            phonon,
            _auto_primitive_axes(cell_info.primitive_matrix),
            unitcell_filename,
            load_phonopy_yaml,
        )
        if phonon.unitcell.magnetic_moments is None:
            print("Spacegroup: %s" % phonon.symmetry.international_table)
        elif phonon.symmetry.dataset is not None:
            uni_number = phonon.symmetry.dataset.uni_number  # type: ignore
            msg_type = phonon.symmetry.dataset.msg_type  # type: ignore
            print(f"Magnetic space group UNI number: {uni_number}")
            print(f"Type-{msg_type} magnetic space group")
        print(
            "Number of symmetry operations in supercell: %d"
            % len(phonon.symmetry.symmetry_operations["rotations"])
        )
        if log_level > 1:
            _print_cells(phonon)
        else:
            print(
                "Use -v option to watch primitive cell, unit cell, "
                "and supercell structures."
            )
        if log_level == 1:
            print("")
        _show_deprecated_settings(settings, confs, args)

    ##################################
    # Non-analytical term correction #
    ##################################
    if settings.is_nac or (
        (settings.create_displacements or settings.random_displacements)
        and file_exists("BORN", is_any=True)
    ):
        store_nac_params(
            phonon,
            settings,
            cell_info.phonopy_yaml,
            unitcell_filename,
            log_level,
        )

    ################################################################
    # Create non-temperature dependent displacements and then exit #
    ################################################################
    # settings.use_pypolymlp=True case is handled in _store_force_constants.
    if (
        (settings.create_displacements or settings.random_displacements)
        and settings.random_displacement_temperature is None
        and not settings.use_pypolymlp
    ):
        if settings.displacement_distance is None:
            displacement_distance = get_default_displacement_distance(phonon.calculator)
        else:
            displacement_distance = settings.displacement_distance

        phonon.generate_displacements(
            distance=displacement_distance,
            is_plusminus=settings.is_plusminus_displacement,
            is_diagonal=settings.is_diagonal_displacement,
            is_trigonal=settings.is_trigonal_displacement,  # REMOVE-AT-V5
            number_of_snapshots=settings.random_displacements,
            random_seed=settings.random_seed,
            max_distance=settings.displacement_distance_max,
            distance_sampling=settings.displacement_distance_sampling,
            number_estimation_factor=settings.rd_number_estimation_factor,
        )
        assert phonon.supercells_with_displacements is not None
        if log_level:
            print(
                "Generated number of supercells: "
                f"{len(phonon.supercells_with_displacements)}",
            )
        _write_displacements_files_then_exit(
            phonon, settings, confs, cell_info.optional_structure_info, log_level
        )

    ########################
    # Read force constants #
    ########################
    if settings.read_force_constants:
        if cell_info.phonopy_yaml is None:
            phonopy_yaml_force_constants = None
        else:
            phonopy_yaml_force_constants = cell_info.phonopy_yaml.force_constants
        phonon.force_constants = select_and_extract_force_constants(
            phonon,
            phonopy_yaml_filename=unitcell_filename,
            force_constants=phonopy_yaml_force_constants,
            is_compact_fc=not (settings.fc_spg_symmetry or settings.is_full_fc),
            log_level=log_level,
        )

    #####################################################
    # Calculate force constants from disp-force dataset #
    #####################################################
    if phonon.force_constants is None:
        ###############
        # Set dataset #
        ###############
        if cell_info.phonopy_yaml is None:
            phonopy_yaml_dataset = None
        else:
            phonopy_yaml_dataset = cell_info.phonopy_yaml.dataset

        phonon.dataset = select_and_load_dataset(
            phonon,
            yaml_dataset=phonopy_yaml_dataset,
            yaml_filename=unitcell_filename,
            log_level=log_level,
        )

        ###########################
        # Prepare polynomial MLPs #
        ###########################
        if settings.use_pypolymlp:
            _prepare_pypolymlp(phonon, settings, log_level)

        ################################################
        # Relax atomic positions using polynomial MLPs #
        ################################################
        if settings.use_pypolymlp and settings.relax_atomic_positions:
            assert phonon.mlp is not None
            if log_level:
                print("Relaxing atomic positions using polynomial MLPs...")

            try:
                relaxed_unitcell = relax_atomic_positions(
                    phonon.unitcell,
                    phonon.mlp.mlp,
                    verbose=log_level > 1,
                )
            except PypolymlpRelaxationError as e:
                print_error_message(str(e))
                if log_level:
                    print_error()
                sys.exit(1)

            if log_level:
                if relaxed_unitcell is None:
                    print("No relaxation was performed due to symmetry constraints.")
                else:
                    get_change_in_positions(
                        relaxed_unitcell, phonon.unitcell, verbose=log_level > 0
                    )
                    print("Note: This unit cell is not used in phonon calculations.")
                print("-" * _LOG_WIDTH)

        ###########################
        # Produce force constants #
        ###########################
        _produce_force_constants(
            phonon,
            settings,
            confs,
            log_level,
        )

    ################################
    # Post-process force constants #
    ################################
    if phonon.force_constants is None:
        print_error_message(
            _get_force_constants_not_found_message(
                phonon,
                settings,
                None if cell_info.phonopy_yaml is None else unitcell_filename,
            )
        )
        if log_level:
            print_error()
        sys.exit(1)
    else:
        _post_process_force_constants(phonon, settings, log_level, load_phonopy_yaml)

    ##############################
    # MLPSSCHA (pypolymlp-sscha) #
    ##############################
    # REMOVE-AT-V5
    if settings.use_pypolymlp and settings.sscha_iterations:
        # Reading force constants (--readfc) skips the block above, and with it
        # the MLP preparation, so the MLP is prepared here instead. This is the
        # cheap way to run SSCHA: the harmonic force constants come from a
        # file, no random displacements are spent on them, and --rd sets the
        # SSCHA snapshot count alone.
        if phonon.mlp is None:
            _prepare_pypolymlp(phonon, settings, log_level)
        _run_MLPSSCHA(phonon, settings, log_level)

    ###################################################################
    # Create random displacements at finite temperature and then exit #
    ###################################################################
    if (
        not settings.sscha_iterations  # REMOVE-AT-V5
        and settings.random_displacements
        and settings.random_displacement_temperature is not None
    ):
        _create_random_displacements_at_finite_temperature(
            phonon, settings, confs, cell_info.optional_structure_info, log_level
        )

    #######################
    # Phonon calculations #
    #######################
    # Writing force constants is a complete job on its own, so a run mode is
    # not missing in that case and the hint below would only second-guess the
    # user.
    if (
        log_level
        and settings.run_mode not in _PHONON_RUN_MODES
        and not settings.write_force_constants
    ):
        print("-" * _LOG_WIDTH)
        print(" No run mode was specified, so no phonon calculation was performed.")
        print(" Specify one of the following to calculate phonons.")
        for mode in _PHONON_RUN_MODE_OPTIONS:
            print(f" - {mode}")
        print("-" * _LOG_WIDTH)

    with warnings.catch_warnings():
        if _show_symmetry_adapted_unavailable(phonon, settings):
            warnings.filterwarnings(
                "ignore",
                message="is_symmetry_adapted is not used",
                category=RuntimeWarning,
            )
        _run_calculation(phonon, settings, plot_conf, log_level)

    ########################
    # Phonopy finalization #
    ########################
    _finalize_phonopy(log_level, settings, confs, phonon)
