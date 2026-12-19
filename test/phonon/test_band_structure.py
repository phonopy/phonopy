# SPDX-License-Identifier: BSD-3-Clause
"""Tests for band structure calculation."""

from __future__ import annotations

import itertools
import os
import pathlib
import tempfile
from typing import Literal, cast

import h5py
import numpy as np
import pytest
import yaml
from numpy.typing import NDArray

try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader

import phonopy
from phonopy import Phonopy
from phonopy.file_IO import get_io_module_to_decompress
from phonopy.phonon.band_structure import (
    BandStructure,
    _get_reordered_degenerate_ids,
    get_band_qpoints,
)

cwd = pathlib.Path(__file__).parent.parent
cwd_called = pathlib.Path.cwd()


def test_band_structure(ph_nacl: Phonopy):
    """Test band structure calculation by NaCl."""
    bs = ph_nacl.run_band_structure(
        _get_band_qpoints(), with_group_velocities=False, is_band_connection=False
    )
    assert bs is ph_nacl.band_structure
    freqs = bs.frequencies
    assert len(freqs) == 3
    assert freqs[0].shape == (11, 6)
    np.testing.assert_allclose(
        freqs[0][0], [0, 0, 0, 4.61643516, 4.61643516, 7.39632718], atol=1e-3
    )


def test_band_structure_gv(ph_nacl: Phonopy):
    """Test band structure calculation with group velocity by NaCl."""
    bs = ph_nacl.run_band_structure(
        _get_band_qpoints(), with_group_velocities=True, is_band_connection=False
    )
    assert bs.group_velocities is not None


def test_band_structure_bc(ph_nacl: Phonopy):
    """Test band structure calculation with band connection by NaCl."""
    bs = ph_nacl.run_band_structure(
        _get_band_qpoints(), with_group_velocities=False, is_band_connection=False
    )
    freqs = bs.frequencies
    bs_bc = ph_nacl.run_band_structure(
        _get_band_qpoints(), with_group_velocities=False, is_band_connection=True
    )
    freqs_bc = bs_bc.frequencies

    # Order of bands is changed by is_band_connection=True.
    np.testing.assert_allclose(
        freqs_bc[1][-1], freqs[1][-1][[0, 1, 5, 3, 4, 2]], atol=1e-3
    )


@pytest.mark.parametrize(
    "compression,is_band_const_interval,with_eigenvectors,with_group_velocities",
    itertools.product(
        ["gzip", "lzf", 1, 2, None],
        [False, True],
        [False, True],
        [False, True],
    ),
)
def test_band_structure_write_hdf5(
    ph_nacl: Phonopy,
    compression: Literal["gzip", "lzf"] | int | None,
    is_band_const_interval: bool,
    with_group_velocities: bool,
    with_eigenvectors: bool,
):
    """Test band structure calculation by NaCl.

    G -> L  False
    X -> G  True
    G -> W  False (last one has to be False)

    """
    _test_band_structure_write_hdf5(
        ph_nacl,
        labels=["G", "L", "X", "G", "W"],
        compression=compression,
        is_band_const_interval=is_band_const_interval,
        with_eigenvectors=with_eigenvectors,
        with_group_velocities=with_group_velocities,
    )


def _test_band_structure_write_hdf5(
    ph_nacl: Phonopy,
    labels: list[str],
    compression: Literal["gzip", "lzf"] | int | None = None,
    is_band_const_interval: bool = False,
    with_eigenvectors: bool = False,
    with_group_velocities: bool = False,
):
    """Test writing hdf5 of band structure calculation by NaCl."""
    if is_band_const_interval:
        qpoints = _get_band_qpoints(np.linalg.inv(ph_nacl.primitive.cell))
    else:
        qpoints = _get_band_qpoints()
    ph_nacl.run_band_structure(
        qpoints,
        path_connections=[False, True, False],
        with_group_velocities=with_group_velocities,
        with_eigenvectors=with_eigenvectors,
        is_band_connection=False,
        is_legacy_plot=False,
        labels=labels,
    )
    assert ph_nacl.band_structure is not None

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        ph_nacl.band_structure.write_hdf5(compression=compression)

        for created_filename in ["band.hdf5"]:
            file_path = pathlib.Path(created_filename)
            assert file_path.exists()
            pairs_ref = [labels[i] for i in (0, 1, 2, 3, 3, 4)]

            if created_filename == "band.hdf5":
                hdf5_keys = [
                    "coordinates",
                    "distance",
                    "frequency",
                    "label",
                    "lattice",
                    "masses",
                    "natom",
                    "nqpoint",
                    "numbers",
                    "path",
                    "reciprocal_lattice",
                    "segment_nqpoint",
                    "symbols",
                ]
                if with_eigenvectors:
                    hdf5_keys.append("eigenvector")
                if with_group_velocities:
                    hdf5_keys.append("group_velocity")

            with h5py.File(file_path) as f:
                assert set(f.keys()) == set(hdf5_keys)

                pairs = []
                for pair in f["label"][:]:  # type: ignore
                    pairs += [pair[0].decode(), pair[1].decode()]
                assert pairs == pairs_ref

                freqs = f["frequency"]
                if compression in ("gzip", "lzf"):
                    assert freqs.compression == compression  # type: ignore
                elif isinstance(compression, int):
                    assert freqs.compression == "gzip"  # type: ignore
                    assert freqs.compression_opts == compression  # type: ignore
                else:
                    assert freqs.compression is None  # type: ignore

                _assert_band_structure_hdf5_arrays(
                    cast(h5py.Dataset, freqs), ph_nacl.band_structure.frequencies
                )
                _assert_band_structure_hdf5_arrays(
                    cast(h5py.Dataset, f["distance"]),
                    ph_nacl.band_structure.distances,
                )
                _assert_band_structure_hdf5_arrays(
                    cast(h5py.Dataset, f["path"]),
                    ph_nacl.band_structure.qpoints,
                )
                if with_eigenvectors:
                    _assert_band_structure_hdf5_arrays(
                        cast(h5py.Dataset, f["eigenvector"]),
                        ph_nacl.band_structure.eigenvectors,
                    )
                if with_group_velocities:
                    _assert_band_structure_hdf5_arrays(
                        cast(h5py.Dataset, f["group_velocity"]),
                        ph_nacl.band_structure.group_velocities,
                    )

            file_path.unlink()

        _check_no_files()

        os.chdir(original_cwd)


def _assert_band_structure_hdf5_arrays(
    dataset: h5py.Dataset, ref_array: list[NDArray] | None
):
    assert ref_array is not None
    val_array = dataset[:]
    for i, ref_f in enumerate(ref_array):
        np.testing.assert_allclose(
            val_array[i][: len(ref_f)],  # type: ignore
            ref_f,
            atol=1e-5,
        )  # type: ignore


@pytest.mark.parametrize(
    "compression,is_band_const_interval,with_eigenvectors,with_group_velocities",
    itertools.product(
        ["gzip", "lzma", None],
        [False, True],
        [False, True],
        [False, True],
    ),
)
def test_write_yaml_band_structure(
    ph_nacl: Phonopy,
    compression: Literal["gzip", "lzma"] | None,
    is_band_const_interval: bool,
    with_group_velocities: bool,
    with_eigenvectors: bool,
):
    """Test band structure calculation by NaCl.

    G -> L  False
    X -> G  True
    G -> W  False (last one has to be False)

    """
    _test_write_yaml_band_structure(
        ph_nacl,
        labels=["G", "L", "X", "G", "W"],
        compression=compression,
        is_band_const_interval=is_band_const_interval,
        with_eigenvectors=with_eigenvectors,
        with_group_velocities=with_group_velocities,
    )


def _test_write_yaml_band_structure(
    ph_nacl: Phonopy,
    labels: list[str],
    compression: Literal["gzip", "lzma"] | None = None,
    is_band_const_interval: bool = False,
    with_eigenvectors: bool = False,
    with_group_velocities: bool = False,
):
    """Test writing hdf5 of band structure calculation by NaCl."""
    if is_band_const_interval:
        qpoints = _get_band_qpoints(np.linalg.inv(ph_nacl.primitive.cell))
    else:
        qpoints = _get_band_qpoints()
    ph_nacl.run_band_structure(
        qpoints,
        path_connections=[False, True, False],
        with_group_velocities=with_group_velocities,
        with_eigenvectors=with_eigenvectors,
        is_band_connection=False,
        is_legacy_plot=False,
        labels=labels,
    )
    assert ph_nacl.band_structure is not None

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)

        ph_nacl.band_structure.write_yaml(compression=compression)
        band_filename = "band.yaml"
        if compression == "gzip":
            band_filename = "band.yaml.gz"
        elif compression == "lzma":
            band_filename = "band.yaml.xz"

        for created_filename in [band_filename]:
            file_path = pathlib.Path(created_filename)
            assert file_path.exists()

            if created_filename == band_filename:
                yaml_keys = [
                    "nqpoint",
                    "npath",
                    "segment_nqpoint",
                    "labels",
                    "reciprocal_lattice",
                    "natom",
                    "lattice",
                    "points",
                    "phonon",
                ]
                myio = get_io_module_to_decompress(band_filename)
                with myio.open(file_path, "rt") as f:
                    data = yaml.load(f, Loader=Loader)

                assert set(data.keys()) == set(yaml_keys)

                data_q = data["phonon"][0]
                assert set(["q-position", "distance", "band"]) == set(data_q.keys())

                band_keys = ["frequency"]
                if with_eigenvectors:
                    band_keys.append("eigenvector")
                if with_group_velocities:
                    band_keys.append("group_velocity")
                assert set(band_keys) == set(data_q["band"][0].keys())

            file_path.unlink()

        _check_no_files()

        os.chdir(original_cwd)


def _get_band_qpoints(reclat: NDArray | None = None):
    band_paths = [
        [[0, 0, 0], [0.5, 0.5, 0.5]],
        [[0.5, 0.5, 0], [0, 0, 0], [0.5, 0.25, 0.75]],
    ]
    qpoints = get_band_qpoints(band_paths, npoints=11, rec_lattice=reclat)
    return qpoints


def _check_no_files():
    assert not list(pathlib.Path(".").iterdir())


def _ls():
    current_dir = pathlib.Path(".")
    for file in current_dir.iterdir():
        print(file.name)


@pytest.mark.parametrize("is_band_connection", [False, True])
def test_BandStructure_is_symmetry_adapted(ph_nacl: Phonopy, is_band_connection):
    """Test BandStructure with is_symmetry_adapted.

    The second path goes from X through Gamma's line to q = G = [1, 0, 1],
    where D has the NAC term along the path, so the LO mode stays split
    from the TO modes as at Gamma.  With band connection, the bands are
    reordered, and only the sorted frequencies are compared.

    """
    ph = ph_nacl
    paths = get_band_qpoints(
        [
            [[0, 0, 0], [0.5, 0, 0.5]],
            [[0.5, 0, 0.5], [1, 0, 1]],
            [[0.5, 0.25, 0.75], [0.5, 0.5, 0.5]],
        ],
        npoints=11,
    )
    kwargs = {
        "with_eigenvectors": True,
        "is_band_connection": is_band_connection,
        "factor": ph.unit_conversion_factor,
    }
    band_structure = BandStructure(
        paths,
        ph.dynamical_matrix,
        primitive_symmetry=ph.primitive_symmetry,
        is_symmetry_adapted=True,
        **kwargs,
    )
    band_structure_ref = BandStructure(paths, ph.dynamical_matrix, **kwargs)
    assert band_structure_ref.degenerate_ids is None
    degenerate_ids = band_structure.degenerate_ids
    assert degenerate_ids is not None
    for freqs, freqs_ref, ids in zip(
        band_structure.frequencies,
        band_structure_ref.frequencies,
        degenerate_ids,
        strict=True,
    ):
        if is_band_connection:
            np.testing.assert_allclose(
                np.sort(freqs, axis=1), np.sort(freqs_ref, axis=1), atol=1e-6
            )
        else:
            np.testing.assert_allclose(freqs, freqs_ref, atol=1e-6)
        for freqs_q, ids_q in zip(freqs, ids, strict=True):
            np.testing.assert_array_equal(ids_q[ids_q], ids_q)
            assert (ids_q <= np.arange(len(ids_q))).all()
            np.testing.assert_allclose(freqs_q, freqs_q[ids_q], atol=1e-5)
    freqs_at_G = band_structure.frequencies[1][-1]
    ids_at_G = degenerate_ids[1][-1]
    num_set_members = [np.count_nonzero(ids_at_G == i) for i in ids_at_G]
    lo_band = np.argmax(freqs_at_G)
    assert num_set_members[lo_band] == 1
    assert freqs_at_G[lo_band] > 7


def test_get_reordered_degenerate_ids():
    """Test the degenerate ids of reordered bands."""
    ids = np.array([0, 0, 2, 3, 3, 3], dtype="int64")
    band_order = [2, 0, 3, 1, 5, 4]
    np.testing.assert_array_equal(
        _get_reordered_degenerate_ids(ids, band_order), [0, 1, 2, 1, 2, 2]
    )


def test_Phonopy_run_band_structure_is_symmetry_adapted():
    """Test that run_band_structure uses is_symmetry_adapted of Phonopy."""
    ph = phonopy.load(
        cwd / "phonopy_disp_NaCl.yaml",
        force_sets_filename=cwd / "FORCE_SETS_NaCl",
        born_filename=cwd / "BORN_NaCl",
        is_compact_fc=False,
        is_symmetry_adapted=True,
        log_level=0,
    )
    ph.run_band_structure(get_band_qpoints([[[0, 0, 0], [0.5, 0, 0.5]]], npoints=5))
    assert ph.band_structure is not None
    ids = ph.band_structure.degenerate_ids
    assert ids is not None
    np.testing.assert_array_equal(ids[0][1], [0, 0, 2, 3, 3, 5])
