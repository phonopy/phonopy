# SPDX-License-Identifier: BSD-3-Clause
"""Parity tests comparing Rust and C dispatch paths in DynamicalMatrixWang.

The Gonze-Lee NAC is not compared, because it is always calculated by phonors.

The whole module is skipped when phonors is not importable.

"""

# REMOVE-AT-V5: delete this file with the C extension.

from __future__ import annotations

import pathlib
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

import phonopy
from phonopy import Phonopy
from phonopy.harmonic.dynamical_matrix import DynamicalMatrixWang

pytest.importorskip("phonors")
pytest.importorskip("phonopy._phonopy")

cwd = pathlib.Path(__file__).parent.parent


def _load_nacl(lang: Literal["C", "Rust"]) -> Phonopy:
    return phonopy.load(
        cwd / "phonopy_disp_NaCl.yaml",
        force_sets_filename=cwd / "FORCE_SETS_NaCl",
        born_filename=cwd / "BORN_NaCl",
        is_compact_fc=False,
        log_level=0,
        produce_fc=True,
        lang=lang,
    )


def _load_wang(lang: Literal["C", "Rust"]) -> tuple[Phonopy, DynamicalMatrixWang]:
    ph = _load_nacl(lang)
    nac = ph.nac_params
    assert nac is not None
    nac["method"] = "wang"
    ph.nac_params = nac
    dm = ph.dynamical_matrix
    assert isinstance(dm, DynamicalMatrixWang)
    return ph, dm


@pytest.fixture(scope="module")
def wang_c() -> tuple[Phonopy, DynamicalMatrixWang]:
    """NaCl Phonopy with Wang NAC and lang='C'."""
    return _load_wang("C")


@pytest.fixture(scope="module")
def wang_rust() -> tuple[Phonopy, DynamicalMatrixWang]:
    """NaCl Phonopy with Wang NAC and lang='Rust'."""
    return _load_wang("Rust")


@pytest.mark.parametrize(
    "q_cart",
    [
        np.array([0.1, 0.2, 0.3]),
        np.array([0.5, 0.5, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ],
)
def test_wang_charge_sum_rust_matches_c(
    wang_c: tuple[Phonopy, DynamicalMatrixWang],
    wang_rust: tuple[Phonopy, DynamicalMatrixWang],
    q_cart: NDArray[np.double],
) -> None:
    """phonors.charge_sum must agree with the Python loop element-wise."""
    _, dm_c = wang_c
    _, dm_r = wang_rust
    born = dm_c.born
    num_atom = len(born)
    cs_c = dm_c._get_charge_sum(num_atom, q_cart, born)
    cs_r = dm_r._get_charge_sum(num_atom, q_cart, born)
    np.testing.assert_array_equal(cs_c, cs_r)


@pytest.mark.parametrize(
    "q_red",
    [(0.1, 0.2, 0.3), (0.5, 0.5, 0.0)],
)
def test_wang_dynmat_at_q_rust_matches_c(
    wang_c: tuple[Phonopy, DynamicalMatrixWang],
    wang_rust: tuple[Phonopy, DynamicalMatrixWang],
    q_red: tuple[float, float, float],
) -> None:
    """End-to-end Wang NAC dynamical matrix at q must agree."""
    ph_c, _ = wang_c
    ph_r, _ = wang_rust
    dm_c = ph_c.run_qpoints([q_red], with_dynamical_matrices=True).dynamical_matrices
    dm_r = ph_r.run_qpoints([q_red], with_dynamical_matrices=True).dynamical_matrices
    assert dm_c is not None
    assert dm_r is not None
    np.testing.assert_allclose(dm_c[0], dm_r[0], atol=1e-13)


@pytest.mark.parametrize(
    "q_red",
    [(0.1, 0.2, 0.3), (0.5, 0.5, 0.0), (0.25, 0.25, 0.25)],
)
def test_wang_py_compute_dynamical_matrix_matches_c(
    wang_c: tuple[Phonopy, DynamicalMatrixWang],
    q_red: tuple[float, float, float],
) -> None:
    """Pure-Python Wang reference path must agree with the dispatched kernel.

    ``DynamicalMatrixWang._run_py_compute_dynamical_matrix`` is kept as a
    readable reference for the C / Rust kernels.  This locks it against
    drift.

    """
    _, dm = wang_c
    dm.run(q_red)
    expected = np.array(dm.dynamical_matrix, copy=True)
    dm._run_py_compute_dynamical_matrix(np.array(q_red, dtype="double"), None)
    np.testing.assert_allclose(dm.dynamical_matrix, expected, atol=1e-13)
