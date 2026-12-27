# SPDX-License-Identifier: BSD-3-Clause
"""Tests of lang="C" for cell helpers when the C extension is not available.

Callers such as phono3py pass their own ``lang`` to these helpers, so
``lang="C"`` can arrive although ``phonopy._phonopy`` is not installed.
The helpers must then use the Rust backend, not the Python fallback.
The C extension is hidden with ``monkeypatch`` so that these tests also
run where it is built.

"""

# REMOVE-AT-V5: delete this file with the C extension.

from __future__ import annotations

import logging
import sys

import numpy as np
import pytest

from phonopy import Phonopy
from phonopy.structure.cells import compute_all_sg_permutations

pytest.importorskip("phonors")


def test_compute_all_sg_permutations_c_falls_back_to_rust(
    ph_nacl: Phonopy,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """lang="C" dispatches the permutation kernel to Rust.

    The Python fallback gives the same permutations for this structure,
    so the dispatch log is checked as well as the result.

    """
    monkeypatch.setitem(sys.modules, "phonopy._phonopy", None)
    lattice = np.array(ph_nacl.supercell.cell.T, dtype="double", order="C")
    positions = ph_nacl.supercell.scaled_positions
    rotations = ph_nacl.symmetry.symmetry_operations["rotations"]
    translations = ph_nacl.symmetry.symmetry_operations["translations"]
    perms_rust = compute_all_sg_permutations(
        positions, rotations, translations, lattice, 1e-5, None, lang="Rust"
    )
    with caplog.at_level(logging.DEBUG, logger="phonopy.lang"):
        perms_c = compute_all_sg_permutations(
            positions, rotations, translations, lattice, 1e-5, None, lang="C"
        )
    messages = [r.getMessage() for r in caplog.records]
    assert "dispatch name=_compute_permutation lang=Rust" in messages
    np.testing.assert_array_equal(perms_c, perms_rust)
