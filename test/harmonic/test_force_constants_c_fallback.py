# SPDX-License-Identifier: BSD-3-Clause
"""Tests of lang="C" for fc helpers when the C extension is not available.

Callers such as phono3py pass their own ``lang`` to these helpers, so
``lang="C"`` can arrive although ``phonopy._phonopy`` is not installed.
The helpers must then fall back to the Rust backend and give the same
result as ``lang="Rust"``.  The C extension is hidden with
``monkeypatch`` so that these tests also run where it is built.

"""

# REMOVE-AT-V5: delete this file with the C extension.

from __future__ import annotations

import sys

import numpy as np
import pytest

from phonopy import Phonopy
from phonopy.harmonic.force_constants import (
    distribute_force_constants_by_translations,
    symmetrize_compact_force_constants,
    symmetrize_force_constants,
)

pytest.importorskip("phonors")


@pytest.fixture
def no_c_ext(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import phonopy._phonopy`` raise ImportError."""
    monkeypatch.setitem(sys.modules, "phonopy._phonopy", None)


@pytest.mark.usefixtures("no_c_ext")
def test_symmetrize_force_constants_c_falls_back_to_rust(ph_nacl: Phonopy):
    """lang="C" gives the Rust result, not that of the Python fallback."""
    fc_c = ph_nacl.force_constants.copy()
    fc_rust = ph_nacl.force_constants.copy()
    symmetrize_force_constants(fc_c, lang="C")
    symmetrize_force_constants(fc_rust, lang="Rust")
    np.testing.assert_array_equal(fc_c, fc_rust)


@pytest.mark.usefixtures("no_c_ext")
def test_symmetrize_compact_force_constants_c_falls_back_to_rust(
    ph_nacl_compact_fcsym: Phonopy,
):
    """lang="C" gives the Rust result for compact fc."""
    primitive = ph_nacl_compact_fcsym.primitive
    fc_c = ph_nacl_compact_fcsym.force_constants.copy()
    fc_rust = ph_nacl_compact_fcsym.force_constants.copy()
    symmetrize_compact_force_constants(fc_c, primitive, lang="C")
    symmetrize_compact_force_constants(fc_rust, primitive, lang="Rust")
    np.testing.assert_array_equal(fc_c, fc_rust)


@pytest.mark.usefixtures("no_c_ext")
def test_distribute_force_constants_c_falls_back_to_rust(
    ph_nacl_compact_fcsym: Phonopy,
):
    """lang="C" gives the Rust result in distribute_force_constants.

    distribute_force_constants_by_translations passes ``lang`` on to
    distribute_force_constants.

    """
    primitive = ph_nacl_compact_fcsym.primitive
    compact_fc = ph_nacl_compact_fcsym.force_constants
    n_satom = compact_fc.shape[1]
    fcs = {}
    for lang in ("C", "Rust"):
        fc = np.zeros((n_satom, n_satom, 3, 3), dtype="double", order="C")
        fc[primitive.p2s_map] = compact_fc
        distribute_force_constants_by_translations(fc, primitive, lang=lang)
        fcs[lang] = fc
    assert np.abs(fcs["Rust"]).max() > 0
    np.testing.assert_array_equal(fcs["C"], fcs["Rust"])
