# SPDX-License-Identifier: BSD-3-Clause
"""Tests of the deprecation of the C extension selected by lang="C"."""

# REMOVE-AT-V5: delete this file with the C extension.

from __future__ import annotations

import pathlib
import warnings

import pytest

import phonopy
import phonopy.api_phonopy as api_phonopy_module
import phonopy.cui.load as load_module
from phonopy import Phonopy
from phonopy._lang import LANG_C_DEPRECATION_MESSAGE

cwd = pathlib.Path(__file__).parent


def _lang_c_warnings(
    records: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [w for w in records if 'lang="C" is deprecated' in str(w.message)]


def _make_fake_phonopy(real_phonopy: type[Phonopy]):
    """Return a Phonopy factory that warns as Phonopy(lang="C") would.

    Without the C extension, Phonopy.__init__ and phonopy.load turn "C" into
    "Rust" after warning, so the second warning of an inner Phonopy(lang="C")
    happens only with the C extension.  This factory gives that warning and
    then makes the instance with lang="Rust".

    """

    def fake_phonopy(*args, **kwargs) -> Phonopy:
        if kwargs.get("lang") == "C":
            warnings.warn(LANG_C_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
        kwargs["lang"] = "Rust"
        return real_phonopy(*args, **kwargs)

    return fake_phonopy


@pytest.fixture
def ph_nacl_cell() -> Phonopy:
    """Return Phonopy of NaCl without force constants."""
    return phonopy.load(cwd / "phonopy_disp_NaCl.yaml", produce_fc=False, log_level=0)


def test_phonopy_lang_c(ph_nacl_cell: Phonopy):
    """Phonopy(lang="C") warns once, at the line of the caller."""
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        Phonopy(
            ph_nacl_cell.unitcell,
            ph_nacl_cell.supercell_matrix,
            primitive_matrix=ph_nacl_cell.primitive_matrix,
            lang="C",
        )
        Phonopy(
            ph_nacl_cell.unitcell,
            ph_nacl_cell.supercell_matrix,
            primitive_matrix=ph_nacl_cell.primitive_matrix,
        )
    lang_c = _lang_c_warnings(records)
    assert len(lang_c) == 1
    assert lang_c[0].category is DeprecationWarning
    assert pathlib.Path(lang_c[0].filename) == pathlib.Path(__file__)


def test_load_lang_c(ph_nacl_cell: Phonopy):
    """phonopy.load(lang="C") warns once, at the line of the caller."""
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        phonopy.load(
            unitcell=ph_nacl_cell.unitcell,
            supercell_matrix=ph_nacl_cell.supercell_matrix,
            primitive_matrix="F",
            produce_fc=False,
            lang="C",
            log_level=0,
        )
    lang_c = _lang_c_warnings(records)
    assert len(lang_c) == 1
    assert pathlib.Path(lang_c[0].filename) == pathlib.Path(__file__)


def test_load_lang_c_with_c_extension(
    ph_nacl_cell: Phonopy, monkeypatch: pytest.MonkeyPatch
):
    """phonopy.load does not repeat the warning of the Phonopy it makes."""
    monkeypatch.setattr(load_module, "resolve_lang", lambda lang: lang)
    monkeypatch.setattr(load_module, "Phonopy", _make_fake_phonopy(Phonopy))
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        phonopy.load(
            unitcell=ph_nacl_cell.unitcell,
            supercell_matrix=ph_nacl_cell.supercell_matrix,
            primitive_matrix="F",
            produce_fc=False,
            lang="C",
            log_level=0,
        )
    assert len(_lang_c_warnings(records)) == 1


def test_replicate_lang_c(ph_nacl_cell: Phonopy, monkeypatch: pytest.MonkeyPatch):
    """Phonopy.replicate does not repeat the warning of lang="C"."""
    monkeypatch.setattr(api_phonopy_module, "Phonopy", _make_fake_phonopy(Phonopy))
    ph_nacl_cell._lang = "C"
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        ph_nacl_cell.replicate()
    assert len(_lang_c_warnings(records)) == 0
