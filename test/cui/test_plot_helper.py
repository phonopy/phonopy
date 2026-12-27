# SPDX-License-Identifier: BSD-3-Clause
"""Tests of the helper of the commands that draw figures."""

from __future__ import annotations

import subprocess
import sys

import pytest

from phonopy.cui.plot_helper import require_matplotlib


def test_require_matplotlib(monkeypatch: pytest.MonkeyPatch):
    """Without matplotlib, the message tells how to install it."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(SystemExit, match=r"pip install \"phonopy\[plot\]\""):
        require_matplotlib()


def test_import_without_matplotlib():
    """All modules of phonopy can be imported without matplotlib.

    This runs in a new process, because the modules may already be imported in
    this one.

    """
    code = """
import importlib, pathlib, sys
sys.modules["matplotlib"] = None
sys.modules["mpl_toolkits"] = None
import phonopy
root = pathlib.Path(phonopy.__file__).parent
for path in sorted(root.rglob("*.py")):
    parts = path.relative_to(root.parent).with_suffix("").parts
    importlib.import_module(".".join(parts))
"""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
