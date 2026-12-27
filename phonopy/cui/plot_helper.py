# SPDX-License-Identifier: BSD-3-Clause
"""Helper of the commands that draw figures."""

from __future__ import annotations


def require_matplotlib() -> None:
    """Exit with a message on how to install matplotlib if it is missing.

    Commands call this before they start a calculation whose result is drawn,
    so that a missing matplotlib is not found only after the calculation.

    """
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required to draw figures, but it could not be imported "
            f"({exc}).\n"
            "Install it by 'pip install \"phonopy[plot]\"' or "
            "'conda install -c conda-forge matplotlib-base'."
        ) from exc
