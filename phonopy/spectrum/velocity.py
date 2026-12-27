# SPDX-License-Identifier: BSD-3-Clause
"""Routines to analyze MD velocity data."""

# REMOVE-AT-V5: delete this file.

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray


class Velocity:
    """Class to calculate atomic velocities from temporal positions.

    .. deprecated::
        This class will be removed in phonopy v5.0.

    """

    def __init__(
        self,
        lattice: NDArray[np.double] | None = None,  # column vectors, in angstrom
        positions: NDArray[np.double] | None = None,  # fractional coordinates
        timestep: float | None = None,  # in femtosecond
    ) -> None:
        """Init method."""
        warnings.warn(
            "phonopy.spectrum.velocity.Velocity is deprecated and will be removed "
            "in phonopy v5.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._lattice = lattice
        self._positions = positions
        self._timestep = timestep
        self._velocities: NDArray[np.double] | None = None  # in m/s [timestep, atom, 3]

    def run(self, skip_steps: int = 0) -> None:
        """Calculate velocities."""
        pos = self._positions
        assert pos is not None
        diff = pos[(skip_steps + 1) :] - pos[skip_steps:-1]
        diff = np.where(diff > 0.5, diff - 1, diff)
        diff = np.where(diff < -0.5, diff + 1, diff)
        assert self._lattice is not None
        self._velocities = np.dot(diff, self._lattice.T * 1e5) / self._timestep

    def get_velocities(self) -> NDArray[np.double] | None:
        """Return velocities."""
        return self._velocities

    def get_timestep(self) -> float | None:
        """Return time step."""
        return self._timestep
