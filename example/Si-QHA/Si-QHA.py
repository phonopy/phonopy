"""Example of the quasi-harmonic approximation by run_qha for Si."""

import matplotlib.pyplot as plt
import numpy as np

import phonopy
from phonopy import run_qha
from phonopy.qha.plot import plot_qha


def main() -> None:
    """Calculate the thermal expansion and show the main results."""
    phonopys = [phonopy.load(f"phonopy_params.yaml-{i}") for i in range(-5, 6)]
    internal_energies = np.loadtxt("e-v.dat")[:, 1]
    temperatures = np.arange(0, 1011, 10)
    result = run_qha(
        phonopys, temperatures, internal_energies, exclude_gamma_acoustic=True
    )

    print("T (K)  V (angstrom^3)  Thermal expansion (1/K)")
    for temperature, volume, expansion in zip(
        result.temperatures[::10],
        result.equilibrium_volumes[::10],
        result.thermal_expansion[::10],
        strict=True,
    ):
        print(f"{temperature:5.0f}  {volume:14.4f}  {expansion:23.4e}")

    plot_qha(result)
    plt.show()


if __name__ == "__main__":
    main()
