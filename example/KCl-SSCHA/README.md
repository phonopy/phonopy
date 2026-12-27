# Example of KCl SSCHA calculation

## How to run

The displacements for the training data used in polynomial machine learning
potentials (MLPs) are generated with a command like the following, where
`POSCAR-unitcell` is the conventional unit cell of KCl and is not included in
this directory:

```
% phonopy-init --rd 120 -c POSCAR-unitcell --dim 2 2 2 --amin 0.03 --amax 1.5
```

After calculating forces using the VASP code, the `phonopy_params.yaml` file,
which contains displacements, forces, and supercell energies, is created with
the following command:

```
% phonopy-init --sp -f vasprun-{001..120}.xml
```

In this example, the file `phonopy_mlpsscha_params_KCl-120.yaml.xz` in the
example directory serves as precomputed data for KCl. To develop the MLPs using
this file, run:

```
% phonopy phonopy_mlpsscha_params_KCl-120.yaml.xz --pypolymlp --mlp-params="ntrain=100, ntest=20"
```

This command generates the `polymlp.yaml` file, which contains the developed
MLPs. The `phonopy-mlpsscha` command reads this file in the current directory.
To perform the SSCHA calculation at 300 K, execute:

```
% phonopy-mlpsscha phonopy_mlpsscha_params_KCl-120.yaml.xz -t 300 --snapshots 1000 --iterations 10 --all-force-constants -v
```

The free energies and the force constants of the iterations are stored in
`mlpsscha.hdf5`. With the `-v` option, the free energies are listed at the end:

```
  iter       F [meV]   error [meV]   (F - mean)/error
     1*      13.5704        0.2825             +395.9
     2      -98.4754        0.0889               -2.2
     3      -98.2497        0.0711               +0.4
...
```

The iterations marked by `*` are left out of the mean as the transient. When
another iteration is far from the mean compared with its error, more iterations
have to be left out.

The following Python script averages the free energies and the force constants
over the iterations after the first one, and stores the averaged force constants
in `phonopy_sscha_fc.yaml.xz`:

```python
import phonopy
from phonopy.sscha.trace import read_sscha_trace_hdf5

transient = 1  # number of iterations left out of the average

run = read_sscha_trace_hdf5("mlpsscha.hdf5")
average = run.averaged(transient)
print(f"{average.free_energy * 1e3:.4f} +/- {average.error * 1e3:.4f} meV")

ph = phonopy.load("phonopy_mlpsscha_params_KCl-120.yaml.xz", produce_fc=False)
ph.force_constants = run.averaged_force_constants(transient)
ph.save(
    "phonopy_sscha_fc.yaml",
    settings={"force_sets": False, "displacements": False, "force_constants": True},
    compression=True,
)
```

These SSCHA force constants can be compared with
`phonopy_sscha_fc_JPCM2022.yaml.xz`, which is explained in the last section. The
phonon band structures corresponding to these force constants can be plotted and
compared using the following commands:

```
% phonopy phonopy_sscha_fc_JPCM2022.yaml.xz --band auto
% mv band.yaml band-JPCM2022.yaml
% phonopy phonopy_sscha_fc.yaml.xz --band auto
% phonopy-bandplot band.yaml band-JPCM2022.yaml
```

The calculation is explained in more detail in the phonopy documentation, on the
page "Temperature dependent force constants using pypolymlp and symfc".

## SSCHA free energy of saved force constants

The free energy of an iteration in `mlpsscha.hdf5` belongs to the force
constants that the iteration sampled. The averaged force constants are not those
of any iteration, so their free energy is not in the file. `sscha_free_energy.py`
calculates it. It samples displacements from the force constants in a given file
and evaluates the supercell energies with the MLPs, so `polymlp.yaml` has to be
present:

```
% python sscha_free_energy.py phonopy_sscha_fc.yaml.xz -t 300 --rd 1000
```

## Comparison with the reported result

The file `phonopy_sscha_fc_JPCM2022.yaml.xz` contains the full *ab initio* SSCHA
force constants for a 2x2x2 supercell of the conventional unit cell, as
calculated in the study by A. Togo *et al.*, J. Phys.: Condens. Matter **34**,
365401 (2022). The SSCHA force constants from the final iteration are expected
to closely resemble these force constants if the MLPs are good.

The files `phonopy_fc222_JPCM2022.yaml.xz` and `phonopy_fc444_JPCM2022.yaml.xz`
provide the harmonic force constants for 2x2x2 and 4x4x4 supercells,
respectively, as calculated in the same study. To compute a
temperature-dependent phonon band structure for a 4x4x4 supercell, an
approximation was employed where the SSCHA force constants for the 2x2x2
supercell were embedded into the harmonic force constants of the 4x4x4
supercell.

This embedding process involved first interpolating the SSCHA and harmonic force
constants of the 2x2x2 supercell to match those of the 4x4x4 supercell. The
difference between the interpolated SSCHA and harmonic force constants was then
added to the harmonic force constants for the 4x4x4 supercell. The detailed
procedure is described in A. Togo *et al.*, *J. Phys.: Condens. Matter* **35**,
353001 (2023). The Python script `embed_sscha_fc.py` automates this embedding
process.

Finally, for KCl, the difference in the phonon band structure between the 2x2x2
and 4x4x4 supercells was negligible. Consequently, this technique was not
particularly necessary.
