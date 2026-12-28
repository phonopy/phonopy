# ABINIT interface with NaCl example

This is an example of Abinit interface.

To create supercells with displacements:

```bash
% phonopy-init --abinit -c NaCl.in -d --dim="2 2 2" --amplitude=0.05
```

A perfect 2x2x2 supercell (`supercell.in`) and two 2x2x2 supercells
(`supercell-xxx.in`) of the conventional unit cell written in `NaCl.in` are
created. In addition, `phonopy_disp.yaml` file is created. The `--amplitude`
option is optionally specified for atomic displacement distance in Bohr. After
force calculations with the crystal structures in `supercell-xxx.in`, it is
needed to create `FORCE_SETS` file by

```bash
% phonopy-init --abinit -f supercell-001.out supercell-002.out
```

Here `.out` files are supposed to contain the forces on atoms calculated by
Abinit and filenames can be chosen freely. The `phonopy_disp.yaml` file has to
be put in the current directory. Now you can run phonon calculation, e.g.,

```bash
% phonopy -p --config band.conf
```
