# SIESTA interface with Si example

This is an example of the Siesta interface.

To create supercells with displacements:

```bash
% phonopy-init --siesta -c Si.fdf -d --dim="3 3 3" --amplitude=0.04
```

A perfect 3x3x3 supercell (`supercell.fdf`) and one 3x3x3 supercells
(`supercell-xxx.in`) of the conventional unit cell written in `Si.fdf` are
created. In addition, `phonopy_disp.yaml` file is created. After force
calculation with the crystal structure in `supercell-001.fdf`, it is needed to
create `FORCE_SETS` file by

```bash
% phonopy-init --siesta -f disp-001/Si.FA
```

Here the `.FA` file contains the forces on atoms calculated by Siesta. The
`phonopy_disp.yaml` file has to be put in the current directory. Now you can run
phonon calculation, e.g.,

```bash
% phonopy -p --band="1/2 1/2 1/2  0.0 0.0 0.0  0.0 1/2 1/2  1.0 1.0 1.0"
```

You can run the `run_example.sh` bash script to perform all the above commands
and run the Siesta calculation (need to have Siesta installed). Be aware that
this calculation is not converged and serves only to show the workflow of a
siesta-phonopy calculation.
