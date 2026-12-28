# SIESTA interface with graphene example

This is an example of the Siesta interface.

To create supercells with displacements:

```bash
% phonopy-init --siesta -c Gr.fdf -d --dim="3 3 1"
```

A perfect 3x3x1 supercell (`supercell.fdf`) and one 3x3x1 supercells
(`supercell-xxx.in`) of the conventional unit cell written in `Gr.fdf` are
created. In addition, `phonopy_disp.yaml` file is created. After force
calculation with the crystal structure in `supercell-001.fdf`, it is needed to
create `FORCE_SETS` file by

```bash
% phonopy-init --siesta -f disp-001/Gr.FA
```

Here the `.FA` file contains the forces on atoms calculated by Siesta. The
`phonopy_disp.yaml` file has to be put in the current directory. Now you can run
phonon calculation, e.g.,

```bash
% phonopy -p --band="0.0 0.0 0.0 1/4 0.0 0.0  0.5 0.0 0.0  2/3 -1/3 1/2 1/3 -1/6 0.0  0.0 0.0 0.0"
```

You can run the `run_example.sh` bash script to perform all the above commands
and run the Siesta calculation (need to have Siesta installed). Be aware that
this calculation is not converged and serves only to show the workflow of a
siesta-phonopy calculation.
