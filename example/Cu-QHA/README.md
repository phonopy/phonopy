# Cu QHA example

VASP 5.4.4 was used with PBEsol as xc-functional. PW-cutoff-energy 480 eV,
Methfessel-Paxton scheme with 0.2 eV smearing width, 16x16x16 k-point mesh for
conventional unit cell, and 2x2x2 supercell were employed.

To run example with temperature independent electronic energy,

```bash
% phonopy-run-qha e-v.dat phonopy_params.yaml-{00..10} --tmax 1300 -p
```

The `phonopy_params.yaml` files contain the crystal structures, the
displacements and the forces. Their primitive cells are set to the conventional
unit cells, because the energies and volumes in `e-v.dat` are those of the
conventional unit cells.

To include the electronic contribution, `electronic_states.hdf5` is created from
`vasprun.xml`'s of the unit cells, and it is given to `phonopy-run-qha`.

```bash
% tar xvf vasprun.xmls.tar.lzma
% phonopy-vasp-efe --es vasprun.xmls/vasprun.xml-{00..10}
% phonopy-run-qha e-v.dat phonopy_params.yaml-{00..10} --tmax 1300 --electronic-states electronic_states.hdf5 -p
```

The 16x16x16 k-point mesh is used to keep this example small. For actual
calculations, check the convergence of the thermal expansion with respect to the
k-point mesh of the electronic states.

`phonopy-qha` uses the `thermal_properties.yaml` files. It is planned to be
removed in phonopy v6.0. With temperature independent electronic energy,

```bash
% phonopy-qha -p --tmax=1300 e-v.dat thermal_properties.yaml-{00..10}
```

or with temperature dependent electronic free energy,

```bash
% phonopy-qha -p --tmax=1300 --efe fe-v.dat e-v.dat thermal_properties.yaml-{00..10}
```

`phonopy-qha` does not include the electronic heat capacity. The heat capacity
at constant pressure is therefore smaller than that of `phonopy-run-qha`.

The format of the `fe-v.dat` file is as follows. The first column gives
temperatures. The remaining columns are for electronic free energies with
different volumes. The order of columns (except for temperature column) has to
correspond to that of `thermal_properties.yaml` files to be passed to
`phonopy-qha` command, i.e., `thermal_properties.yaml-{00..10}` in the above
example.

`fe-v.dat` was created from `vasprun.xml`'s of unit cell electronic structure
calculations by

```
energy(sigma->0) - energy(T=0) + energy(T) - entropy(T) * T
```

where energy(sigma->0) is that found in VASP result, and energy(T) and
entropy(T) are computed at fixed electronic DOS and eigenvalues obtained from
VASP results with Fermi-Dirac distribution. A script to do this is prepared.
`fe-v.dat` and `e-v.dat` are created by

```bash
% phonopy-vasp-efe --tmax=1500 vasprun.xml-{00..10}
```

`vasprun.xml-{00..10}` are obtained by unzipping `vasprun.xmls.tar.lzma`.
