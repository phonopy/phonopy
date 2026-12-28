# Si QHA example

This is an example of usage of `phonopy-run-qha`, `run_qha` and `phonopy-qha`.
The POSCAR's are the conventional unit cells used to calculate thermal
properties at volumes (2x2x2 supercell, VASP 4.6.35, PBE, 3x3x3 k-points,
20x20x20 q-points for conventional unit cell, i.e., without `--pa`, and
`--tstep=2`). Experimental values may be found at
http://en.wikipedia.org/wiki/Thermal_expansion .

The following command demonstrates the quasi-harmonic approximation calculation.

```bash
% phonopy-run-qha e-v.dat phonopy_params.yaml-{-{5..1},{0..5}} -p
```

The `phonopy_params.yaml` files contain the crystal structures, the displacement
in `disp.yaml` and the forces in `vasprun_xmls.tar.lzma`. Their primitive cells
are set to the conventional unit cells, because the energies and volumes in
`e-v.dat` are those of the conventional unit cells.

`Si-QHA.py` does the same calculation with the Python function `run_qha`.

```bash
% python Si-QHA.py
```

`phonopy-qha` uses the `thermal_properties.yaml` files. It is planned to be
removed in phonopy v6.0.

```bash
% phonopy-qha e-v.dat thermal_properties.yaml-{-{5..1},{0..5}}
```

For more plots in pdf,

```bash
% phonopy-qha -s e-v.dat thermal_properties.yaml-{-{5..1},{0..5}}
```

`Si.py` plots the squared frequencies at the X point against the volume. It
reads the forces from `vasprun_xmls.tar.lzma`.

```bash
% python Si.py
```
