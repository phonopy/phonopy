# PWmat interface with NaCl example

Details are presented on the phonopy document at
http://phonopy.github.io/phonopy/examples.html. Shortly the usage is shown here,
too.

The supercells with displacements were created by

```bash
% phonopy-init --pwmat -d --dim 2 2 2 --pa auto -c atom.config
```

`FORCE_SETS` is obtained by

```bash
% phonopy-init --pwmat -f force-001/OUT.FORCE force-002/OUT.FORCE
```

Band structure is plotted by

```bash
% phonopy -p --band="0.0 0.0 0.0  0.5 0.0 0.0  0.5 0.5 0.0  0.0 0.0 0.0  0.5 0.5 0.5"
```

PDOS is plotted by:

```bash
% phonopy -p --mesh="15 15 15" --pdos="1, 2"
```
