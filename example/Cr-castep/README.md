# CASTEP interface with Cr example

This is a step-by-step example of how to calculate the phonon dispersion with
CASTEP. It is a spin-polarized example.

1. Generate supercells based on the structural parameters given in the
   `unitcell.cell` file by running:

   ```bash
   % phonopy-init -d --dim="2 2 2" --castep -c unitcell.cell
   ```

   In this example, the file `unitcell.cell` contains the initial spin values in
   the `positions_frac` block, as well as the value of the U parameter in the
   LDA+U approximation.

2. Use the `make_displ_dirs.sh` bash script to make directories with the input
   files needed to calculate the forces of the supercells.

   ```bash
   % make_displ_dirs.sh supercell.param tail.cell
   ```

   Please note that the file `supercell.param` is the standard CASTEP file with
   parameters (convergence criteria, Ecut, functional name etc.). The file
   `tail.cell` contains the k-mesh description, the U parameter value, the
   symmetry operation E, and the name of the pseudopotential.

3. Run the CASTEP calculation in the `displ-001` directory.

4. Generate the `FORCE_SETS` file by running:

   ```bash
   % phonopy-init --castep -f displ-001/supercell.castep
   ```

5. Finally, plot the phonon band structure by running the following command:

   ```bash
   % phonopy --pa="-1/2 1/2 1/2 1/2 -1/2 1/2 1/2 1/2 -1/2" --band="1/2 -1/2 1/2 0 0 0 1/4 1/4 1/4" -p
   ```
