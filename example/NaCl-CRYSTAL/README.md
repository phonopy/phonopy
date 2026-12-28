# CRYSTAL interface with NaCl example

This example calculates the NaCl phonon dispersions with the non-analytical
correction.

The CRYSTAL output file is `crystal.o`. This is the default file name for the
CRYSTAL interface, so the `-c crystal.o` parameter is not needed.

The CRYSTAL output file `crystal.o` includes the Born effective charges and the
dielectric tensor (from FREQCALC-INTENS-INTCPHF, see the input in the beginning
of `crystal.o`).

1. Create displaced supercells:

   ```bash
   % phonopy-init --crystal --dim="4 4 4" -d
   ```

   Complete CRYSTAL inputs can be prepared manually or with the help of a
   template (see `TEMPLATE`).

2. Create the `BORN` file for the non-analytical correction:

   ```bash
   % phonopy-crystal-born > BORN
   ```

3. Run the supercell inputs with CRYSTAL. Here `supercell-001.o` and
   `supercell-002.o` have been pre-calculated.

4. Collect forces:

   ```bash
   % phonopy-init --crystal -f supercell-*o
   ```

5. Calculate phonon dispersion data into `band.yaml` and save `band.pdf`. The
   non-analytical correction is included automatically when the `BORN` file
   exists:

   ```bash
   % phonopy -p -s --config band.conf
   ```

   Create a formatted plot in cm^{-1} units (factor = THzToCm = 33.356410):

   ```bash
   % phonopy-bandplot --factor=33.356410 --fmin=0 --ylabel="Frequency (cm\$^{-1}\$)" -o dispersion.pdf
   ```
