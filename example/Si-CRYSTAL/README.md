# CRYSTAL interface with Si example

This example calculates the Si phonon dispersions.

The CRYSTAL output file is `crystal.o`. This is the default file name for the
CRYSTAL interface, so the `-c crystal.o` parameter is not needed.

1. Create displaced supercells:

   ```bash
   % phonopy-init --crystal --dim="4 4 4" -d
   ```

   Complete CRYSTAL inputs can be prepared manually or with the help of a
   template (see `TEMPLATE`).

2. Run the supercell input with CRYSTAL. Here `supercell-001.o` has been
   pre-calculated with CRYSTAL17 at the DFT-PBE0/SVP level of theory.

3. Collect forces:

   ```bash
   % phonopy-init --crystal -f supercell-*o
   ```

4. Calculate phonon dispersion data into `band.yaml` and save `band.pdf`:

   ```bash
   % phonopy -p -s --config band.conf
   ```

   Create a formatted plot in cm^{-1} units (factor = THzToCm = 33.356410):

   ```bash
   % phonopy-bandplot --factor=33.356410 --fmin=0 --ylabel="Frequency (cm\$^{-1}\$)" -o dispersion.pdf
   ```
