(changelog)=

# Change Log

## Dec-26-2026: Version 4.16.0

- phonors 0.10 is required.
- The dipole-dipole part of the Gonze-Lee NAC and its derivative with respect to
  _q_ are calculated as the sum of a reciprocal-space sum and a real-space sum.
  The real-space sum was omitted before. The equations are given in
  {ref}`dipole_dipole_interaction`.
- Bug fix: With the NAC method of Wang, the direction given for the
  {math}`\Gamma` point was used also at the other _q_-points. The mode Grueneisen
  parameters along band paths that do not go through {math}`\Gamma` were wrong,
  and so were the results of `Phonopy.run_qpoints` with `nac_q_direction` at
  _q_-points other than {math}`\Gamma`.
- The symmetry search of large supercells is faster.

## Dec-25-2026: Version 4.15.1

- phonors 0.10 or later is excluded. The functions for Gonze-Lee NAC will change
  in phonors 0.10, and they do not work with this version of phonopy.

## Dec-23-2026: Version 4.15.0

- phonors 0.9.1 or later is required.
- The default `CUTOFF_FREQUENCY` for the thermal properties is 0.01 THz. It was
  0 before. The computed frequencies of the acoustic modes at {math}`\Gamma` are
  not exactly zero. With the cutoff of 0, the acoustic modes with small positive
  frequencies were included in the thermal properties. The new default excludes
  these modes. The thermal properties do not change when no phonon mode has a
  frequency between 0 and 0.01 THz. To use the previous default, set
  `CUTOFF_FREQUENCY = 0`.
- Bug fix: For some primitive cells whose basis vectors are not orthogonal, the
  Gonze-Lee NAC did not include all the reciprocal lattice vectors within the
  cutoff radius. An example is a face-centered orthorhombic crystal with a large
  ratio of the lattice parameters. The phonon frequencies with NAC can change
  for such crystals.
- {ref}`symmetry_adapted_tag` (`--symmetry-adapted`, and `is_symmetry_adapted`
  of `Phonopy` and `phonopy.load`) finds the degenerate bands at each _q_-point
  from the symmetry of the _q_-point. It is used for the band structure, the
  mesh sampling, the calculation at given _q_-points and the irreducible
  representations. In Python, `degenerate_ids` of the result objects of the band
  structure, the mesh sampling and the calculation at given _q_-points gives the
  sets of degenerate bands. The default is off, and it will be on in v5. The
  theory is described in {ref}`phonon_irreps` and {ref}`symmetry_adapted_modes`.
- {ref}`v5_tag` (`--v5`) turns on `EXCLUDE_GAMMA_ACOUSTIC` and
  `SYMMETRY_ADAPTED`, which will be on by default in v5.
- {ref}`exclude_gamma_acoustic_tag` (`--exclude-gamma-acoustic`) also applies to
  the random displacements at a temperature. Without it, a warning is printed
  when an acoustic mode at {math}`\Gamma` is given an amplitude.
- `symmetrize_force_constants` and `symmetrize_force_constants_by_space_group`
  in `phonopy.harmonic.force_constants` accept compact force constants, for
  which the new parameter `primitive` is necessary.
  `Phonopy.symmetrize_force_constants_by_space_group` raised `IndexError` for
  compact force constants before.
- `phonopy-anisotropic-qha` writes the minimized free energy at each temperature
  in `free_energy-temperature.dat`.
- The C extension is deprecated, and it will be removed in v5. This includes
  `lang="C"` of `Phonopy` and `phonopy.load`, `--legacy-backend` and
  `USE_LEGACY_BACKEND`.
- The following tags and options are deprecated, and they will be removed in v5.
  The `phonopy` command prints a warning when they are used. The replacements
  are described in {ref}`migration_v5`.
  - `IRREPS_SYMMETRY_ADAPTED` (`--irreps-symmetry-adapted`)
  - `BAND_INDICES` (`--band-indices`)
  - `CUTOFF_RADIUS` (`--cutoff-radius`)
  - `MP` (`--mp`), `--amin` and `--temperature`
- `Phonopy.set_force_constants_zero_with_radius` and the `symmetry_adapted`
  parameter of `Phonopy.run_irreps` are deprecated, and they will be removed in
  v5.
- Bug fix: The value 0 given to command options such as `--cutoff-frequency`,
  `--random-seed` and `--tmin` was ignored.
- The `phonopy` command stops with an error message when `TSTEP`, `FPITCH`,
  `FREQUENCY_CONVERSION_FACTOR`, `GV_DELTA_Q` or `SYMMETRY_TOLERANCE` is not
  positive, and when a negative `FMIN` is given for the thermal displacements.
- YAML files are read with the safe loader of PyYAML, which does not run Python
  code written in a YAML file.

## Dec-06-2026: Version 4.14.0

- Major refactoring of `VelocityMatrix`.
- `perturbation` and `degeneracy_lifting_direction` of `VelocityMatrix.run`,
  `rotations_cartesian` and `reciprocal_operations` of `VelocityMatrix`, and
  `VelocityMatrix.group_velocities` are deprecated, and they will be removed
  in v5. `VelocityMatrix` is no longer a subclass of `GroupVelocity`.

## Dec-01-2026: Version 4.13.0

- `penalty` in {ref}`fc_calculator_options_tag` (`--fc-calc-opt`) for symfc.
  With it, the least-squares fit of the force constants is solved with ridge
  regression. Its use is not encouraged in general; when the displacement-force
  dataset does not determine all the force constants, add supercells with
  displacements. symfc 1.9 or later is required.
- With symfc, an unknown key, an option not written as `key = value`, and a
  value that cannot be read in {ref}`fc_calculator_options_tag` are errors.
  Before, they were ignored, some of them without a warning.

## Nov-30-2026: Version 4.12.0

- phonopy is built as a pure Python package with setuptools, and PyPI has one
  wheel for all platforms. `pip install` no longer builds the C extension, and
  the environment variable `PHONOPY_NO_C_EXT` is no longer used. The
  computationally heavy parts run in phonors, as before. The C extension is
  needed only for `lang="C"` and `--legacy-backend`. It is built by hand with
  CMake; see {ref}`install_c_extension`. Without the C extension, these options
  fall back to the Rust backend.
- Bug fix: The atom-projected moments of the phonon DOS with a frequency range
  (`freq_min` and `freq_max`) were normalized for each Cartesian direction
  separately, and the three results were averaged. The three Cartesian
  components are now summed before the normalization, as in the atom-projected
  DOS. The moments over all frequencies do not change.
- `Phonopy.replicate` and the methods using it pass `distinguish_symbol_index`
  and `lang` to the new `Phonopy` instance. Before, the new instance used the
  default values of these parameters.
- `hermitianize_dynamical_matrix` of `Phonopy` is deprecated, and it will be
  removed in v5. The dynamical matrix is always Hermitianized.
  `get_dynamical_matrix(..., hermitianize=False)` in
  `phonopy.harmonic.dynamical_matrix` gives the dynamical matrix without it.
- `group_velocity_delta_q` of `Phonopy` and the `GV_DELTA_Q` tag are
  deprecated, and they will be removed in v5. Group velocities are calculated
  with the analytical derivative of the dynamical matrix by default. Finite
  difference remains available with `GroupVelocity(q_length=...)`.
- Command-line option names with underscores, deprecated since v1.12.2, will
  not be accepted in v5. The deprecation warning says so. An empty
  command-line argument no longer raises `IndexError`.
- `phonopy.load` with a phonopy.yaml-like file accepts `primitive_matrix`
  given as a NumPy array. Before, it raised `ValueError`.
- The thermal displacements are computed from the thermal displacement
  matrices in one loop over the mesh. The results agree with those of v4.11.0
  within 4e-14 (relative) for Si and SnO2.

## Nov-21-2026: Version 4.11.0

- phonors 0.9.0 or later is required.
- Bug fix: With zero magnetic moments, spglib returns a grey magnetic space
  group, in which every operation appears with and without time reversal.
  `Symmetry.symmetry_operations` had each of these operations twice, and the
  symfc projector failed with `IndexError`. Each operation now appears once.
- `Phonopy` raises `ValueError` when a lattice vector of the primitive cell
  moves an atom onto an atom with a different magnetic moment. Before, the
  primitive cell kept the magnetic moment of one of these atoms, and the
  primitive matrix was accepted. A lattice vector that reverses every magnetic
  moment is still accepted.
- `PhonopyAtoms` copies `species_ids` that is given to it. Before, the array
  was shared with the caller and between a cell and its copy.
- Bug fix: `reciprocal_lattice` in `modulation.yaml` was wrong when the matrix
  of the basis vectors was not symmetric.
- The phase of a modulation is measured from the element of the eigenvector
  with the largest magnitude. The elements of atoms related by lattice
  translations have the same magnitude, and the element chosen among them
  depended on rounding errors. The first of these elements is chosen now.
- `modulation.yaml` has the phonopy version at the top, and its crystal
  structures are written in the same format as in `phonopy.yaml`.
- The second derivative of the dynamical matrix is removed. It was an
  experimental feature that was correct only without NAC or with the NAC of
  Wang.
- `mode_cv` of `phonopy.phonon.thermal_properties`, deprecated in v4.10.0, is
  removed.
- `is_trigonal` of `Phonopy.generate_displacements`, the `--trigonal` option
  and the `TRIGONAL` tag are deprecated. They were not documented, and they
  will be removed in v5.
- The `get_*_dict` methods of `Phonopy` and `PhonopyQHA`, and `PhonopyQHA`
  itself, are kept until v6.0. The migration guide to v5 said that they were
  removed in v5.0.
- `VelocityMatrix` moved from phono3py to `phonopy.phonon.velocity_matrix`.

## Nov-06-2026: Version 4.10.0

- Bug fix: `phonopy.load` and
  `Phonopy.symmetrize_force_constants(use_symfc_projector=True)` symmetrize
  force constants by the symfc projector. Symfc searched the space group by
  itself from the atomic positions and numbers, with its tolerance of 1e-5. The
  projector now imposes the symmetry operations of `Phonopy.symmetry`, and symfc
  uses `symprec` of phonopy as its tolerance.
- With magnetic moments, the symfc projector imposed the space group of the
  crystal structure, where the magnetic moments were ignored. It now imposes
  the rotations and translations of the magnetic space group, where time
  reversal is ignored. The force constants change when the magnetic space group
  does not contain every operation of the space group, with or without time
  reversal.
- With `is_symmetry=False`, the force constants symmetrized by the symfc
  projector change. The only symmetry operations of `Phonopy.symmetry` are
  lattice translations, so the projector does not impose the space group.
- With a `symprec` larger than 1e-5, the force constants symmetrized by the
  symfc projector can change. For example, when the atoms of NaCl are about
  1e-3 Angstrom away from their symmetric positions and `symprec=1e-2` is used,
  phonopy finds the full space group, but symfc with its tolerance of 1e-5 found
  only a part of it. The projector now imposes the full space group.
- `symmetrize_by_projector` has the new keyword argument `symmetry`. When this
  argument is not given, symfc searches the space group by itself as before.
- symfc>=1.8 is required.
- The phonon population of thermal displacements is calculated at every
  temperature above 0 K. It was set to zero at and below 1 K. Thermal
  displacements use `bose_einstein_dist`, which is written with `exp(-x)` and
  does not overflow at low temperature.
- A negative `freq_min` of thermal displacements raises `ValueError`.
- `bose_einstein_dist` moved to `phonopy.phonon.thermal_properties`. The old
  location in `phonopy.phonon.random_displacements` is deprecated.
- `phonopy.phonon.thermal_properties.mode_cv` is deprecated. It is not used in
  phonopy and will be removed.
- Parsing `vasprun.xml` is faster.

## Nov-05-2026: Version 4.9.0

- The Niggli and Delaunay reductions of `get_reduced_bases` are done by
  phonopy (`phonopy.structure.lattice_reduction`) instead of spglib. Where
  spglib succeeds, the reduced basis vectors are the same as those of spglib
  within rounding. The reductions also succeed for lattices for which spglib
  failed: lattices for which the steps of the Niggli reduction cycle at the
  tolerance, and strongly skewed lattices that need more than 1000 steps.
- `phonopy.phonon.grid.relocate_BZ_grid_address` is public. It returns the
  grid addresses of the generalized regular grid relocated into the first
  Brillouin zone, with all the images of the grid points on the BZ surface.
  It was named `_relocate_BZ_grid_address`.

## Oct-24-2026: Version 4.8.6

- Bug fix: `GridMatrix` did not use the GR-grid for a primitive cell whose
  magnetic moments are all zero. With zero magnetic moments, every symmetry
  operation appears also with time reversal, and the cell was judged as a
  non-primitive cell.

## Oct-24-2026: Version 4.8.5

- Maintenance release.

## Oct-23-2026: Version 4.8.4

- `-0.0` is written as `0.0` in the yaml output of crystal structures,
  displacement datasets, forces, force constants and NAC parameters (e.g.,
  `phonopy_disp.yaml`, `phonopy.yaml` and `str(PhonopyAtoms)`), and in the
  lattice vectors of `POSCAR` and of the pw.x input. The values themselves
  are unchanged.
- In the phonopy.yaml mode, a file given as the positional argument, by `-c`
  or by `CELL_FILENAME` that is not readable as a phonopy.yaml-like file is
  an error. It was silently replaced by `phonopy_disp.yaml` or `phonopy.yaml`
  of the current directory. A supercell matrix given by `DIM` that differs
  from that of the phonopy.yaml is reported.

## Oct-10-2026: Version 4.8.3

- `phonopy-vasp-efe` takes energy(sigma->0) from `vasprun.xml`. The way the
  energies are written in `vasprun.xml` changed in VASP 6, and for VASP 6
  the energy without entropy had been taken instead. energy(sigma->0) is now
  taken for both VASP 5 and VASP 6.
- The energy grid of the electronic thermal properties by the linear
  tetrahedron method is placed so that the chemical potential at 0 K is at
  the midpoint of two adjacent grid points. The electronic free energies
  change slightly.
- `--electronic-window` and `--electronic-spacing` options of
  `phonopy-vasp-efe`, and `electronic_window`, `electronic_spacing` and
  `symmetrize_tetrahedra` parameters of `run_qha`.
- The phonon heat capacity and entropy are computed by expressions that are
  numerically stable at low temperature.

## Oct-09-2026: Version 4.8.2

- Python 3.10 is no longer supported. Python 3.11 or later is required.
- Electronic thermal properties are updated. See
  {ref}`electronic_thermal_properties`.
- The first parameter of `phonopy.file_IO.parse_FORCE_SETS` is `filename`,
  and `natom` is given as a keyword argument. Giving the number of atoms as
  the first argument still works and is deprecated. `to_type2` of
  `parse_FORCE_SETS` and `parse_FORCE_SETS_from_strings` is deprecated; use
  `phonopy.structure.dataset.get_displacements_and_forces` to get the
  displacements and forces of a type-1 dataset as arrays.
- Writing type-2 FORCE_SETS raises an error when the displacements and the
  forces have different shapes.

## Oct-04-2026: Version 4.8.1

- `rounding` option (`"nearest"` or `"ceiling"`) of `length2mesh`,
  `GridMatrix`, and `BZGrid`. The default `"nearest"` is unchanged.

## Oct-02-2026: Version 4.8.0

- Bug fix: the Born effective charges that `phonopy-vasp-born` read from
  `vaspout.h5` were transposed. `vaspout.h5` stores the Born effective charge
  tensor of each atom transposed relative to `vasprun.xml`, and phonopy did
  not transpose it back. The NAC parameters were wrong when a tensor is not
  symmetric. This bug was present since v4.4.0.
- `IRREPS_SYMMETRY_ADAPTED` tag (`--irreps-symmetry-adapted`, and
  `symmetry_adapted` of `Phonopy.run_irreps`). When it is on, the degenerate
  bands in the `IRREPS` calculation are found from the representation of the
  little group of _q_, and not from how close their frequencies are. The
  default is off. See {ref}`symmetry_adapted_modes`.
- phonors 0.6.0 or later is required.

## Sep-27-2026: Version 4.7.2

- Fix two tests that failed on Windows when acoustic modes at Gamma entered
  the thermal displacement matrices. The tests now set `FMIN`. No change in
  the calculations.

## Sep-27-2026: Version 4.7.1

- `exclude_gamma_acoustic` (`EXCLUDE_GAMMA_ACOUSTIC`, `--exclude-gamma-acoustic`)
  now also applies to the thermal displacements and the thermal displacement
  matrices (`TDISP`, `TDISPMAT`, `Phonopy.run_thermal_displacements` and
  `Phonopy.run_thermal_displacement_matrices`). It is off by default in v4.x and
  will be on by default in v5.0. See {ref}`migration_v5`.
- Without this option, a `GammaAcousticWarning` is issued when an acoustic mode
  at Gamma enters the sums of the thermal displacements. With the default
  `FMIN` of 0, such a mode makes the thermal displacements meaningless.

## Sep-27-2026: Version 4.7.0

- Experimental `--symmetrize-tetrahedra` option of `phonopy-vasp-efe` and
  `phonopy-anisotropic-qha`. It averages the tetrahedron weights of the
  electronic free energy over the point group. See {ref}`migration_v5`.
- Bug fix: the phonon DOS by the tetrahedron method used the wrong grid when a
  sampling mesh given by a length was rebuilt as a generalized regular grid.
  The frequencies were placed at q-points they did not belong to. This bug was
  present since v4.0.0. The DOS is now computed on the grid of the mesh.
- In the tetrahedron method, when a sampling frequency was exactly equal to the
  frequency at a vertex of a tetrahedron, the tetrahedron gave zero weight. It
  now gives the weight that the frequencies close to the vertex frequency give.
  Results computed by the tetrahedron method may therefore change slightly.
- `Phonopy.symmetrize_force_constants_by_space_group` and the averaging of the
  Born effective charges run faster. `phonopy.harmonic.force_constants.set_tensor_symmetry_PJ` is
  deprecated. Use `symmetrize_force_constants_by_space_group` instead.
- Removed without a deprecation period: the module
  `phonopy.phonon.tetrahedron_mesh` with `TetrahedronMesh`,
  `get_all_tetrahedra_relative_grid_address` and
  `get_tetrahedra_integration_weight` of `phonopy.phonon.tetrahedron_method`,
  and `get_grid_point_from_address_py` of `phonopy.phonon.grid`.
  `get_tetrahedra_frequencies` is now in `phonopy.phonon.tetrahedron_method`,
  and `TetrahedronMethod` is written in pure Python.
- Phonopy requires phonors 0.5.0 or later.

## Sep-24-2026: Version 4.6.0

- Experimental release of {ref}`the anisotropic thermal expansion
  <aniso-thermal-expansion>`. The lattice parameters are sampled on a grid, and
  the free energy is minimized over them at each temperature, so that each
  crystal axis has its own thermal expansion coefficient. The commands are
  `phonopy-strain-cells`, `phonopy-anisotropic-qha-dataset` and
  `phonopy-anisotropic-qha`. The command-line options, the
  `aniso_qha_dataset.hdf5` layout and the APIs may change between releases
  without a deprecation period. The details of the implementation are
  described in <https://arxiv.org/abs/2609.24336>.
- NEW {ref}`EXCLUDE_GAMMA_ACOUSTIC <exclude_gamma_acoustic_tag>` tag,
  `--exclude-gamma-acoustic` option and `exclude_gamma_acoustic` keyword of
  `Phonopy.run_thermal_properties`. They exclude the three acoustic modes at
  {math}`\Gamma` from the free energy, the entropy, the heat capacity and the
  zero-point energy. The acoustic modes are taken to be the three modes at
  {math}`\Gamma` with the smallest absolute frequencies {math}`|\nu|`. An
  imaginary mode is stored as a negative frequency, so a large imaginary mode is
  not taken for an acoustic one. The default is off in this version. Phonopy prints a warning when an
  acoustic mode at {math}`\Gamma` enters the sums, and the default will change
  to on in phonopy v5.
- Behavior change: `phonopy-mlpsscha` and `MLPSSCHA` exclude the three acoustic
  modes at {math}`\Gamma` from the harmonic part of the SSCHA free energy by
  default. The free energies therefore differ from those of phonopy 4.5.
  `--no-exclude-gamma-acoustic` (`exclude_gamma_acoustic=False`) recovers the
  previous behavior.
- `QHAResult.entropy_temperature` and `QHAResult.enthalpy_temperature` give the
  entropy and the enthalpy of the system at constant pressure. The entropy is
  taken from a polynomial fit of {math}`S(V)` at the equilibrium volume, and
  the enthalpy is {math}`H = G + TS`. The deprecated `PhonopyQHA` has the same
  two properties. (PR #988 by @shaneraphel)
- Behavior change: the arrays of `QHAResult` returned by `run_qha` are in eV,
  angstrom and K. Entropies and heat capacities are in eV/K, and bulk moduli
  are in eV/angstrom^3. They were in J/K/mol and GPa before. The `pressure`
  argument of `run_qha` stays in GPa. The files written by
  `phonopy.qha.output` are converted back and are unchanged.
- `BZGrid.gp_Gamma` returns `None` for a grid that does not contain
  {math}`\Gamma`, such as a mesh shifted by half a grid spacing. Before, it
  returned the grid point at address (0, 0, 0), which is not {math}`\Gamma` on
  such a grid. `Mesh.gamma_index` gives the index of {math}`\Gamma` among the
  irreducible q-points, or `None`.
- The pypolymlp interface requires pypolymlp 0.21.3 or later.

## Sep-08-2026: Version 4.5.0

- Added the Octopus code interface and {ref}`its documentation
  <octopus_interface>`. `--octopus` runs the phonopy command through it, and
  `phonopy-octopus-born` writes `BORN` from an Octopus calculation.
- NEW `phonopy-mlpsscha` runs one SSCHA calculation, at one temperature, with a
  pypolymlp potential, and writes its iterations to `mlpsscha.hdf5`, which
  `phonopy.sscha.trace.read_sscha_trace_hdf5` reads back as an `SSCHATrace`.
  `--all-force-constants` keeps the force constants of every iteration, so
  that a transient can be dropped and the rest averaged afterwards.
  {ref}`The SSCHA page <polymlp-sscha>` is rewritten around the command.
- The `--sscha` option of the `phonopy` command is deprecated in favor of
  `phonopy-mlpsscha` and warns when used. It still runs, and no page documents
  it any more. `phonopy-mlpsscha` takes the potential as a file, so a run that
  used to train it in the same call becomes two: `phonopy --pypolymlp ...` to
  write `polymlp.yaml`, then `phonopy-mlpsscha`.
- `MLPSSCHA.supercell_energy` reports the energy of the supercell without
  displacements, which the SSCHA free energy is measured from and which was
  computed and then discarded, and `MLPSSCHA.n_cell` the number of primitive
  cells in the supercell, which takes it to the unit the free energy is
  reported in. `sscha_free_energies.yaml` records the supercell energy beside
  the other settings, and each iteration now reports `potential_energy` and
  `harmonic_potential_energy`, the two terms `anharmonic` is the difference of.
- The SSCHA free energy of each iteration is reported with its statistical
  error, as `free_energy_error`. The file holding it, `phonopy_sscha.yaml`, is
  renamed `sscha_free_energies.yaml`, and each iteration draws its
  displacements from a seed derived from the run's seed instead of reusing one
  seed. `SSCHATrace` keeps every iteration so that the transient can be chosen
  after the sampling, and `MLPSSCHA` accepts `fc_calculator_options`.
- Two experimental commands take over parts of `phonopy-init`: `phonopy-collect`
  creates `FORCE_SETS` (`phonopy_params.yaml` when given `--sp` option) from the
  calculator output files given as its arguments, and `phonopy-symmetry` shows
  the symmetry of a cell. Both are on trial and may change.
- Bug fix: the non-analytical term correction factor is 1 for every interface
  that keeps cells in bohr and force constants in hartree/bohr^2, namely Elk,
  DFTB+, TURBOMOLE, Fleur, exciting and Octopus. That is e^2/(4 pi eps0) in
  those units, and it is what {ref}`the table <nac_default_value_interfaces>`
  documents for all six. Elk, TURBOMOLE and Fleur had carried 14.399652, the
  eV*angstrom value, since v3.4.0, DFTB+ since its interface was added, and
  exciting since v4.4.0. Running NAC through them shifted the LO frequencies.
- Behavior change: `phonopy-vasp-efe` integrates the electronic free energy by
  the linear tetrahedron method over the mesh each `vasprun.xml` describes,
  where it used to sum Fermi-Dirac occupations over the irreducible k-points.
  The sum needs far more k-points to converge, so `fe-v.dat` moves: on the
  copper example, 120 irreducible k-points of a 16x16x16 mesh, by 11 per cent
  of the temperature-dependent part at 1000 K. `--k-point-sum` restores the
  previous behavior, and a file whose k-points are not a mesh takes the sum as
  before. The first line of `fe-v.dat` now names the route that produced it.
- Behavior change: random displacements at finite temperature are drawn
  differently. Their distribution is unchanged, but the random stream moves: a
  seeded run gives different displacements than in phonopy 4.4 and earlier.
  `sampling_matrix="eigenvector"` recovers the previous behavior.
- Supercell file names are now zero-padded to a uniform number of digits. The
  padding grows when the largest displacement number needs more digits than the
  minimum of three, so 1000 supercells give `POSCAR-0001`, ..., `POSCAR-1000`
  instead of `POSCAR-001`, ..., `POSCAR-1000`. Fewer than 1000 supercells are
  named as before.
- Behavior change: with `--pypolymlp`, displacement generation no longer forces
  plus-minus pairs, but follows `--pm` (the `PM` tag) as every other path does,
  whose default is `auto`. Fewer supercells are therefore generated: `--rd N`
  gives N supercells instead of 2N, and `-d` omits the counter displacements
  that symmetry does not require. Add `--pm` to recover the previous
  displacements. The forces of a machine-learning potential are smooth enough
  that the error cancellation of plus-minus pairs is not needed.
- `phonopy.load` now falls back to symfc for a type-II dataset (random
  displacements, where all atoms are displaced simultaneously) when
  `fc_calculator` is unspecified, instead of raising an exception. This matches
  the command line behavior.
- Behavior change: the command line no longer selects symfc for a type-I
  dataset (one displaced atom per supercell). The traditional
  finite-difference calculator is used again, followed by symmetrization with
  the symfc projector. Add `--fc-calculator symfc` to recover the previous
  force constants. The choice of the force constants calculator now depends on
  the dataset type alone and is shared by the command line and `phonopy.load`.
- The pypolymlp interface exposes the ridge penalties of the fit as
  `reg_alpha_params`. With `optimal=False`, every potential pypolymlp fitted
  over them is written as `filename`.v01, `filename`.v02, ..., beside a log of
  their penalties and test errors, instead of only the one with the smallest
  test error. The training data objects accept indexing, so that a dataset can
  be sliced before it is fitted.
- The thermal properties of QHA accept `is_gamma_center`, which keeps the
  sampling mesh Gamma-centred.
- Bug fix: `bose_einstein_dist` returns the T -> 0 limit at T=0, which is zero
  for a positive frequency and -1 for a negative one, where it used to divide
  by zero.
- Speed up of the harmonic free energy and of the random structure generation
  at finite temperature.

## Jul-17-2026: Version 4.4.0

- Added the exciting code interface and its documentation.
- The VASP interface reads `vaspout.h5` for forces, MLP datasets, and NAC
  parameters, and selects energy(sigma->0) according to the VASP version.
- The LAMMPS interface sorts atoms by atom id and preserves the input atom
  type label order in supercell output.
- Speed up of thermal properties (vectorized pure-Python path) and of the
  electronic free energy calculation (scipy root-finding and vectorized
  entropy).
- Bug fix: the dynamical structure factor now propagates the frequency
  conversion factor.
- Bug fix: `random_displacements` is preserved after temperature-based
  displacement generation.

## Jul-01-2026: Version 4.3.1

- The LAMMPS interface now reads atomic masses from the `Masses` section of a
  LAMMPS structure file. Added a silicon ACE example and reworked the LAMMPS
  documentation.

## Jun-28-2026: Version 4.3.0

- Batched diagonalization of dynamical matrices for mesh and q-points phonon
  calculations using the Rust backend (`phonors`-backed). This raises the
  minimum `phonors` requirement to 0.3.0.
- `vasprun.xml` parser and `phonopy-vasp-efe` now support mesh sampling of
  `KPOINTS_OPT`.
- Added `--scale-factor` option to `phonopy-vasp-efe`, and progress output that
  can be suppressed with `--quiet`.

## Jun-23-2026: Version 4.2.2

- `debye_frequency` is now an attribute of `TotalDos`; the corresponding
  `Phonopy` getter is deprecated. The DOS smearing distribution is
  selected through the constructor instead of setter methods.
- Refactoring of `PhonopyAtoms` and related cell generation functions.

## Jun-15-2026: Version 4.2.1

- Fix a NumPy error in the equation-of-state (EOS) fit used by QHA.

## Jun-09-2026: Version 4.2.0

- `run_*` methods now return result objects (e.g. `run_band_structure`
  returns a `BandStructure`). The corresponding `get_*_dict` accessors
  are deprecated, and the legacy `factor` argument has been removed.
- Result objects share a unified `plot(ax)` signature. Figure-level
  plotting helpers moved to `phonopy.phonon.plot`, and the global
  side effects of the old plot functions were removed.
- Added `NacParams` TypedDict; documented result objects and NAC
  parameters.
- Added `Phonopy.replicate`; `Phonopy.copy` is deprecated.
- Added a development documentation page describing the architecture
  principles.

## May-25-2026: Version 4.1.0

- Analytical derivative of the dynamical matrix is now available for
  Gonze-Lee non-analytical term correction. The dipole-dipole derivative
  is implemented in Python and in the Rust backend
  (`phonors.derivative_recip_dipole_dipole`); group-velocity calculation
  with Gonze-Lee NAC now uses the analytical derivative by default. The
  finite-difference path is still available by setting `GV_DELTA_Q` (or
  `--gv-delta-q`). To reproduce the previous behavior (v4.0.1 and
  earlier), set `GV_DELTA_Q = 1e-5` (the former implicit default for
  Gonze-Lee NAC).

## May-18-2026: Version 4.0.1

- Bug fix: `AttributeError` in `phonopy-init` when plotting with certain
  graph attributes.

## May-16-2026: Version 4.0.0

Major breaking changes. See {ref}`migration_v4` for the upgrade guide.

- CLI split into `phonopy-init` (setup: displacements, FORCE_SETS /
  FORCE_CONSTANTS conversion, `--symmetry`) and `phonopy` (phonon
  calculation). `phonopy-load` is kept as a deprecated alias of
  `phonopy`. The `phonopy` argument parser now rejects setup flags
  (`-d`, `--rd`, `-f`, `--fz`, `--fc`, `--symmetry`) and points the user
  to `phonopy-init`.
- `primitive_matrix` default changed to `"auto"` across `Phonopy`,
  `phonopy.load`, and the CLI (`--pa`). Pass `"P"` (or `--pa P`) for
  the identity transformation. A value stored in a phonopy.yaml file
  still takes priority over the default.
- `--nac` was removed. NAC is now enabled automatically when a `BORN`
  file is present or `nac_params` is stored in `phonopy.yaml`. Pass
  `--nonac` to disable NAC explicitly.
- Auto-fall back to full force constants when the input "primitive" cell
  is not actually primitive (e.g. an I-centered conventional cell) and
  symfc detects a smaller true primitive cell. The previous behaviour
  produced shape-mismatched compact force constants and crashed during
  drift evaluation or post-symmetrisation.
- Rust backend (`phonors` crate) is now the default and a required
  runtime dependency. `Phonopy()`, `phonopy.load()`, and the CLI run on
  Rust out of the box. The C extension is retained as a legacy backend
  selectable via `lang="C"` or the new `--legacy-backend` flag
  (conf-file equivalent: `LEGACY_BACKEND = .true.`). The previous
  `--rust` flag becomes a deprecated no-op. A no-C-extension build is
  available via `PHONOPY_NO_C_EXT=1` at install time. See
  {ref}`rust_backend`.
- The behaviour when a sampling mesh breaks the primitive-cell point-group
  symmetry has changed. As a result, mesh-based calculations (DOS, thermal
  properties, etc.) on such meshes may give different numerical results
  from previous versions. When the mesh was specified by a length (float
  input), the grid is now rebuilt as a generalized regular grid that keeps
  full point-group symmetry; the resulting `mesh_numbers` may differ from
  the regular-grid value.
- Bug fix: copy-by-reference issue in `qpoints.py`.

## Apr-23-2026: Version 3.5.1

- Release to follow the change of symfc.

## Apr-9-2026: Version 3.5.0

- Maintenance release.

## Mar-28-2026: Version 3.4.0

- Maintenance release.

## Mar-27-2026: Version 3.3.0

- Refactoring of `PhonopyYaml` class.

## Mar-21-2026: Version 3.2.1

- Minor refactoring of `Phonopy` class.

## Mar-18-2026: Version 3.2.0

- Remove deprecated parameters from `Phonopy.__init__()`: `frequency_scale_factor`,
  `dynamical_matrix_decimals`, `force_constants_decimals`, `store_dense_svecs`, and
  `set_factor_by_calculator`.
- Major refactoring has been made.

## Mar-10-2026: Version 3.1.0

- Fix the handler for writing supercell files across various calculators.

## Mar-05-2026: Version 3.0.1

- Fix `isotope_data` in `atomic_data.py` (#737).

## Mar-04-2026: Version 3.0.0

- Most of integer numpy arrays were migrated from `numpy.intc` to `numpy.int64`,
  and corresponding C-extension interfaces were aligned to `int64_t`. Basically
  no big change from version 2.48.0 except for this.

## Feb-15-2026: Version 2.48.0

- Maintenance release with refactoring of calculator interface base.

## Jan-05-2026: Version 2.47.1

- Just for releasing pypi package.

## Jan-05-2026: Version 2.47.0

- Bug fix for the `--save-params` option when used with the `--fz` option to
  write energies in `phonopy_params.yaml` for the VASP interface. This bug
  existed in all older versions.

## Dec-23-2025: Version 2.46.1

- Bug fix for calling non-existent methods.

## Dec-21-2025: Version 2.46.0

- Drop python 3.9 support.
- HDF5 datasets compression in `mesh.hdf5`, `band.hdf5`, and `qpoints.hdf5` by
  default.

## Dec-9-2025: Version 2.45.1

- Limit nanobind<2.10.0 for windows build.

## Dec-9-2025: Version 2.45.0

- Maintenance release including avoiding nanobind 2.10.0.

## Oct-29-2025: Version 2.44.0

- The `FREQUENCY_CONVERSION_FACTOR` tag (`--factor` option) is deprecated. Using
  the `factor` parameter in `Phonopy.__init__()` will emit a warning. For
  unsupported calculators, it is recommended to use displacement-force datasets
- Spglib dependency updated to v2.5.

## Oct-29-2025: Version 2.43.6

- Fix to write `tdispmat.cif` (PR 663).

## Oct-18-2025: Version 2.43.5

- Fix test for conda-forge deployment.

## Oct-18-2025: Version 2.43.4

- Fix test for deploying windows package.

## Oct-18-2025: Version 2.43.3

- Bug fix `PH_Q2R`.

## Sep-1-2025: Version 2.43.2

- Maintenance release.

## Aug-5-2025: Version 2.43.1

- Fixed a specific combination use case of `phonopy` command (PR 626).

## Aug-2-2025: Version 2.43.0

- Maintenance release.

## Jul-21-2025: Version 2.42.0

- Maintenance release.

## Jul-19-2025: Version 2.41.4

- Fixed issue where irreps were not shown.

## Jul-17-2025: Version 2.41.3

- Fixed issue where the `--pa` option (`PRIMITIVE_AXIS` tag) was not working.

## Jul-16-2025: Version 2.41.2

- Fixed critical bug in dynamic structure factor calculation for
  non-centrosymmetric crystals.

## Jul-3-2025: Version 2.41.1

- Updated version dependency for symfc
- Deprecated `factor` parameter in `Phonopy` class initialization
- Added `set_factor_by_calculator` boolean parameter to `Phonopy` class
  instantiation, which automatically handles unit conversion factor to THz,
  corresponding to the `factor` parameter, when True and used with the
  `calculator` parameter.

## Jun-26-2025: Version 2.41.0

- Major refactoring of command-user interface. Most of routines behind the
  `phonopy` and `phonopy-load` commands were unified.
- For `phonopy-load`, symfc-projector is used to symmetrize force constants
  calculated by finite difference approach as the default behavior. The previous
  behavior of the symmetrization can be recovered by `--fc-calculator
  traditional` option.

## Jun-15-2025: Version 2.40.0

- `--rd-auto-factor` command option (`RD_NUMBER_ESTIMATION_FACTOR` tag) was
  added.

## Jun-11-2025: Version 2.39.0

- Collection of small updates.
- Questaal interface was added.

## Arp-30-2025: Version 2.38.2

- `phonopy.interface.calculator.get_default_physical_units` is deprecated and
  replaced by `get_calculator_physical_units`.
- The collection of physical units and conversion factors in `phonopy.units` is
  deprecated. Instead, use the function
  `phonopy.physical_units.get_physical_units()`. This function returns the
  dataclass `PhysicalUnits`. See the docstring for details about accessible
  physical units. Note that `Kb_j` and `Kb` have been renamed to `KB_J` and
  `KB`, respectively. `VaspToTHz` was renamed to `DefaultToTHz`. Most of unit
  convertion factors of force calculators to phonon frequency THz were moved to
  `phonopy.interface.calculator.get_calculator_physical_units`.

## Arp-15-2025: Version 2.38.1

- Maintenance release including minor updates.

## Mar-3-2025: Version 2.38.0

- Update for using the latest pypolymlp's MLP output format

## Feb-27-2025: Version 2.37.1

- Bug fix that `phonopy` command could not read a config file.

## Feb-7-2025: Version 2.37.0

- Change the number of supercells with random displacements generated by `--rd
  auto`. The number will be roughly twice.

## Feb-5-2025: Version 2.36.0

- Minor change of estimating number of supercells with random displacements,
  i.e., `--rd auto`. This requires symfc>=1.3.0.

## Jan-27-2025: Version 2.35.0

- Update for Windows build: `dtype="long"` was replaced by `dtype="int64"`. In
  C, `long` was replaced by `int64_t`.

## Jan-16-2025: Version 2.34.1

- Maintenance release including minor updates and bug fix.

## Jan-1-2025: Version 2.34.0

- Maintenance release.

## Dec-28-2024: Version 2.33.4

- Restore symfc dependency.

## Dec-18-2024: Version 2.33.3

- Fix for Windows build: `dtype="int_"` was replaced by `dtype="long"`.
- Drop symfc dependency because symfc seems not working on Windows.

## Dec-13-2024: Version 2.33.2v

- Update symfc version dependency.

## Dec-13-2024: Version 2.33.1

- Add another dataset for the crystallographic point group -6m2.
- Bug fix for reading forces with `-f` CLI option.

## Dec-12-2024: Version 2.33.0

- The default choice for storing atomic pair vectors in the `Primitive` class
  has been updated. Previously, the API had `store_dense_svecs=False` as the
  default, but now it is `store_dense_svecs=True`.

## Dec-5-2024: Version 2.32.0

- Maintenance release including refactoring of SSCHA interface

## Nov-30-2024: Version 2.31.2

- `INCLUDE_BORN` tag and `--include-born` option were removed. NAC params are
  always included in `phonopy.yaml` when they are available.

## Nov-28-2024: Version 2.31.1

- Experimental implementation of SSCHA using pypolymlp and symfc.

## Nov-13-2024: Version 2.31.0

- Maintenance release along with refactoring of MLP interface.

## Nov-13-2024: Version 2.30.1

- Release for attempting conda-forge packaging except for a few very minor
  change.

## Nov-9-2024: Version 2.30.0

- The symfc package (https://github.com/symfc/symfc) was made a necessary
  package from this version.
- Default force constants calculator for `phonopy-load` command was changed to
  `symfc`. The previous behaviour is recovered by `phonopy-load --fc-calculator
  traditional`.

## Oct-25-2024: Version 2.29.1

- Release for conda-forge packaging.

## Oct-22-2024: Version 2.29.0

- Maintenance release including minor fixes and updates.

## Sep-12-2024: Version 2.28.0

- Maintenance release including minor fixes and updates.

## Aug-23-2024: Version 2.27.0

- Update for new `SpglibDataset` in spglib v.2.5 (PR #413 by @janosh, #414).
  Note that now `Symmetry.dataset` returns `SpglibDataset` (spglib >= v2.5) or
  `SimpleNamespace` (spglib < v2.5).

## Aug-12-2024: Version 2.26.7

- Minor updates of user interface to behave nicely.
- Updated documentation and examples to recommend using `phonopy-load` instead
  of `phonopy` for the post-process calculations.

## Jul-16-2024: Version 2.26.6

- Fix derivative of dynamical matrix for Wang's NAC method.

## Jul-14-2024: Version 2.26.5

- Refactoring of dynamical matrix code.

## Jul-13-2024: Version 2.26.4

- Collection of minor updates to follow updates of external libraries.

## Jul-9-2024: Version 2.26.3

- Fix #388 for `phonoc.omp_max_threads()`

## Jul-7-2024: Version 2.26.2

- Enable to use `PHONOPY_USE_OMP=OFF` environment variable to deactivate
  building with OpenMP.

## Jul-7-2024: Version 2.26.1

- Update for conda-forge build.

## Jul-5-2024: Version 2.26.0

- Build system of phonopy was renewed. Now nanobind, cmake, and
  scikit-build-core are used for the building, and the receipt is written in
  `CMakeLists.txt` and `pyproject.toml`.

## Jun-29-2024: Version 2.25.0

- Migration to ruff.
- Experimental implementation for using pypolymlp.

## Jun-19-2024: Version 2.24.3

- Treatment for running with numpy 2.0.

## Jun-8-2024: Version 2.24.2

- Experimental support of force constants calculator option `--symfc`
  (`FC_CALCULATOR = SYMFC`). Symfc can be installed via conda-force or pip.

## Jun-7-2024: Version 2.24.1

- Fix bug in phonopy-yaml dumper for type2 dataset.

## Jun-7-2024: Version 2.24.0

- Change of phonopy-yaml format for type2 dataset.

## May-3-2024: Version 2.23.1

- Release for creating conda-forge package.

## May-1-2024: Version 2.23.0

- Maintenance release.
- Supercell energy can be included in phonopy-yaml format.
- Added {ref}`save_params_option`. By this option, `phonopy_params.yaml` file is
  created. This file is readily used by phonopy-load.

## Mar-29-2024: Version 2.22.1

- Update spglib depndency >= 2.3.
- Experimental support of non-collinear-like magnetic moments activated using
  `MAGMOM` tag or `--magmom` options. The values are defined by a `(number of
  atoms, 3)` array for API, but specified with a 1D flattened list from the
  command user interface. At least it is expected to work with the VASP
  interface, but each specific calculator interface may not support it.

## Mar-19-2024: Version 2.22.0

- Maintenance release.

## Feb-18-2024: Version 2.21.2

- Fix `phonopy-load`.

## Feb-14-2024: Version 2.21.1

- `np.random.randn` is replaced by `np.random.Generator.standard_normal`. Note
  that by this chang, random seed became incompatible.
- Some bug fixes.

## Dec-4-2023: Version 2.21.0

- Maintenance release.

## Jul-2-2023: Version 2.20.0

- Drop python 3.7 support

## May-12-2023: Version 2.19.1

- Improvement of parsing forces of the built-in LAMMPS interface.
- Update of the ABACUS interface.
- Changed `--symmetry` option to write also `phonopy_symcells.yaml`.

## May-12-2023: Version 2.19.0

- Experimental release of built-in LAMMPS interface.

## Mar-30-2023: Version 2.18.0

- Maintenance release. Refactoring of `PhonopyYaml` class.

## Mar-6-2023: Version 2.17.2

- Bug fixes of user interface.

## Dec-29-2022: Version 2.17.1

- Maintenance release.

## Dec-8-2022: Version 2.17.0

- `RANDOM_DISPLACEMENT_TEMPERATURE` tag (`--rd-temperature` option) is
  implemented. This enables, from command line interface, to generate random
  displacements at finite temperature randomly sampling harmonic oscillator
  distribution functions of phonons at commensurate points. This requires input
  that can run phonon calculation such as force constants and displacement-force
  dataset.

## Oct-5-2022: Version 2.16.3

- Fix CMakeLists.txt.

## Spe-19-2022: Version 2.16.2

- Update again for conda-forge packaging.

## Spe-18-2022: Version 2.16.1

- Update for conda-forge packaging.

## Spe-18-2022: Version 2.16.0

- Maintenance release including small bug fixes.

## May-28-2022: Version 2.15.1

- Bug fix when creating `FORCE_SETS` from `phonopy_disp.yaml` without specifying
  calculator name option.

## May-24-2022: Version 2.15.0

- Bug fix of atomic form factor in dynamic structure factor calculation.
- Change in unit of inverse distance used when calling atomic form factor
  function from dynamic structure factor calculation to s=|Q|/2 (Q without 2pi).
- Support of compressed `vasprun.xml.{xz,lzma,bz2,gz}` from phonopy command.
- Support of compressed `phonopy_disp.yaml.{xz,lzma,bz2,gz}` from phonopy
  command.

## Apr-9-2022: Version 2.14.0

- Maintenance release including small bug fixes.

## Feb-13-2022: Version 2.13.1

- Bug fix of thermal property calculation (PR #184).

## Feb-12-2022: Version 2.13.0

- Dorp python 3.6 support, and dependencies of numpy and matplotlib versions are
  updated:

  - Python >= 3.7
  - numpy >= 1.15.0
  - matplotlib >= 2.2.2

## Oct-28-2021: Version 2.12.0

- Matplotlib built-in mathtext replaced LaTeX renderer with `text.usetex` to
  avoid requiring latex installation.
- Aiming modernizing phonopy code, required python version and package versions
  were changed to

  - Python >= 3.6
  - numpy >= 1.11
  - matplotlib >= 2.0

- For developers, flake8, black, pydocstyle, and isort were introduced. See
  `REAEME.md` and `.pre-commit-config.yaml`.

## Jul-8-2021: Version 2.11.0

- Maintenance release. C-methods were changed to use dense shortest vectors
  (`Primitive.get_smallest_vectors()`) format. But the front end still uses
  current format `shape=(size_super, size_prim, 27, 3)`.

## Jun-10-2021: Version 2.10.0

- Fix the contents of `entropy-volume.dat` and `Cv-volume.dat` in QHA were
  swapped. (Issue #144 by @prnvrvs)
- Implementation of writing `helmholtz-volume_fitted.dat` in QHA. (PR #149 by
  @kgmat)

## Mar-17-2021: Version 2.9.3

- Fix `MANIFEST.in` to provide necessary files to compile.

## Mar-17-2021: Version 2.9.2

- Fix a bug to make the initial symmetry search slow.

## Jan-29-2021: Version 2.9.1

- Release for making pypi wheel of py3.9

## Jan-28-2021: Version 2.9.0

- {ref}`Fleur interface <Fleur_interface>` was made by @neukirchen-212.
- Improvement of `phonopy-bandplot` by @kgmat (PR#131, #132, #134)

## Sep-29-2020: Version 2.8.1

- Fix vasprun.xml expat parser (issues #129)

## Sep-22-2020: Version 2.8.0

- {ref}`CASTEP interface <castep_interface>` was made by @ladyteam.
- It was made to give more information in `gruneisen.yaml` (@ab5424, PR#127).
- Fix and update of `phonopy-bandplot` (@kgmat PR#125, commit 816a12a9)

## July-31-2020: Version 2.7.1

- Release for pypi and conda packaging

## July-22-2020: Version 2.7.0

- Spglib was removed from phonopy source code tree. Now phonopy depends on
  spglib. So spglib has to be installed separately. But for normal cases, it is
  handled by the package manager.
- A new way of using phonopy from command line is proposed at
  {ref}`phonopy_command` (originally introduced as the `phonopy-load`
  command).
- Castep interface was added by @ladyteam.

## May-3-2020: Version 2.6.1

- Release for pypi and conda packaging

## May-2-2020: Version 2.6.0

- Collection of minor fixes and internal updates

## Mar-29-2020: Version 2.5.0

- New options, `--include-*`, to write summary in `phonopy.yaml`. See
  {ref}`summary_tag`.
- FHI-aims interface (`--aims`) was created by Florian Knoop.
- `phonopy-gruneisen` and `--symmetry` option were updated to be able to handle
  most of build-in calculator interfaces.
- Update spglib version to v1.14.1.
- `phonopy-dispmanager` was removed.
- Let new force calculator interface be implemented easier by centralizing those
  interface related stuffs in `phonopy.interface.calculator`.

## Dec-22-2019: Version 2.4.2

- Collection of minor updates: adding docstrings, refactoring group velocity
  code, and updating examples.

## Nov-16-2019: Version 2.4.1

- Fix a bug on Phonopy.save reported by PR#104

## Nov-13-2019: Version 2.4.0

- CP2K interface is provided by Tiziano Müller.
- Many minor bug fixes and updates.

## Sep-1-2019: Version 2.3.2

- It was forgotten to increment version number at v2.3.1. Now it is made to be
  v2.3.2 just for incrementing the number.

## Aug-29-2019: Version 2.3.1

- Fix alm wrapper to follow the lastest basis vector matrix form.

## Aug-29-2019: Version 2.3.0

- New setting tag {ref}`fc_calculator_tag` was implemented. With this, an
  external force constants calculator can be used. Currently only ALM
  (`FC_CALCULATOR = alm` or `--alm` option) is supported. By using ALM, we can
  compute force constants with any number of displacements in each supercell.
  Any number of supercells with displacements can be also handled with it if
  ordinary least square fitting can be solved for force constants.
  {ref}`random_displacements_tag` and {ref}`random_seed_tag` were implemented to
  use with ALM.
- For the external force constants calculator, new file format of `FORCE_SETS`
  was introduced. See {ref}`file_forces_type_2` `FORCE_SETS` format.

## Jul-21-2019: Version 2.2.0

- Collection of minor updates.
- Spglib update to v1.13.0.

## Jun-19-2019: Version 2.1.4

- [Bug fix](https://github.com/atztogo/phonopy/pull/96) of
  `Cp-temperature_polyfit.dat` calculation in QHA (by `@ezanardi`).

## Apr-17-2019: Version 2.1.3

- TURBOMOLE interface is provided by Antti Karttunen (`--turbomole`).

## Mar-24-2019: Version 2.1.2

- `PDOS = AUTO` (`--pdos="auto"`) was implemented.

## Feb-27-2019: Version 2.1.1

- User interface bug fix release.

## Feb-26-2019: Version 2.1

- Spglib update to v1.12.1.
- (Experimental) `phonopy` command accepts `phonopy.yaml` type file as an input
  crystal structure by `-c` option. When `DIM` and any structure file are not
  given, `phonopy_disp.yaml` (primary) or `phonopy.yaml` (secondary) is searched
  in the current directory. Then `phonopy.yaml` type file is used as the input,
  semi-automatic phonopy mode is invoked, which means:

  (1) `supercell_matrix` in the `phonopy.yaml` type file is used if it exists.
  (2) `primitive_matrix` in the `phonopy.yaml` type file is used if it exists.
  Otherwise, set `PRIMITIVE_AXES = AUTO` when `PRIMITIVE_AXES` is not given. (3)
  NAC params are read (`NAC = .TRUE.`) if NAC params are contained (primary) in
  the `phonopy.yaml` type file or if `BORN` file exists in the current directory
  (secondary). (4) Forces and displacements are read from the `phonopy.yaml`
  type file if those exist instead of reading `FORCE_SETS` in the current
  directory. (5) Calculator name (such as `qe`) is read if it is contained in
  the `phonopy.yaml` type file.

  Possible usages are:

  - For PhononDB at Kyoto-U
    (<http://phonondb.mtl.kyoto-u.ac.jp/ph20180417/index.html>) raw data, phonons
    are easily calculated, e.g., by
    `% phonopy -c phonon.yaml --band auto --mesh 100 -p`.
  - If `phonopy_params.yaml` is created using API of `phonopy.save()`
    ({ref}`phonopy_save_parameters`), phonopy's essential data may be easily
    passed to other people only by this file.
  - `phonopy_disp.yaml` is used instead of calculator option and input structure
    file. For example `--qe -c NaCl.in` is replaced by `-c phonopy_disp.yaml`.

## Jan-16-2019: Version 2.0

- `disp.yaml` is replaced by `phonopy_disp.yaml`. For the backward
  compatibility, when `phonopy_disp.yaml` is not found, `disp.yaml` is used.
- New calculator interface for DFTB+ written by Ben Hourahine.
- Minor update of the look of band structure plot. The format in `band.yaml` for
  treating labels was changed.
- `MESH` accepts a length value, which works in the same way as VASP automatic
  k-mesh generation (see {ref}`mesh_tag`).
- For plotting DOS, it is changed to choose linear tetrahedron method as
  default, but not smearing method.
- Output file name of projected DOS was renamed from `partial_dos.dat` to
  `projected_dos.dat`.

### API change at version 2.0

- `Phonopy.get_band_structure()` is deprecated. Instead use
  `Phonopy.get_band_structure_dict()`.
- `Phonopy.get_mesh()` is deprecated. Instead use `Phonopy.get_mesh_dict()`.
- `Phonopy.set_band_structure()` is deprecated. Instead use
  `Phonopy.run_band_structure()` where `is_eigenvectors` keyword argument is
  replaced by `with_eigenvectors`.
- `Phonopy.set_mesh()` is deprecated. Instead use `Phonopy.run_mesh()` where
  `is_eigenvectors` keyword argument is replaced by `with_eigenvectors`.
- Previous behaviour of `Phonopy.run_mesh()` is achieved by
  `phonopy.mesh.run()`.
- `Phonopy.set_qpoints_phonon()` is deprecated. Use `Phonopy.run_qpoints()`
  where `is_eigenvectors` keyword argument is replaced by `with_eigenvectors`.
- `Phonopy.get_qpoints_phonon()` is deprecated. Instead use
  `Phonopy.get_qpoints_dict()`.
- `Phonopy.get_group_velocity()` is deprecated. Use
  `Phonopy.mode.group_velocities` attribute or
  `Phonopy.get_*mode*_dict()['group_velocities']`, where `*mode*` is
  `band_structure`, `mesh`, or `qpoints`.
- `Phonopy.get_group_velocities_on_bands()` is deprecated.
- `Phonopy.get_mesh_grid_info()` is deprecated.
- `Phonopy.set_iter_mesh()` is deprecated. Use `Phonopy.mesh()` with
  `use_iter_mesh=True`.
- `Phonopy.itermesh` was removed. IterMesh instance is stored in phonopy.mesh.
- `Phonopy.set_group_velocity()` is deprecated. No need to call. `gv_delta_q`
  can be set at `Phonopy.__init__()`.
- `Phonopy.set_unitcell()` is deprecated.
- `Phonopy.set_total_DOS()` is deprecated. Use `Phonopy.run_total_dos()`.
- `Phonopy.get_total_DOS()` is deprecated. Use `Phonopy.get_total_dos_dict()`.
- `Phonopy.write_total_DOS()` is deprecated. Use `Phonopy.write_total_dos()`.
- `Phonopy.plot_total_DOS()` is deprecated. Use `Phonopy.plot_total_dos()`.
- `Phonopy.set_partial_DOS()` is deprecated. Use `Phonopy.run_projected_dos()`.
- `Phonopy.get_partial_DOS()` is deprecated. Use
  `Phonopy.get_projected_dos_dict()`.
- `Phonopy.write_partial_DOS()` is deprecated. Use
  `Phonopy.write_projected_dos()`.
- `Phonopy.plot_partial_DOS()` is deprecated. Use
  `Phonopy.plot_projected_dos()`.
- `Phonopy.partial_dos` attribute is deprecated. Use `Phonopy.projected_dos`
  attribute.
- `Phonopy.set_thermal_properties()` is deprecated. Use
  `Phonopy.run_thermal_properties()`.
- `Phonopy.get_thermal_properties()` is deprecated. Use
  `Phonopy.get_thermal_properties_dict()`.
- `Phonopy.set_thermal_displacements()` is deprecated. Use
  `Phonopy.run_thermal_displacements()`.
- `Phonopy.get_thermal_displacements()` is deprecated. Use
  `Phonopy.get_thermal_displacements_dict()`.
- `Phonopy.set_thermal_displacement_matrices()` is deprecated. Use
  `Phonopy.run_thermal_displacement_matrices()`.
- `Phonopy.get_thermal_displacement_matrices()` is deprecated. Use
  `Phonopy.get_thermal_displacements_matrices_dict()`.
- New `Phonopy.auto_total_dos()`.
- New `Phonopy.auto_partial_dos()`.

## Nov-22-2018: Version 1.14.2

- This is the release for preparing features for future and is not well tested.
- Code refactoring to ease the development of calculator interface. Most of
  calculator interface dependent codes are moved to
  `phonopy.interface.__init__.py`.
- For eary adaptors, two experimental features were made:

  - Convenient Phonopy instance loader and crystal structure yaml parser
    (`phonopy.load()` and `phonopy.read_cell_yaml()`).
  - Automatic band paths generation using SeeKpath
    (<https://seekpath.readthedocs.io/>) (`BAND = AUTO`). Installation of SeekPath
    is needed.

## Nov-17-2018: Version 1.14.0

- From this version, a trial to follow Semantic Versioning starts.
- Automatic determination of transformation matrix from the input unit cell to
  the primitive is implemented (`PRIMITIVE_AXES = AUTO` or `--pa='auto'`).
- Spglib update to v1.11.1.
- Experimental support for dynamical structure factor
  ({ref}`dynamic_structure_factor`).
- Experimental support in phonopy-QHA for temperature dependent energy input
  ({ref}`--efe <phonopy_qha_efe_option>` option) from a file. To create this
  input file for a simple electron free energy was made for VASP
  (`phonopy-vasp-efe`).

## Jun-20-2018: Version 1.13.2

- `FULL_FORCE_CONSTANTS` tag is created ({ref}`full_force_constants_tag`).
- Minor update of script to use QE's `q2r.x` output ({ref}`this <qe_q2r>`).
- Updates and fixes of CRYSTAL and SIESTA interfaces.
- Updates of labels of irreducible representations of crystallographic point
  groups.

## Apr-21-2018: Version 1.13.0

- Non-analytical term correction by Gonze _et al._ ({ref}`reference_dp_dp_NAC`)
  is implemented and now this is the default NAC method. The former default
  method by Wang _et al._ ({ref}`reference_wang_NAC`) can be invoked by using
  `NAC_METHOD` tag ({ref}`nac_method_tag`).

## Jan-31-2018: Version 1.12.6

- Force constants file formats of `FORCE_CONSTANTS` and `force_constants.hdf5`
  are extended to support smaller size force constants. Backward compatibility
  is preserved. See {ref}`file_force_constants`. To write out force constants,
  the compact format is chosen as the default for usual cases.
- Performance improvement of phonopy and spglib by Michael Lamparski which is
  effective especially for larger unit cell systems.

## Jan-7-2018: Version 1.12.4

- For thermal displacements (and its matrices), `FMIN` (`--fmin`) and `FMAX`
  (`--fmax`) can be used to limit phonons included to the summation as the
  minimum and maximum frequencies, respectively. Instead, `CUTOFF_FREQUENCY`
  (`--cutoff-freq`) does not work for thermal displacements.
- The way of symmetrization for translation invariance is modified. As a result,
  `FC_SYMMETRY` became a Boolean, i.e., `FC_SYMMETRY = .TRUE.`
  (`--fc-symmetry`), and no need to specify a number.
- Experimental support to parse Quantum ESPRESSO `q2r.x` output from python
  script.

## Nov-8-2017: Version 1.12.2

- Command option parser of the phonopy tools is replaced from `optparse` to
  `argparse`.
- The behaviours of `-f`, `--fz`, and `--fc` options are slightly changed. The
  filenames used with these options were the positional arguments previously.
  Now they are the command-line arguments, i.e., filenames have to be put just
  after the option name like `-f vasprun.xml-001 vasprun.xml-002 ...`.
- New tags (options), `FC_FORMAT` (`--fc-format`), `READFC_FORMAT`
  (`read-fc-format`), `WRITEFC_FORMAT` (`write-fc-format`), `BAND_FORMAT`
  (`--band-format`), `MESH_FORMAT` (`--mesh-format`), and `QPOINTS_FORMAT`
  (`--qpoints-format`) were implemented. `HDF5` tag is deprecated.
- New tags `READ_FORCE_CONSTANTS` and `WRITE_FORCE_CONSTANTS` were made. They
  are equivalent to existing options of `--readfc` and `--writefc`. Using them,
  reading and writing force constants are separably controlled.

## Oct-19-2017: Version 1.12.0

- The names of auxiliary tools and `gruneisen` are changed, for which the prefix
  `phonopy-` is added to the old names to avoid accidental conflict with other
  filenames already existing under `bin`. `outcar-born` is renamed to
  `phonopy-vasp-born`. Similarly `gruneisen` is renamed `phonopy-gruneisen`.
  Please find these changes at {ref}`auxiliary_tools` and
  {ref}`phonopy_gruneisen`.

## Oct-2-2017: Version 1.11.14

- 6/m and 1 point groups are added for irreps dataset.
- `band.hdf5` is output instead of `band.yaml` when using `--hdf5` option
  together.
- Spglib update to v1.9.10. By this, symmetry search for supercells with large
  number of dimensions may become significantly faster.
- It is changed so that `mesh.yaml` or `mesh.hdf5` is not written out in thermal
  displacements calculations (`TDISP`, `TDISPMAT`, `TDISPMAT_CIF`). This is done
  to reduce the memory consumption of this calculation with dense mesh sampling.
- And many minor updates.

## June-18-2017: Version 1.11.12

- Maintenance release with many minor fixes after v1.11.10.
- -1,and -3 point groups are added for irreps dataset.
- {ref}`pretend_real_tags` was made.
- `--vasprunxml` option for `outcar-born`

## Mar-31-2017: Version 1.11.10

- Maintenance release with many fixes.

## Feb-7-2017: Version 1.11.8

- CRYSTAL code interface ({ref}`crystal_mode`) is added by Antti Karttunen.
- Different vasprun.xml (expat) parser is under testing.

## Dec-14-2016: Version 1.11.6

- `--fz` option comes back. See {ref}`fz_force_sets_option`.
- spglib update to v1.9.9

## Oct-23-2016: Version 1.11.2

- `TDISPMAT_CIF` (`--tdm_cif`) for CIF output for thermal displacement is added
  ({ref}`thermal_displacement_cif_tag`).
- spglib update to v1.9.7

## Aug-29-2016: Version 1.11.0

- `FPITCH` (`--fpicth`) is made ({ref}`dos_fmin_fmax_tags`).
- Minor update of `gruneisen`.
- Tentatively `phonopy.yaml` and `phonopy_disp.yaml` are written when running
  phonopy.
- In Phonopy-API, from this version, to create displacements in supercells
  internally the phonopy object, the `generate_displacements` method has to be
  called explicitly along with the `distance` argument. See
  {ref}`phonopy_module`.

## Jul-17-2016: Version 1.10.10

- {ref}`dos_moment_tag` tags are implemented to calculate phonon moments.
- `qpoints.hdf5` is written with the `--hdf5` option. Dynamical matrices are
  also stored in `qpoints.hdf5` with `WRITEDM = .TRUE.` (`--writedm` option).

## Apr-22-2016: Version 1.10.8

- {ref}`xyz_projection_tag` tag is created for PDOS.
- {ref}`vasp_mode` option is created to explicitly show VASP is used to generate
  `band.yaml` as the calculator.
- spglib update to v1.9.2

## Feb-7-2016: Version 1.10.4

- More keywords are written in `band.yaml`.
- Default NAC unit conversion factors ({ref}`born_file`)
- Collection of many minor fixes and updates

## Jan-25-2016: Version 1.10.2

- Python 3 support
- Many fixes
- spglib update to v1.9.0

## Oct-20-2015: Version 1.10.0 (release for testing)

- An experimental release for testing python 3 support. Bug reports are very
  appreciated.

## Oct-20-2015: Version 1.9.7

- Siesta interface (`--elk` option) was added ({ref}`siesta_interface`) by
  Henrique Pereira Coutada Miranda.
- `WRITE_MESH = .FALSE.` (`--nowritemesh`) tag was added
  ({ref}`write_mesh_tag`).

## Aug-12-2015: Version 1.9.6

- `--hdf5` option. Some output files can be written in hdf5 format. See
  {ref}`hdf5_tag`.
- Improve tetrahedron method performance in the calculation of DOS and PDOS.
- Spglib update to version 1.8.2.1.

## July-11-2015: Version 1.9.5

- Elk interface (`--elk` option) was added ({ref}`elk_interface`).
- Spglib update to version 1.8.1.

## Feb-18-2015: Version 1.9.4

- Fixed to force setting `MESH_SYMMETRY = .FALSE.` (`--nomeshsym`) when PDOS is
  invoked.

## Feb-10-2015: Version 1.9.3

- `MAGMOM` tag is now available ({ref}`magmom_tag`).
- Spglib update.

## Jan-4-2015: Version 1.9.2

- Behaviors of `--wien2k`, `--abinit`, `--pwscf` options have been changed. Now
  they are just to invoke those calculator modes without a unit cell structure
  file. The unit cell structure file is specified using `--cell` (`-c`) option
  or `CELL_FILENAME` tag. See {ref}`force_calculators`, {ref}`wien2k_interface`,
  {ref}`abinit_interface`, and {ref}`qe_interface`.
- For the `gruneisen` command, `--factor`, `--nomeshsym`, `--wien2k`,
  `--abinit`, and `--pwscf` options are implemented. See
  {ref}`gruneisen_calculators` and {ref}`gruneisen_command_options`.
- In phonopy-API, timing to call `Phonopy.set_dynamical_matrix` is changed to
  reduce the number of calls of this function. This may raise timing issue to
  phonopy-API users.
- Band-DOS (band-PDOS) plot is implemented.

## Oct-30-2014: Version 1.9.1.3

- Experimental support for Abinit. See {ref}`qe_mode` and
  {ref}`qe_force_sets_option`.

## Oct-29-2014: Version 1.9.1.2

- Experimental support for Abinit. See {ref}`abinit_mode` and
  {ref}`abinit_force_sets_option`.
- FHI-aims modulation output. Some more examples for `phonopy-FHI-aims`.

## Oct-17-2014: Version 1.9.1.1

- Supercell matrix support (9 elements) for the `MODULATION` tag.
- Improve the speed to create supercell.
- Many minor changes to clean-up code badly written.

## Aug-28-2014: Version 1.9.0

- Use a native cElementTree of Python as VASP XML parser and stop using lxml.
  The native cElementTree is built in after Python 2.5. So Python 2.4 or before
  will not be supported from this phonopy version. This migration to
  cElementTree was made by shyuep.

## Aug-12-2014: Version 1.8.5

- Supercell creation behavior may change due to the change of algorithm. Though
  it used its own independent routine, now it uses the `Supercell` class to
  build supercell
- Spglib update (1.6.1-alpha)
- Experimental option `--fc_computation_algorithm="regression"` to compute force
  constants from forces and displacements using linear regression with
  displaying standard deviation, by KL(m).

## June-23-2014: Version 1.8.4.2

- Symmetrization of Born effective charge of `outcar-born` is improved.
- `-v` option shows Born effective charges and dielectric constants when NAC is
  set.
- Bug fix to include cutoff frequency to the displacement distance matrix.
- Yaml output formats for band, mesh, q-points, modulation modes were slightly
  modified.
- Bug fix in finding equivalent atoms in supercell that has lower symmetry than
  the original unit cell.

## Apr-5-2014: Version 1.8.4.1

- Fix irreps for non-zero q-point of nonsymmorphic case

## Mar-31-2014: Version 1.8.4

- Implementation of analytical derivative of dynamical matrix in C, which
  improves the performance of group velocity calculation.
- Minor change of python module for group velocity.

## Feb-17-2014: Version 1.8.3

- A collection of small fixes in interface.
- Spglib update (spglib-1.6.0)
- Change in `phonopy/file_IO/write_FORCE_SETS_*`.

## Feb-8-2014: Version 1.8.2

- `vasprun.xml` of VASP 5.2.8 is only specially parsed to treat special wrong
  character.
- Python module interface is updated and modified. `set_post_process`,
  `set_force_sets` will be obsolete. `set_displacements` is obsolete.

## Jan-9-2014: Version 1.8.0

This version is dangerous. A lot of code is modified internally.

- Tetrahedron method is implemented for total and partial DOS. This is activated
  by `--thm` option.
- The display output with `-v` option is enriched.
- Symmetrization for `outcar-born` is implemented (Experimental).
- Cutoff-frequency `CUTOFF_FREQUENCY` (`--cutoff_freq`) is implemented to ignore
  frequencies lower than this cutoff frequency to calculate thermal properties
  and thermal displacements.

## Dec-4-2013: Version 1.7.5

- `--mass` option is created to shortcut of the `MASS` tag.
- `--fc_spg_symmetry` option is created to symmetrize force constants.
- Symmetry finder update (spglib version 1.5.2)

## Oct-3-2013: Version 1.7.4

- Thermal displacement matrix is implemented. See
  {ref}`thermal_displacement_matrices_tag` and {ref}`thermal_displacement`.
- PDOS with projection along arbitrary direction was implemented. See
  {ref}`projection_direction_tag`.
- `partial_dos.dat` format was changed. XYZ projected PDOS is not output.
  Instead atom projected PDOS (sum of XYZ projected PDOS) is written. See
  {ref}`output_files`.
- DOS and PDOS python interface was modified. The keyword of `omega_something`
  is changed to `freq_something`.
- `gruneisen` didn't run because it didn't follow the move of the `file_IO.py`
  file location. This is fixed.
- The formula of non-analytical term correction implemented in phonopy is not
  translational invariant in reciprocal space. This induces tiny difference of
  the choice of equivalent q-points being different by reciprocal primitive
  vectors. Now in the mesh sampling mode (`MP`), q-points are automatically
  moved to inside first-Brillouin-zone.
- In the mesh sampling mode, consistency of symmetry of mesh numbers to crystal
  symmetry is checked. If the symmetry disagrees with crystal symmetry, mesh
  symmetrization (equivalent to `MESH_SYMMETRY = .FALSE.`) is disabled.
- Wien2k interface is updated to adapt Wien2k-13.
- Fix the problem that only Vinet EOS worked in phonopy-qha.

## Sep-17-2013: Version 1.7.3

- Fix. Segmentation fault happens in some specific systems (e.g. Kubuntu 12.04
  32bit) due to a different behavior of numpy array creation.
- Group velocity for degenerate phonon mode is calculated slightly different
  from older version and now it is symmetrized by site-symmetry of q-point.

## Aug-4-2013: Version 1.7.2

- `group_velocity/__init__.py` is moved to `phonon` directory.
- `hphonopy/file_IO.py` is moved to top directory.
- New `harmonic/derivative_dynmat.py`: Analytical derivatives of dynamical
  matrix
- Group velocity is computed by analytical derivatives of dynamical matrix in
  the default configuration instead of previous finite difference method. Group
  velocity calculation with the finite difference method can be still activated
  by `--gv_delta_q` option.
- Force constants solver was partially rewritten. The order and shape of
  matrices in the formula is rearranged ({ref}`force_constants_solver_theory`).

## July-14-2013: Version 1.7.1

- `--pdos` option was created. This is same as `PDOS` tag.
- Group velocity with degenerate modes was improved.

## Jun-21-2013: Version 1.7

- The tag `CHARACTER_TABLE` was renamed to `IRREPS` ({ref}`irreps_tag`), and the
  option of `--ct` was renamed to `--irreps` as well. To show Ir-representations
  along with characters, `SHOW_IRREPS` tag (or `--show_irreps` option) is used.
  The output file name was also renamed to `irreps.yaml`. In the ir-reps
  calculation, display and file outputs were modified to show the arguments of
  complex value characters.
- Numpy array types of 'double' and 'intc' for those arrays passed to numpy
  C-API are used.
- `thermal_displacement.py` is slightly modified for the preparation to include
  thermal displacement matrix.
- Symmetry finder update (spglib 1.4.2).

## Apr-13-2013: Version 1.6.4

- Group velocity can be calculated using `GROUP_VELOCITY` tag or `--gv` option
  ({ref}`group_velocity_tag`).
- Non-analytical term correction is implemented in C, which accelerates the
  calculation speed.

## Feb-7-2013: Version 1.6.3

- Arbitral projection direction is allowed for thermal displacements
  calculation. ({ref}`thermal_displacements_tag`)
- A new tag `WRITEDM` and an option `--writedm` are implemented. Dynamical
  matrices are written into `qpoints.yaml` when this is used together with the
  `QPOINTS` mode. ({ref}`writedm_tag`)

## Nov-13-2012: Version 1.6.2

- A small fix of FHIaims.py.

## Nov-4-2012: Version 1.6.1

- Implementation of database of character table for another type of point group
  -3m.
- A new option `--irreps` or `IRREPS` tag (Experimental).
- `character_table.yaml` output.
- Eigenvectors output in`modulation.yaml` was recovered.

## Oct-22-2012: Version 1.6

- Experimental support of band connection. ({ref}`band_connection_tag`)
- Experimental support of mode Grüneisen parameter calculation.
  ({ref}`phonopy_gruneisen`)
- Format of `MODULATION` tag was modified. ({ref}`modulation_tag`)
- Phonopy is controlled by command line options more than before. `--qpoints`,
  `--modulation` and `--anime` options are prepared.
- Symmetry finder update.
- Implementation of database of character table for the point group 32. Fix -3m
  database.

## June-29-2012: Version 1.5

- Bug fix on plotting PDOS with labels.
- The array structures of qpoints, distances, frequencies, eigenvalues,
  eigenvectors in BandStructure are changed to the lists of those values of
  segments of band paths. For qpoints, frequencies, eigenvalues, eigenvectors,
  the previous array structures are recovered by numpy.vstack and for distances,
  numpy.hstack.
- Experimental support on thermal displacement.
- Experimental support on fitting DOS to a Debye model ({ref}`debye_model_tag`)
  implemented by Jörg Meyer.

## May-22-2012: Version 1.4.2

- Bug fix on showing the values of thermal properties. No bug in plot and yaml.

## May-21-2012: Version 1.4.1

- Avoid list comprehension with else statement, because it is not supported in
  old python versions.

## May-13-2012: Version 1.4

- `--writefc` option is implemented.
- In using `MODULATION` tag, phase factor for each mode can be specified as the
  third value of each mode in degrees.
- Arguments of `get_modulation` in Phonopy module were modified. The phase
  factor is now included in `phonon_modes`.
- Class `Phonopy` was refactored. All private variables were renamed as those
  starting with an underscore. Some basic variables are obtained with the same
  variable names without the underscore, which was implemented by the function
  `property`.
- The labels of segments of band structure plot are specified by `BAND_LABELS`
  ({ref}`band_labels_tag`).
- `--band` option is implemented.
- `GAMMA_CENTER` tag and `--gc`, `--gamma_center` option are implemented
  ({ref}`mesh_tag`).
- `phonopy-qha` was polished. Most of the code was moved to
  `phonopy/qha/__init__.py`.
- `Phonopy::get_mesh` and `Phonopy::get_band_structure` were modified. Instead
  of eigenvalues, frequencies are returned.
- The order of return values of `Phonopy::get_thermal_properties` was changed as
  numpy arrays of temperatures, Helmhotlz free energies, entropies, and heat
  capacities at constant volume.
- Arguments of the class `ThermalProperties`, `Dos`, and `PartialDOS` were
  changed. Instead of eigenvalues, frequencies are used.
- The default sigma value used for total and partial DOS was changed to
  (max_frequency - min_frequency) / 100.
- Symmetry finder update.

## Mar-20-2012: Version 1.3

- C implementations of a few parts of `force_constants.py` to speed up.
- spglib update.
- Many small modifications.
- License is changed to the new BSD from the LGPL.

## Oct-13-2011: Version 1.2.1

- Bug fix of the option `--dim` with 9 elements.

## Oct-12-2011: Version 1.2

- Closing support of the `--nac_old` option.
- The option `--nomeshsym` is available on the manual.
- Symmetry finder update that includes the bug fix of Wyckoff letter assignment.
- Showing site-symmetry symbols with respective orientations in the output of
  `--symmetry` option.
- Code cleanings of `settings.py`, `force_constant.py`, etc.
- Starting implementation of `character_table.py` ({ref}`irreps_tag`).

## Sep-19-2011: Version 1.1

- `--readfc` option is implemented.
- A bit of clean-up of the code `dynamical_matrix.py`, `force_constant.py` and
  `_phonopy.c` to make implementations similar to the formulations often written
  in text books.

## Sep-5-2011: Version 1.0

- `settings.py` is moved to `phonopy/cui/Phonopy`. The configure parser from a
  file and options is modified.
- Usage of `MODULATION` tag was changed.
- The option `--nosym` is available on the manual.

## Aug-8-2011: Version 0.9.6

- Symmetry finder update
- Wyckoff positions are shown with `--symmetry` option

## Jun-7-2011: Version 0.9.5.1

- Bug fix of `get_surrounding_frame` in `cells.py` by Jörg Meyer and Christian
  Carbogno.

## Errata of document

The cell matrix definition of `Atoms` class was transposed.

## Jun-3-2011: Version 0.9.5

- Wien2k interface is updated ({ref}`wien2k_interface`), but this is still quite
  experimental support.
- More information is involved in `disp.yaml`. Along this modification,
  supercells with displacements can be created solely from `disp.yaml` using
  `dispmanager`.
- Instead of `TRANSLATION` tag, `FC_SYMMETRY` is created
  ({ref}`fc_symmetry_tag`).
- Closing support of `--fco` option.
- Add a few more examples in the `example` directory.
- Symmetry finder update
- `propplot` is updated for the `--gnuplot` option.

## Errata of document

The example of `FORCE_SETS` was wrong and was fixed. The explanation of the
document is correct.

## Apr-18-2011: Version 0.9.4.2

- In the setting tag `BAND`, now comma `,` can be used to disconnect the
  sequence of band paths ({ref}`band_structure_related_tags`).

- `dispmanager`, an auxiliary tool for modifying `disp.yaml`, is developed.

- Symmetry finder update to spglib-1.0.3.1. Almost perfect casting to a Bravais
  lattice is achieved using `--symmetry` option.

- The setting tags `TRANSLATION`, `PERMUTATION`, and `MP_REDUCE` are ceased.

## Feb-26-2011: Version 0.9.4.1

- Wien2k interface bug fix

## Feb-20-2011: Version 0.9.4

- Big phonopy-interface change was imposed. Some of filenames and formats of
  input and output files are modified. **There is no default setting filename**
  like `INPHON` (setting file is passed as the first argument). Some of tag
  names and those usage are also modified. Please first check
  {ref}`examples_link` for the new usage.

  List of changes:

  - Setting file has to be passed to phonopy as the first argument.
  - FORCES is replaced by FORCE_SETS ({ref}`file_forces`).
  - DISP is replaced by disp.yaml.
  - LSUPER tag is removed. Please use -d option.
  - NDIM and MATDIM tags are replaced by DIM tag ({ref}`dimension_tag`).
  - Band structure setting tags are changed to BAND tag
    ({ref}`band_structure_related_tags`).
  - DOS tag is renamed to DOS_RANGE tag ({ref}`dos_related_tags`).

  These changes are applied only for the phonopy interface. Internal simulation
  code has not been touched, so **physical results would not be affected**. If
  you have any questions, please send e-mail to phonopy {ref}`mailinglist`.

- `phonopy-FHI-aims` had not worked in some of previous versions. Now it works
  by Jörg Meyer and Christian Carbogno.

- Directory structure of the code was changed.

- Symmetry finder update to spglib-1.0.2

- [**Experimental**] Finding Bravais lattice using `--symmetry` option.

- [**Experimental**] Modulated structure along specified phonon modes by
  `MODULATION` tag ({ref}`modulation_tag`).

## Jan-21-2011: Version 0.9.3.3

- Animation file output update ({ref}`animation_tag`). The `ANIME` tag format
  was changed.

## Jan-12-2011: Version 0.9.3.2

- `phonopy-qha` is updated. A few options are added
  ({ref}`phonopy_qha_options`). Calculation under pressure is supported by
  `--pressure` option.

- Primitive cell search and Bravais lattice output are integrated into the
  symmetry search with `--symmetry` option.

## Errata of document

- There were mistakes in the documents for the `PRIMITIVE_AXIS` and `MATDIM`.
  The 9 values are read from the first three to the last three as respective
  rows of the matrices defined.

## Dec-30-2010: Version 0.9.3.1

- Bug fix of `-f` option.
- The output filenames of `phonopy-qha` are modified and summarized at
  {ref}`phonopy_qha_output_files`.

## Dec-5-2010: Version 0.9.3

- The license is changed to LGPL.
- `MASS` tag is recreated ({ref}`mass_tag`).
- `--mp` option is created. This works like the `MP` tag.
- Improvement of `phonopy-qha` both in the code and {ref}`manual <phonopy_qha>`.
- The bug in `--fco` option was fixed.

## Nov-26-2010: Version 0.9.2

- spglib update (ver. 1.0.0)
- ASE.py is removed. Compatible class and functions, Atoms, write_vasp, and
  read_vasp, are implemented.
- A `vasprun.xml` parser wrapper is implemened to avoid the broken `PRECFOCK` in
  vasprun.xml of VASP 5.2.8.

## Sep-22-2010: Version 0.9.1.4

- The new tag `ANIME_TYPE` supports `xyz` and `xyz_jmol` formats by Jörg Meyer
  and Christian Carbogno, and also `A set of`POSCAR` files corresponding to
  animation frames.

- Fix bugs in `trim_cell` and `Primitive.__supercell_to_primitive_map` in
  `cells.py`. When :math:`M_s^{-1}M_p` is not symmetric, the supercell was not
  created correctly.

- `phonopy-FHI-aims` update by jm.

## Aug-24-2010: Version 0.9.1.3

- Update symmetry finder of spglib. Now precision is in Cartesian distance.

- The animation output for `arc` didn't work. Now it works.

- Qpoint mode didn't work with bugs. Now it works.

- `--vasp` option is renamed to `--cell` or `-c`.

- The new options `--symmetry`, `--displacement` or `-d`, `--dim`,
  `--primitive_axis` are implemented.

- The option `--ndim` is replaced with `--dim` with `-d` option.

## June-10-2010: Version 0.9.1.2

- The code on non-analytical term correction is included in the
  `DynamicalMatrix` class. Data sets read by `parse_BORN` are set by
  `set_non_analytical_term` and gotten by `get_non_analytical_term`. The
  q-vector direction (only direction is used in the non-analytical term
  correction) is set by `set_q_non_analytical_term`. However for emprical
  damping function, some distance is used, i.e., when a q-point is getting away,
  non-analytical term is weaken. For this purpose, the second argument of
  `set_q_non_analytical_term` is used.

  At the same time, a small problem on the previous implementation was found.
  When a reduced q-point is out of the first Brillouin zone, it is not correctly
  handled. Currently it is fixed so as that when absolute values of elements of
  the reduced q-point are over 0.5, they are reduced into -0.5 < q < 0.5.

  [**Attention**] The previous `--nac` option is moved to `--nac_old`. `--nac`
  is used for different method of the non-analytical term correction at general
  q-points. This will be documented soon.

- Bug fix on `write_FORCES` in `file_IO.py`. When order of displacements in
  `DISP` file is not ascending order of atom indices, it was not correctly
  re-ordered. Because the default order of phonopy is ascending order, usually
  there is no problem for the most users.

- `phonopy-FHI-aims`

  - adapted to extensions of dynamical_matrix with respect to non-analytical
    corrections
  - added support for animation infrastructure
  - moved several options to control.in

  by Jörg Meyer and Christian Carbogno

## May-11-2010: Version 0.9.1.1

- `phonopy-FHI-aims` adapted to split of dos array into the two seperate omega,
  dos arrays in TotalDOS class by Jörg Meyer.

## May-10-2010: Version 0.9.1

- The methods of get_partial_DOS and get_total_DOS are added to the Phonopy
  class.

## Apr-12-2010: Version 0.9.0.2

- spglib bug was fixed. If the crystal structure has non-standard origin, the
  translation was not correctly handled. This problem happened after version
  0.9.0.

## Apr-12-2010: Version 0.9.0.1

- spglib update

## Apr-10-2010: Version 0.9.0

- Phonopy module (`__init.py__`) is heavily revised and the script `phonopy` is
  rewritten using the phonopy module. Therefore there may be bugs. Be careful.
  Document of the phonopy module will be updated gradually.
- A small Wien2k interface document is added ({ref}`wien2k_interface`).
- A script `phonopy-FHI-aims` and its examples are added by Jörg Meyer.
- spglib update

## Mar-10-2010: Version 0.7.4

- spglib update
- Animation mode ({ref}`animation_tag`)

## Feb-10-2010: Version 0.7.3

- Bug fix for Wien2k mode

## Jan-12-2010: Version 0.7.2

- [**Experimental**] Non-analytical term correction was implemented.

## Dec-8-2009: Version 0.7.1 released

- {ref}`auxiliary_tools` `propplot` is added.
- Memory consumption is reduced when using `-f` option to handle large
  vasprun.xml files.

## Nov-24-2009: Version 0.7.0 released

- {ref}`auxiliary_tools` `bandplot` and `pdosplot` are prepared.
- Formats of `band.yaml`, `mesh.yaml`, and `qpoints.yaml` are slightly modified.
- There was bug in `PERMUTATION` tag to calculate symmetrized force constants.
  Now it is fixed. Usually this is not necessary to set because this does not
  affect to result.
- Symmetry finder spglib is updated.
- `PM` tag is implemented. See {ref}`setting_tags`. Behaviors in the previous
  versions are `PM = AUTO`.

## Oct-14-2009: Version 0.6.2 released

- Installation process was changed slightly. See {ref}`install`.
- The command `phonopy` is stored in the `bin` directory. `phonopy.py` is
  renamed to `phonopy`.
- setup system is improved by Maxim V. Losev.
- `--fz` tag was implemented experimentally. This is supposed to enable to
  subtract residual forces on atoms in equilibrium structure from those in
  structure with atomic displacements.
