(migration_v5)=

# Migrating toward phonopy v5

Phonopy v5.0 will change parts of the Python API, the commands and some
default values. This page lists the planned changes, so that scripts
and calculations can be updated on v4.x before v5.0 is released. The
changes are of two kinds:

- Deprecated features. They still work in v4.x and give a warning. Most
  of them will be removed in v5.0. The `get_*_dict()` methods, some
  methods of `Symmetry`, `Modulation` and `PhonopyGruneisen`, and the
  `PhonopyQHA` class will be removed in v6.0.
- Changed defaults. Some options that are off in v4.x will be on in
  v5.0. The section of each option says how to get the v5.0 result now
  and how to keep the v4.x result.

Many of the deprecated `Phonopy` methods are replaced by result
objects. Each analysis returns a self-contained result object, and the
`Phonopy` instance holds only the inputs of the calculation (cells,
symmetry, force constants, NAC parameters). Every `run_*` method
already returns its result object in v4.x, and the property of
`Phonopy` with the same name gives the same object. The background and
the deprecation policy are described in {ref}`development`.

```{note}
v5.0 has not been released yet, and the plans on this page can still
change before the release. Check the {ref}`changelog` of the version
you upgrade to for the final list.
```

```{contents}
:depth: 2
:local:
```

## Deprecated methods: `get_*_dict()`

Each `get_*_dict()` method returns a dictionary. The replacement is the
result object that the matching `run_*` method returns, which the
property of the same name also gives. The attributes of the result
object replace the keys of the dictionary. These methods will be
removed in v6.0.

| Deprecated method | Replacement (result object): attributes |
|-------------------|------------------------------------------|
| `get_band_structure_dict()` | `band_structure` (`BandStructure`): `qpoints`, `distances`, `frequencies`, `eigenvectors`, `group_velocities` |
| `get_mesh_dict()` | `mesh` (`Mesh`): `qpoints`, `weights`, `frequencies`, `eigenvectors`, `group_velocities` |
| `get_qpoints_dict()` | `qpoints` (`QpointsPhonon`): `frequencies`, `eigenvectors`, `group_velocities`, `dynamical_matrices` |
| `get_total_dos_dict()` | `total_dos` (`TotalDos`): `frequency_points`, `dos` |
| `get_projected_dos_dict()` | `projected_dos` (`ProjectedDos`): `frequency_points`, `projected_dos` |
| `get_thermal_properties_dict()` | `thermal_properties` (`ThermalProperties`): `temperatures`, `free_energy`, `entropy`, `heat_capacity` |
| `get_thermal_displacements_dict()` | `thermal_displacements` (`ThermalDisplacements`): `temperatures`, `thermal_displacements` |
| `get_thermal_displacement_matrices_dict()` | `thermal_displacement_matrices` (`ThermalDisplacementMatrices`): `temperatures`, `thermal_displacement_matrices`, `thermal_displacement_matrices_cif` |

### Example: band structure

**Deprecated:**

```python
ph.run_band_structure(paths)
d = ph.get_band_structure_dict()
frequencies = d["frequencies"]
```

**Replacement:**

```python
bs = ph.run_band_structure(paths)  # returns a BandStructure
frequencies = bs.frequencies
# or, equivalently, through the property:
frequencies = ph.band_structure.frequencies
```

### Example: thermal properties

**Deprecated:**

```python
ph.run_thermal_properties()
d = ph.get_thermal_properties_dict()
free_energy = d["free_energy"]
```

**Replacement:**

```python
tp = ph.run_thermal_properties()  # returns a ThermalProperties
free_energy = tp.free_energy
```

## Deprecated methods for one q-point: use `run_qpoints`

The methods that calculate the phonons at one q-point are replaced by
`run_qpoints`. It returns a `QpointsPhonon` result object, whose arrays
are indexed by q-point.

| Deprecated method | Replacement |
|-------------------|-------------|
| `get_frequencies(q)` | `run_qpoints([q]).frequencies[0]` |
| `get_frequencies_with_eigenvectors(q)` | `run_qpoints([q], with_eigenvectors=True)`: `frequencies[0]`, `eigenvectors[0]` |
| `get_dynamical_matrix_at_q(q)` | `run_qpoints([q], with_dynamical_matrices=True).dynamical_matrices[0]` |
| `get_group_velocity_at_q(q)` | `run_qpoints([q], with_group_velocities=True).group_velocities[0]` |

**Deprecated:**

```python
frequencies = ph.get_frequencies(q)
```

**Replacement:**

```python
frequencies = ph.run_qpoints([q]).frequencies[0]
```

## Other deprecated methods and parameters of `Phonopy`

| Deprecated | Replacement |
|------------|-------------|
| `get_modulated_supercells()` | `run_modulations()`, then `modulation.modulated_supercells` |
| `get_modulations_and_supercell()` | `modulation.modulations`, `modulation.supercell` |
| `set_irreps(...)` | `run_irreps(...)` |
| `get_moment()` | `run_moment().moment` (or the `moment` property) |
| `get_dynamic_structure_factor()` | `run_dynamic_structure_factor()`: `qpoints`, `dynamic_structure_factors` |
| `get_Debye_frequency()` | `total_dos.debye_frequency` |
| `set_Debye_frequency()` | `run_total_dos()`, then `total_dos.run_debye_frequency()` and read `total_dos.debye_frequency` |
| `produce_force_constants(forces=...)` | set the `forces` setter, then call `produce_force_constants()` |
| `run_modulations(..., delta_q=...)` | `run_modulations(..., degeneracy_lifting_direction=...)`, in reduced coordinates of the reciprocal lattice |
| `generate_displacements(..., is_trigonal=...)` | none; the parameter was for development |
| `run_irreps(..., symmetry_adapted=...)` | `is_symmetry_adapted` of `Phonopy(...)` or `phonopy.load(...)` |
| `set_force_constants_zero_with_radius(cutoff_radius)` | `phonopy.harmonic.force_constants.cutoff_force_constants`, then set the `force_constants` setter |

The `Modulation` object that `run_modulations()` returns also has the
methods `get_modulated_supercells()` and `get_modulations_and_supercell()`.
They are deprecated with the same replacements, and will be removed in
v6.0.

## Deprecated methods of `Symmetry`

These methods take no arguments, and are replaced by properties that
give the same values. They will be removed in v6.0.

| Deprecated method | Replacement |
|-------------------|-------------|
| `Symmetry.get_international_table()` | `Symmetry.international_table` |
| `Symmetry.get_Wyckoff_letters()` | `Symmetry.wyckoff_letters` |
| `Symmetry.get_independent_atoms()` | `Symmetry.independent_atoms` |
| `Symmetry.get_map_atoms()` | `Symmetry.map_atoms` |
| `Symmetry.get_map_operations()` | `Symmetry.map_operations` |

## Deprecated methods of `PhonopyGruneisen`

As in `Phonopy`, the `run_*` methods calculate the mode Grüneisen
parameters and return a result object, which is also given by the
property. The deprecated methods will be removed in v6.0.

| Deprecated method | Replacement |
|-------------------|-------------|
| `get_phonon()` | `phonon` |
| `set_mesh(...)` | `run_mesh(...)` |
| `get_mesh()` | `mesh` (`GruneisenMesh`): `qpoints`, `weights`, `frequencies`, `eigenvectors`, `gruneisen` |
| `set_band_structure(bands)` | `run_band_structure(paths)` |
| `get_band_structure()` | `band_structure` (`GruneisenBandStructure`): `qpoints`, `distances`, `frequencies`, `eigenvectors`, `gruneisen` |

When force constants are not set, `run_mesh` raises a `RuntimeError`,
whereas `set_mesh` prints a message and returns `False`. The `get_*`
methods of `GruneisenMesh` and `GruneisenBandStructure` are also
replaced by properties without `get_`, for example `get_weights()` by
`weights`.

**Deprecated:**

```python
gruneisen.set_mesh([10, 10, 10])
qpoints, weights, frequencies, _, gammas = gruneisen.get_mesh()
```

**Recommended:**

```python
mesh = gruneisen.run_mesh([10, 10, 10])
frequencies = mesh.frequencies
gammas = mesh.gruneisen
```

## Deprecated class: `PhonopyQHA` to `run_qha`

The `PhonopyQHA` class is deprecated. The replacement is the function
`phonopy.run_qha`, which takes one `Phonopy` instance per volume point,
computes the thermal properties internally, and returns an immutable
`QHAResult` dataclass. File writers and plotters became free functions in
`phonopy.qha.output` and `phonopy.qha.plot`. See
{ref}`phonopy_qha_python_api` for the full description including the new
lattice-parameter output. `PhonopyQHA` is kept until v6.0.

| Deprecated (`PhonopyQHA`)    | Replacement                                |
|------------------------------|--------------------------------------------|
| `PhonopyQHA(volumes, ...)`   | `run_qha(phonopys, ...)` (`QHAResult`)     |
| `volume_temperature`         | `QHAResult.equilibrium_volumes`            |
| `gibbs_temperature`          | `QHAResult.gibbs_free_energies`            |
| `entropy_temperature`        | `QHAResult.entropies`                      |
| `enthalpy_temperature`       | `QHAResult.enthalpies`                     |
| `bulk_modulus_temperature`   | `QHAResult.bulk_moduli`                    |
| `thermal_expansion`          | `QHAResult.thermal_expansion`              |
| `heat_capacity_P_polyfit`    | `QHAResult.heat_capacity_P.heat_capacities`|
| `heat_capacity_P_numerical`  | not provided (use `heat_capacity_P`)       |
| `gruneisen_temperature`      | `QHAResult.gruneisen_parameters`           |
| `helmholtz_volume`           | `QHAResult.helmholtz_volume`               |
| `write_*` methods            | functions in `phonopy.qha.output`          |
| `plot_*` methods             | functions in `phonopy.qha.plot`            |
| `bulk_modulus` (E-V fitting) | `phonopy.qha.core.BulkModulus`             |

Three of these replacements change units. `QHAResult.entropies`
and `QHAResult.heat_capacity_P.heat_capacities` are in eV/K where
`PhonopyQHA` reported J/K/mol, and `QHAResult.bulk_moduli` is in
eV/angstrom^3 where `bulk_modulus_temperature` reported GPa. `QHAResult` is
in eV, angstrom and K throughout, and the writers in `phonopy.qha.output`
convert back, so the output files are unchanged.

**Deprecated:**

```python
qha = PhonopyQHA(
    volumes=volumes,
    electronic_energies=energies,
    temperatures=temperatures,
    free_energy=fe_phonon,
    cv=cv,
    entropy=entropy,
)
volume_temperature = qha.volume_temperature
qha.write_volume_temperature()
```

**Replacement:**

```python
from phonopy import run_qha
from phonopy.qha.output import write_volume_temperature

result = run_qha(phonopys, temperatures, energies)  # returns a QHAResult
volume_temperature = result.equilibrium_volumes
write_volume_temperature(result)
```

The `phonopy-qha` command works in v5.x without change and is planned to be
removed in v6.0 together with `PhonopyQHA`. Its successor is `phonopy-run-qha`,
which reads `phonopy_params.yaml` instead of `thermal_properties.yaml`. See
{ref}`phonopy_run_qha_command`.

## Deprecated utility method

| Deprecated method | Replacement |
|-------------------|-------------|
| `Phonopy.copy()` | `Phonopy.replicate()` |

`copy()` and `replicate()` both build a new instance from the same
init parameters. The force constants, the NAC parameters and the other
internal state are not copied to the new instance by either method.
`copy()` is deprecated already in v4.x to extend the notice period.

## Deprecated parameter: `group_velocity_delta_q`

Group velocities are calculated with the analytical derivative of the
dynamical matrix by default, also with the non-analytical term
correction. The `group_velocity_delta_q` argument of `Phonopy(...)`,
which selects finite difference instead, is deprecated and will be
removed in v5.0. The `GV_DELTA_Q` tag and the `--gv-delta-q` option of
the `phonopy` command are removed with it.

To use finite difference from Python, use `GroupVelocity` directly.

**Deprecated:**

```python
ph = Phonopy(unitcell, supercell_matrix, group_velocity_delta_q=1e-5)
...
gv = ph.run_qpoints(qpoints, with_group_velocities=True).group_velocities
```

**Replacement:**

```python
from phonopy.phonon.group_velocity import GroupVelocity

gv_obj = GroupVelocity(
    ph.dynamical_matrix, q_length=1e-5, symmetry=ph.primitive_symmetry
)
gv_obj.run(qpoints)
gv = gv_obj.group_velocities
```

## Deprecated parameter: `hermitianize_dynamical_matrix`

The `hermitianize_dynamical_matrix` argument of `Phonopy(...)` is
deprecated and will be removed in v5.0. The dynamical matrix is always
Hermitianized, D <- (D + D^H) / 2, which is the default already. To
obtain the dynamical matrix without Hermitianization, pass
`hermitianize=False` to
`phonopy.harmonic.dynamical_matrix.get_dynamical_matrix`.

## Deprecated command options

Command option names are written with dashes, for example
`--band-points`. Option names with underscores, such as `--band_points`,
are still accepted with a warning in v4.x, and will not be accepted in
v5.0. Setting tags such as `BAND_POINTS` are not affected.

The `--trigonal` option and the `TRIGONAL` tag were for development.
They will be removed in v5.0, and there is no replacement.

The `--rust` option does nothing in v4.x, because the Rust backend is
the default. It will be removed in v5.0. Remove it from the command.

The following names of options and tags will be removed in v5.0. Each
works the same as the name in the right column, which stays:

| Deprecated            | Use instead                |
| --------------------- | -------------------------- |
| `MP` tag, `--mp`      | `MESH` tag, `--mesh`       |
| `--amin`              | `--amplitude`              |
| `--temperature`       | `--rd-temperature`         |

The `--mp` option of the `phonopy-gruneisen` command is also deprecated.
Use `--mesh` instead.

The `BAND_INDICES` tag and the `--band-indices` (`--bi`) option will be
removed in v5.0. They select the bands that are included in the thermal
properties. To select bands, use the `band_indices` parameter of
`Phonopy.run_thermal_properties` in Python. The band indices start at 0
there, and at 1 in `BAND_INDICES`:

```python
ph.run_thermal_properties(band_indices=[[0, 1, 2]])
```

The `CUTOFF_RADIUS` tag and the `--cutoff-radius` option will be removed
in v5.0. They set the force constants between atoms farther apart than
the given distance to zero. To do the same in Python, use
`cutoff_force_constants`, which changes the given array, and assign the
array to `Phonopy.force_constants`:

```python
from phonopy.harmonic.force_constants import cutoff_force_constants

fc = ph.force_constants
cutoff_force_constants(fc, ph.supercell, ph.primitive, cutoff_radius)
ph.force_constants = fc
```

The `IRREPS_SYMMETRY_ADAPTED` tag and the `--irreps-symmetry-adapted`
option will be removed in v5.0. Use the `SYMMETRY_ADAPTED` tag or the
`--symmetry-adapted` option instead. They find the degenerate bands by
symmetry in the other phonon calculations too, see
{ref}`SYMMETRY_ADAPTED <symmetry_adapted_tag>`.

The `FREQUENCY_CONVERSION_FACTOR` tag and the `--factor` option of the
`phonopy` command will be removed in v5.0. The default factor of each
calculator gives frequencies in THz, and thermal properties are wrong in
other units. To plot a band structure in another unit, use the `--factor`
option of `phonopy-bandplot`, which stays. For example, the factor from
THz to cm{math}`^{-1}` is 33.35641:

```bash
% phonopy-bandplot --factor=33.35641 band.yaml
```

In Python, set `Phonopy.unit_conversion_factor`.

The `SSCHA_ITERATIONS` tag and the `--sscha` option will be removed in
v5.0. Use the `phonopy-mlpsscha` command instead. It reads the potential
from `polymlp.yaml`, which `phonopy --pypolymlp` writes, and writes the
results to `mlpsscha.hdf5`:

```bash
% phonopy phonopy_params.yaml --pypolymlp
% phonopy-mlpsscha phonopy_params.yaml -t 300 --snapshots 1000 --iterations 10
```

For how to read `mlpsscha.hdf5`, see {ref}`polymlp-sscha`.

In v4.x, the `phonopy` command prints a warning for each of these names.

## Deprecated command: `phonopy-load`

The `phonopy-load` command runs the same calculation as `phonopy`, and
prints a warning that it is deprecated. In v5.0, `phonopy-load` will
only print that it was removed, and stop with exit status 1. Run
`phonopy` with the same arguments instead:

```bash
% phonopy phonopy_params.yaml --band auto
```

(migration_v5_c_extension)=

## Deprecated: the C extension

Since v4, the computations of phonopy run in `phonors`, the Rust
backend. The C extension of phonopy is kept as a legacy backend, which
is built only by hand. The C extension will be removed in v5.0, together
with the ways to select it:

- `lang="C"` of `Phonopy(...)` and `phonopy.load(...)`.
- The `--legacy-backend` option and the `USE_LEGACY_BACKEND` tag.

In v4.x, `lang="C"` gives a `DeprecationWarning`, and the `phonopy`
command prints a warning for `--legacy-backend` and `USE_LEGACY_BACKEND`.
Remove them to use the Rust backend, which is the default. The functions
and classes of the lower-level modules that take `lang` will not accept
`"C"` in v5.0 either. They give no warning in v4.x.

The non-analytical term correction of Gonze and Lee is calculated by the
Rust backend also when `lang="C"` is given, because the C extension does
not have the real-space sum of the dipole-dipole interaction.

## Moved modules: electronic states and free energies

| Deprecated module | Replacement |
|-------------------|-------------|
| `phonopy.qha.electron_states` | `phonopy.electron.states` |
| `phonopy.qha.electron_kpoint_sum` | `phonopy.electron.kpoint_sum` |
| `phonopy.qha.electron` | `phonopy.electron.states`, `phonopy.electron.tetrahedron` and `phonopy.electron.kpoint_sum` |

The old modules import the same names from the new ones and warn when
they are imported. v5.0 removes them. `compute_free_energy_and_entropy`
is removed with them; use `compute_thermal_properties_by_kpoint_sum`.

## Deprecated functions: electronic free energies as tuples

| Deprecated function | Replacement |
|---------------------|-------------|
| `phonopy.electron.tetrahedron.free_energy_from_dos` | `thermal_properties_from_dos` |
| `phonopy.electron.tetrahedron.compute_free_energy_by_tetrahedron` | `compute_thermal_properties_by_tetrahedron` |
| `phonopy.electron.kpoint_sum.compute_free_energy_by_kpoint_sum` | `compute_thermal_properties_by_kpoint_sum` |
| `phonopy.electron.kpoint_sum.get_free_energy_at_T` | `compute_thermal_properties_by_kpoint_sum` |
| `phonopy.qha.thermal.compute_electronic_contributions_from_states` | `compute_electronic_thermal_properties_from_states` |

The deprecated functions return tuples of arrays. The replacements return
`ElectronicThermalProperties`, whose fields are read by name and include
the heat capacity. Two differences change values:

- The free energy is F(T) - F(0) in every replacement.
  `compute_free_energy_by_kpoint_sum` and `get_free_energy_at_T` returned
  the band sum itself.
- `compute_electronic_thermal_properties_from_states` returns one
  `ElectronicThermalProperties` per volume, where
  `compute_electronic_contributions_from_states` returned arrays of shape
  (temperatures, volumes).

**Deprecated:**

```python
free_energy, entropy = compute_free_energy_by_tetrahedron(states, temperatures)
```

**Replacement:**

```python
properties = compute_thermal_properties_by_tetrahedron(states, temperatures)
free_energy = properties.free_energy
entropy = properties.entropy
```

## Other deprecated functions and parameters

These functions, parameters and modules are used mainly by code that
builds on the modules of phonopy. They will be removed in v5.0.

| Deprecated | Replacement |
|------------|-------------|
| `phonopy.units` (module) | `phonopy.physical_units.get_physical_units()` |
| `phonopy.structure.atoms.Atoms` | `PhonopyAtoms` |
| `symbol_map`, `atom_data` and `isotope_data` of `phonopy.structure.atoms` | `phonopy.structure.atomic_data.get_atomic_data()` |
| `phonopy.structure.cells.isclose(a, b, with_arbitrary_order=True)` | `phonopy.structure.cells.get_atom_order(a, b) is not None` |
| `CalculatorPhysicalUnits` used as a dictionary (`[]`, `get`, `keys`, `items`) | the attributes of `CalculatorPhysicalUnits` |
| a dictionary given as `physical_units` of `PhonopyYaml` | a `CalculatorPhysicalUnits` |
| `phonopy.interface.calculator.get_default_physical_units` | `phonopy.interface.calculator.get_calculator_physical_units` |
| `natom` given as a positional argument of `phonopy.file_IO.parse_FORCE_SETS` | `parse_FORCE_SETS(natom=...)` |
| `to_type2` of `parse_FORCE_SETS` and `parse_FORCE_SETS_from_strings` in `phonopy.file_IO` | `phonopy.structure.dataset.get_displacements_and_forces` |
| `keyword` of `phonopy.file_IO.is_file_phonopy_yaml` | `yaml_dict_keys` |
| `is_vasp5=False` of `phonopy.interface.vasp.get_vasp_structure_lines` | `is_vasp4=True` |
| `direct=False` of `phonopy.interface.vasp.get_vasp_structure_lines` | none |
| `with_full_terms` of `DynamicalMatrixGL(...)` | none; the real-space sum is always included |
| `DynamicalMatrix.is_nac()` | `isinstance(dynamical_matrix, DynamicalMatrixNAC)` |
| `phonopy.harmonic.dynmat_to_fc.ph2fc` | `Phonopy.ph2ph` |
| `dynamical_matrices`, `commensurate_points`, `eigenvalues` and `eigenvectors` of `DynmatToForceConstants(...)` | the attributes `dynamical_matrices` and `commensurate_points`, and the method `create_dynamical_matrices` |
| `get_force_constants`, `get_commensurate_points`, `get_dynamical_matrices` and `set_dynamical_matrices` of `DynmatToForceConstants` | the attributes `force_constants`, `commensurate_points` and `dynamical_matrices` |
| `phonopy.harmonic.force_constants.set_tensor_symmetry_PJ` | `symmetrize_force_constants_by_space_group` |
| `phonopy.phonon.grid.get_mock_symmetry_dataset` | `GridMatrix.grid_symmetry_dataset` |
| `phonopy.phonon.tetrahedron_method.get_tetrahedra_relative_grid_address` | `get_tetrahedra_relative_gr_grid_address` |
| `phonopy.phonon.random_displacements.bose_einstein_dist` | `phonopy.phonon.thermal_properties.bose_einstein_dist` |
| `t_min`, `t_max` and `t_step` of `ThermalProperties.run` | `ThermalProperties.set_temperature_range` |
| `perturbation` of `GroupVelocity.run` | `degeneracy_lifting_direction` |
| `rotations_cartesian` and `reciprocal_operations` of `VelocityMatrix(...)` | project the group velocities by `phonopy.phonon.group_velocity.get_little_group_projector` |
| `perturbation` and `degeneracy_lifting_direction` of `VelocityMatrix.run` | give `frequencies` and `eigenvectors` in the basis of choice |
| `VelocityMatrix.group_velocities` | `GroupVelocity`, or the diagonal of `velocity_matrices` projected by `get_little_group_projector` |
| `phonopy.spectrum.velocity.Velocity` | none |

% REMOVE-AT-V5: delete this section.

## Removed in v4.2.0: the `factor` argument

The `factor` argument of `Phonopy(...)` and `phonopy.load(...)` was
removed in v4.2.0, and giving it raises a `TypeError`. Set the
frequency unit conversion factor by the `unit_conversion_factor` setter
instead.

**Removed:**

```python
ph = Phonopy(unitcell, supercell_matrix, factor=521.471)
```

**Replacement:**

```python
ph = Phonopy(unitcell, supercell_matrix)
ph.unit_conversion_factor = 521.471
```

## Changed default: acoustic modes at Gamma in the thermal properties

The frequencies of the three acoustic modes at {math}`\Gamma` should be
zero, but phonopy computes them as small numbers of either sign. With
`CUTOFF_FREQUENCY = 0`, a mode with a small positive frequency enters
the sums of the thermal properties and a mode with a small negative one
does not. The thermal properties then depend on these small values. This
was the default up to v4.14.0.

The option `exclude_gamma_acoustic` removes the three acoustic modes at
{math}`\Gamma` from the free energy, the entropy, the heat capacity and
the zero-point energy. It is described under
{ref}`EXCLUDE_GAMMA_ACOUSTIC <exclude_gamma_acoustic_tag>`. It is off
by default in v4.x for `phonopy -t`, `Phonopy.run_thermal_properties`
and `run_qha`, and will be on by default in v5.0. `phonopy-mlpsscha`
and `phonopy-anisotropic-qha` have it on already.

The default `CUTOFF_FREQUENCY` follows this option. It is 0.01 THz with
the option off and 0 with the option on. With the defaults, the acoustic
modes at {math}`\Gamma` therefore stay out of the sums both before and
after v5.0. The result with the defaults changes at v5.0 only when a
mode other than these has a frequency between 0 and 0.01 THz, or when an
acoustic frequency at {math}`\Gamma` is larger than 0.01 THz. Reference
values made by v4.14.0 or earlier with the defaults can differ from both,
because the default `CUTOFF_FREQUENCY` was 0 then.

To get the v5.0 result now, add `--exclude-gamma-acoustic` to the
command, or `EXCLUDE_GAMMA_ACOUSTIC = .TRUE.` to the configuration
file:

```bash
% phonopy --mesh 31 31 31 -t --exclude-gamma-acoustic
```

From Python, pass `exclude_gamma_acoustic=True` to
`Phonopy.run_thermal_properties`. Until then, phonopy prints a warning
when an acoustic mode at {math}`\Gamma` enters the sums. To keep the
v4.x result after v5.0, use `--no-exclude-gamma-acoustic`,
`EXCLUDE_GAMMA_ACOUSTIC = .FALSE.` or `exclude_gamma_acoustic=False`.

The same option applies to the thermal displacements and the thermal
displacement matrices: `phonopy --td`, `phonopy --tdm`,
`Phonopy.run_thermal_displacements` and
`Phonopy.run_thermal_displacement_matrices`. It is off by default in
v4.x for them too, and will be on by default in v5.0. With the
default `FMIN` of 0, an acoustic mode at {math}`\Gamma` with a small
positive frequency enters these sums and makes the result meaningless.
phonopy prints a similar warning for them.

A calculation that sets `FMIN` to a small value, such as 0.01 THz,
already leaves out the acoustic modes at {math}`\Gamma` when their
frequencies are smaller than `FMIN`. The option on gives the same result
for such a calculation.

The same option applies to the random displacements at a temperature:
`phonopy --rd N --rd-temperature T`, `Phonopy.generate_displacements`
with `temperature`, and `Phonopy.init_random_displacements`. It is off
by default in v4.x for them too, and will be on by default in v5.0. The
default `CUTOFF_FREQUENCY` follows the option as above. With the option
off, the default of 0.01 THz leaves out the acoustic modes at
{math}`\Gamma`. With the option on, the default is 0, and an imaginary
mode with a small absolute frequency is given a large amplitude. To keep
the v4.x result after v5.0, use `--no-exclude-gamma-acoustic`, or set
`CUTOFF_FREQUENCY` to 0.01.

## Changed default: averaged tetrahedra for the electronic free energy

`phonopy-vasp-efe` and `run_qha` integrate the electronic free energy
F_el by the linear tetrahedron method. The
method cuts each cell of the k-point grid into tetrahedra along one of
its four diagonals, and this cut does not have the point-group symmetry
of the crystal. F_el is summed over the irreducible k-points only, so
the result depends slightly on which diagonal was cut.

The option `symmetrize_tetrahedra` averages the tetrahedron weights
over the cuts rotated by the point group. With the option on, the sum
over the irreducible k-points gives the same F_el as a sum over all
k-points. The option is off by default in v4.x and will be on by
default in v5.0.

To get the v5.0 result now, add `--symmetrize-tetrahedra` to
`phonopy-vasp-efe`:

```bash
% phonopy-vasp-efe --symmetrize-tetrahedra vasprun.xml-{00..10}
```

`phonopy-run-qha`, `phonopy-anisotropic-qha` and `run_anisotropic_qha` have the
option on by default already in v4.x. F_el in `fe-v.dat` of `phonopy-vasp-efe`
without the option is therefore different from theirs. The difference is larger
for a coarser k-point mesh. See
{ref}`electronic_thermal_properties_symmetrize_tetrahedra`.

From Python, pass `symmetrize_tetrahedra=True` to
`phonopy.electron.tetrahedron.compute_thermal_properties_by_tetrahedron`
or to `run_qha`. To keep the v4.x result after v5.0, use
`--no-symmetrize-tetrahedra` or `symmetrize_tetrahedra=False`.

## Changed default: averaged tetrahedra for the phonon DOS

The phonon DOS is calculated by the linear tetrahedron method. As in the
electronic free energy above, the tetrahedra are cut along one diagonal,
and this cut does not have the point-group symmetry of the crystal. The
total DOS, which is calculated from the irreducible _q_-points, depends on
which diagonal was cut. The projected DOS is calculated from all
_q_-points, and symmetrically equivalent atoms can have different
projected DOS.

The option `symmetrize_tetrahedra` averages the tetrahedron weights over
the point group. With the option on, the total DOS from the irreducible
_q_-points is the same as that from all _q_-points, and symmetrically
equivalent atoms have the same projected DOS. It is described under
{ref}`SYMMETRIZE_TETRAHEDRA <symmetrize_tetrahedra_tag>`. It is off by
default in v4.x and will be on by default in v5.0.

The size of the change depends on the crystal and the sampling mesh. The
Debye frequency obtained from the total DOS can also change. The DOS by the
smearing method does not depend on the tetrahedra.

With the option on, the `phonopy` command and `Phonopy.auto_projected_dos`
calculate the projected DOS from the irreducible _q_-points. The files
`mesh.yaml` and `mesh.hdf5` written in this calculation then have only the
irreducible _q_-points. To write all _q_-points after v5.0, use
`--nomeshsym` or `MESH_SYMMETRY = .FALSE.`.

To get the v5.0 result now, add `--symmetrize-tetrahedra` to the command,
or `SYMMETRIZE_TETRAHEDRA = .TRUE.` to the configuration file:

```bash
% phonopy --mesh 31 31 31 --dos --symmetrize-tetrahedra
```

From Python, pass `symmetrize_tetrahedra=True` to `Phonopy.run_total_dos`
and `Phonopy.run_projected_dos`. For the projected DOS, call `run_mesh`
without `is_mesh_symmetry=False`:

```python
ph.run_mesh([31, 31, 31], with_eigenvectors=True)
pdos = ph.run_projected_dos(symmetrize_tetrahedra=True)
```

To keep the v4.x result after v5.0, use `--no-symmetrize-tetrahedra`,
`SYMMETRIZE_TETRAHEDRA = .FALSE.` or `symmetrize_tetrahedra=False`. A
projected DOS calculated after `run_mesh` with `is_mesh_symmetry=False`
does not change.

## Changed default: degenerate bands found by symmetry

Bands that are degenerate by symmetry should have the same frequency,
but phonopy computes their frequencies with small numerical
differences. The eigenvectors of such a degenerate set are those that
the eigenvalue solver happens to return.

The option `is_symmetry_adapted` finds the degenerate bands at each
_q_-point from the symmetry of the _q_-point. With the option on, the
bands of one degenerate set have the same frequency. The option is
used for the band structure, the mesh sampling, the calculation at
given _q_-points and the irreducible representations. It is described
under {ref}`SYMMETRY_ADAPTED <symmetry_adapted_tag>`. It is off by default
in v4.x and will be on by default in v5.0.

With the option on, the results change in the following ways:

- The frequencies of degenerate bands change by the size of the
  numerical differences.
- The eigenvectors of a degenerate set are another orthonormal basis of
  the same space. Tests that compare these eigenvectors with reference
  values made by v4.x will need new reference values, or the option
  turned off.
- With `BAND_CONNECTION = .TRUE.` ({ref}`band_connection_tag`), the
  order of the bands in the band structure can change, because the
  bands are connected by the overlap of the eigenvectors.
- In the calculation of the irreducible representations, the degenerate
  bands are no longer found from how close their frequencies are, and the
  tolerance given as the fourth value of `IRREPS` is not used. With
  `Q_DIRECTION` at {math}`\Gamma`, they are found as with the option off.
- The calculation takes longer.

Because of crystal symmetry, the option cannot be used with the NAC
method of Wang, or with a cell given by `PRIMITIVE_AXES` as the
primitive cell that is not primitive. The phonons are then calculated
as with the option off.

To get the v5.0 result now, add `--symmetry-adapted` to the command, or
`SYMMETRY_ADAPTED = .TRUE.` to the configuration file:

```bash
% phonopy --band auto --symmetry-adapted
```

From Python, pass `is_symmetry_adapted=True` to `Phonopy` or to
`phonopy.load`. To keep the v4.x result after v5.0, use
`--no-symmetry-adapted`, `SYMMETRY_ADAPTED = .FALSE.` or
`is_symmetry_adapted=False`.

## Getting all the v5.0 defaults now

To get the v5.0 result of the `phonopy` command now, add `--v5` to the
command, or `V5 = .TRUE.` to the configuration file. They turn on
`EXCLUDE_GAMMA_ACOUSTIC`, `SYMMETRIZE_TETRAHEDRA` and `SYMMETRY_ADAPTED`:

```bash
% phonopy --mesh 31 31 31 -t --v5
```

An option given explicitly takes priority over `--v5`. For example,
`--v5 --no-symmetry-adapted` turns on `EXCLUDE_GAMMA_ACOUSTIC` and
`SYMMETRIZE_TETRAHEDRA`, and turns off `SYMMETRY_ADAPTED`. See {ref}`V5 <v5_tag>`.

In v5.0, these options will be on by default. `--v5` and `V5` will still be
accepted there, so that a script with `--v5` runs without changes. They will
have no effect in v5.0 and a warning will be printed. They will be removed in
v6.0. After updating to v5.0, delete them from the scripts and the
configuration files.

`phonopy-vasp-efe` does not have `--v5`. Add `--symmetrize-tetrahedra` to this
command. `phonopy-run-qha` and `phonopy-anisotropic-qha` have the v5.0 defaults
already.

From Python, pass each parameter:

- `is_symmetry_adapted=True` to `Phonopy` or `phonopy.load`.
- `exclude_gamma_acoustic=True` to the methods of `Phonopy` that calculate
  the thermal properties, the thermal displacements and the random
  displacements, and to `run_qha`.
- `symmetrize_tetrahedra=True` to `Phonopy.run_total_dos`,
  `Phonopy.run_projected_dos`, `run_qha` and
  `phonopy.electron.tetrahedron.compute_thermal_properties_by_tetrahedron`.

## Finding deprecated calls in existing code

Python shows a `DeprecationWarning` of phonopy when the deprecated call
is in the script that is run, and hides it when the call is in a module
that the script imports. To see the deprecated calls in the imported
modules too, run the script with the warnings shown:

```bash
python -W default::DeprecationWarning your_script.py
```

pytest lists the `DeprecationWarning`s in its summary at the end of a
run. To make each deprecated call fail its test, turn the warnings into
errors:

```ini
[pytest]
filterwarnings =
    error::DeprecationWarning
```

This also turns the deprecation warnings of other packages into
errors. A filter on the module `phonopy`, such as
`error::DeprecationWarning:phonopy`, does not select the warnings of
phonopy, because phonopy gives each warning as a warning of the code
that calls phonopy.
