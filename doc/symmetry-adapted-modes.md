(symmetry_adapted_modes)=
# Symmetry-adapted phonon modes

This page explains the method of `phonopy/phonon/symmetry_adapted_modes.py`. The
class `SymmetryAdaptedModes` takes the dynamical matrix at one q-point and
returns the phonon frequencies, the eigenvectors and the band indices of each
irreducible subspace ({ref}`symmodes_decomposition`). The bands of one
irreducible subspace have the same frequency. The irreducible subspaces are
found from the symmetry of the q-point, including time reversal, and not from
how close the frequencies are. The function
`diagonalize_dynamical_matrices_by_symmetry` of the same module diagonalizes the
dynamical matrices at many q-points, such as the q-points of a mesh, and gives
which bands belong to one irreducible subspace. It does this with less
computation than `SymmetryAdaptedModes` run at each q-point. It runs the method
of `SymmetryAdaptedModes` only at the q-points where some irreducible subspace
has more than one dimension, and for these q-points together
({ref}`symmodes_many_qpoints`).

The method is based on the group theory given in {ref}`phonon_irreps`.
That page derives how the space-group operations and time reversal act on the
eigenvectors, defines the little group of q and the matrices that represent its
operations, and shows why time reversal pairs the bands at some q-points. This
page uses these results and refers to the sections and equations of that page.

At {math}`\Gamma` of ZnO in `example/ZnO`, the exact frequencies of the three
acoustic modes are zero, as in any crystal, because a uniform translation of the
crystal does not change its energy. The three modes have the same frequency, but
under the space-group operations and time reversal, which this page treats, they
need not span one irreducible subspace. One of the three modes belongs to the
representation {math}`A_1`, and the other two span an irreducible subspace of
{math}`E_1`. `SymmetryAdaptedModes` gives these two irreducible subspaces. If
the bands are instead grouped by how close their frequencies are, for example by
putting bands whose frequencies differ by less than a tolerance in one group,
the three modes are in one group.

The module is used by the irreducible-representation calculation when the
`IRREPS_SYMMETRY_ADAPTED` tag ({ref}`irreps_symmetry_adapted_tag`) is `.TRUE.`,
the `--irreps-symmetry-adapted` option is given, or `Phonopy.run_irreps` is
called with `symmetry_adapted=True`.

## Usage

In `example/ZnO`, the following script prints the band indices of each
irreducible subspace at one q-point with `SymmetryAdaptedModes`, and the
degenerate ids of `diagonalize_dynamical_matrices_by_symmetry` at two q-points.

```python
import phonopy
from phonopy.harmonic.dynamical_matrix import get_dynamical_matrices_at_qpoints
from phonopy.phonon.symmetry_adapted_modes import (
    SymmetryAdaptedModes,
    diagonalize_dynamical_matrices_by_symmetry,
)

ph = phonopy.load("phonopy_disp.yaml")
modes = SymmetryAdaptedModes(
    ph.dynamical_matrix, [0.1, 0.2, 0.5], ph.primitive_symmetry
)
print(modes.degenerate_sets)
qpoints = [[0.1, 0.2, 0.5], [0.1, 0.2, 0]]
dms = get_dynamical_matrices_at_qpoints(ph.dynamical_matrix, qpoints)
eigvals, eigvecs, ids = diagonalize_dynamical_matrices_by_symmetry(
    dms, qpoints, ph.primitive, ph.primitive_symmetry, symmetry_adapted=True
)
print(ids)
```

The output is

```
[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
[[ 0  0  2  2  4  4  6  6  8  8 10 10]
 [ 0  1  2  3  4  5  6  7  8  9 10 11]]
```

At (0.1, 0.2, 0.5), the 12 bands form six pairs. For each band, the degenerate
ids give the smallest index among the bands of the irreducible subspace of the
band. At (0.1, 0.2, 0), every irreducible subspace is one-dimensional. The
reason for the difference is given in {ref}`symmodes_many_qpoints`.
`diagonalize_dynamical_matrices_by_symmetry` also returns the eigenvalues
{math}`\omega^2` and the eigenvectors of the bands. The bands are in ascending
order of {math}`\omega^2`, and the bands of one irreducible subspace are
consecutive. With `symmetry_adapted=True`, the eigenvectors are those of
`SymmetryAdaptedModes`. The default is `symmetry_adapted=False`, which will
change to `True` in v5 ({ref}`symmodes_many_qpoints`).

`SymmetryAdaptedModes` has these attributes and methods:

| Name                             | Content                                                                 |
| -------------------------------- | ----------------------------------------------------------------------- |
| `frequencies`                    | Frequencies of the bands in ascending order                             |
| `eigenvectors`                   | C-type eigenvectors; column {math}`i` is the eigenvector of band {math}`i` |
| `degenerate_sets`                | Band indices of each irreducible subspace                               |
| `characters`                     | Characters of the unitary operations for each irreducible subspace      |
| `operations`                     | `LittleGroupOperation` of the little group, unitary ones first ({ref}`symmodes_little_group_operations`) |
| `get_representation_matrices(i)` | Matrices of the unitary operations for irreducible subspace {math}`i`   |

`SymmetryAdaptedModes` and `diagonalize_dynamical_matrices_by_symmetry` take the option
`with_time_reversal`, which is `True` by default. With `False`, the antiunitary
operations, the elements of {math}`\mathcal{A}_{\mathbf{q}}`
({ref}`symmodes_notation`), are not used.
`SymmetryAdaptedModes` also takes `factor`, the unit conversion factor of the
frequencies. A frequency is
{math}`\operatorname{sgn}(\omega^2)\sqrt{|\omega^2|}` times `factor`, so an
imaginary frequency is given as a negative number. By default the frequencies
are in THz.

(symmodes_notation)=
## Notation

The symbols below are used throughout the page. Other symbols are defined where
they first appear.

- {math}`n_a` is the number of atoms in the primitive cell. The dynamical matrix
  is a {math}`3n_a\times3n_a` matrix.
- {math}`L=(\mathbf{a}_1\ \mathbf{a}_2\ \mathbf{a}_3)` is the matrix whose
  columns are the basis vectors. In phonopy, `primitive.cell` stores the basis
  vectors as rows, so {math}`L` is `primitive.cell.T`.
- {math}`x_j` is the position of atom {math}`j` in crystallographic coordinates
  (a column vector), so that its position in Cartesian coordinates is
  {math}`Lx_j`. It is row {math}`j` of `primitive.scaled_positions`. The module
  uses the symmetrized {math}`L` and {math}`x_j` of
  {ref}`symmodes_symmetrized_geometry` in place of the input ones.
- {math}`\tilde q` is the q-point in crystallographic coordinates of the
  reciprocal basis vectors (a column vector). It is the `qpoint` argument. The
  dot between two crystallographic vectors is the sum of the products of their
  components, {math}`\tilde q\cdot x=\sum_i\tilde q_ix_i`.
- {math}`\mathbf{G}` is a reciprocal lattice vector. Its crystallographic
  coordinates {math}`\tilde G` are integers.
- {math}`\mathrm{S}=\{\mathrm{R}|\tau\}` is a space-group operation,
  {math}`\mathbf{r}\mapsto\mathrm{R}\mathbf{r}+\tau`, with the rotation
  {math}`\mathrm{R}` and the translation {math}`\tau` in Cartesian coordinates.
  spglib returns the integer matrix {math}`\tilde R` and the translation
  {math}`t` in crystallographic coordinates. They are related by
  {math}`\mathrm{R}=L\tilde RL^{-1}` and {math}`\tau=Lt`.
- {math}`\sigma_{\mathrm{S}}(j')=j` is the atom to which {math}`\mathrm{S}` sends
  atom {math}`j'`. The image of atom {math}`j'` is at the position of atom
  {math}`j` up to a lattice vector.
- {math}`\Theta` is the complex-conjugation operator,
  {math}`\Theta\mathbf{e}=\mathbf{e}^*`. It is antilinear,
  {math}`\Theta(c\,\mathbf{e})=c^*\,\Theta\mathbf{e}` for a complex number
  {math}`c`, so it is not a matrix. It represents time reversal.

The symbols below are defined in {ref}`phonon_irreps`.

- {math}`D^{\mathrm{C}}(\mathbf{q})` is the dynamical matrix that phonopy
  builds, with the phase convention called C-type
  ({ref}`phirreps_phase_convention`). Its eigenvectors are called C-type
  eigenvectors.
- {math}`V(\mathbf{G})` is the {math}`3n_a\times3n_a` diagonal matrix that has
  the factor {math}`\exp(2\pi i\,\tilde G\cdot x_j)` on the three components of
  atom {math}`j`. The C-type eigenvectors of one mode labelled
  {math}`\mathbf{q}` and {math}`\mathbf{q}+\mathbf{G}` are related by
  {math}`\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=V(\mathbf{G})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q}+\mathbf{G})`
  (Eq. {eq}`phirreps_ec_shift` of {ref}`phonon_irreps`).
- {math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}` are the
  two parts of the little group of {math}`\mathbf{q}`
  (the subsection on
  {ref}`the unitary and antiunitary operations of the little group <phirreps_gq_aq>`
  in {ref}`phonon_irreps`). {math}`\mathcal{G}_{\mathbf{q}}` has one
  space-group operation {math}`\mathrm{S}_{\mathbf{q}}` for each rotation
  {math}`\mathrm{R}` with {math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}`.
  {math}`\mathcal{A}_{\mathbf{q}}` has the product
  {math}`\mathrm{S}^\star\Theta` of time reversal and one space-group operation
  {math}`\mathrm{S}^\star` for each rotation {math}`\mathrm{R}` with
  {math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}`.
  {math}`|\mathcal{A}_{\mathbf{q}}|` is either zero or
  {math}`|\mathcal{G}_{\mathbf{q}}|`.
- {math}`T(\mathrm{S}_{\mathbf{q}})` and {math}`T(\mathrm{S}^\star\Theta)` are
  the unitary {math}`3n_a\times3n_a` matrices of Eqs. {eq}`phirreps_t` and
  {eq}`phirreps_t_anti` of {ref}`phonon_irreps`. {math}`\mathrm{S}_{\mathbf{q}}` acts on an eigenvector
  at {math}`\mathbf{q}` as {math}`T(\mathrm{S}_{\mathbf{q}})`, and
  {math}`\mathrm{S}^\star\Theta` acts as {math}`T(\mathrm{S}^\star\Theta)\Theta`
  ({ref}`phirreps_representation_matrix`).
- {math}`c` is the phase factor in the products of these matrices,
  {math}`T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)`,
  {math}`T(\mathrm{S}_1)T(\mathrm{S}_2^\star\Theta)=c\,T(\mathrm{S}_3^\star\Theta)`,
  {math}`T(\mathrm{S}_1^\star\Theta)T(\mathrm{S}_2)^*=c\,T(\mathrm{S}_3^\star\Theta)` and
  {math}`T(\mathrm{S}_1^\star\Theta)T(\mathrm{S}_2^\star\Theta)^*=c\,T(\mathrm{S}_3)`,
  where the rotation of {math}`\mathrm{S}_3` or {math}`\mathrm{S}_3^\star` is
  the product of the rotations of the two factors, and {math}`|c|=1` (Eqs.
  {eq}`phirreps_product_phase`, {eq}`phirreps_product_phase_theta`,
  {eq}`phirreps_product_phase_anti` and
  {eq}`phirreps_product_phase_anti_theta` of {ref}`phonon_irreps`). A product
  of two elements of the little group in the argument of {math}`T` or {math}`\Gamma` denotes the element of the little
  group that it equals up to a lattice translation.

(symmodes_little_group_operations)=
## Operations of the little group in the module

`get_little_group_operations` returns the operations of the little group of
{math}`\mathbf{q}` as a list of `LittleGroupOperation`. The elements of
{math}`\mathcal{G}_{\mathbf{q}}` come first, and the elements of
{math}`\mathcal{A}_{\mathbf{q}}` follow. Within each part, the operations are in
the order of `primitive_symmetry.symmetry_operations`. With
`with_time_reversal=False`, the list has only the elements of
{math}`\mathcal{G}_{\mathbf{q}}`. The attribute `operations` of
`SymmetryAdaptedModes` is this list.

Each `LittleGroupOperation` stores the matrix {math}`T(\mathrm{S}_{\mathbf{q}})`
or {math}`T(\mathrm{S}^\star\Theta)` without building the dense
{math}`3n_a\times3n_a` matrix. In each column of atom {math}`j'`, this matrix
has one nonzero {math}`3\times3` block, in the row of atom
{math}`\sigma_{\mathrm{S}}(j')`. The block is {math}`\mathrm{R}` multiplied by a
phase factor (Eq. {eq}`phirreps_t_elements` of {ref}`phonon_irreps`). In the
table, {math}`\mathrm{S}=\{\mathrm{R}|\tau\}` is {math}`\mathrm{S}_{\mathbf{q}}`
for an element of {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathrm{S}^\star` for an element {math}`\mathrm{S}^\star\Theta` of
{math}`\mathcal{A}_{\mathbf{q}}`.

| Field                | Content                                                                                               |
| -------------------- | ----------------------------------------------------------------------------------------------------- |
| `permutation[j']`    | {math}`\sigma_{\mathrm{S}}(j')`                                                                       |
| `phases[j']`         | Phase factor of the block of atom {math}`j'`, Eq. {eq}`phirreps_phase` of {ref}`phonon_irreps`        |
| `rotation_cartesian` | {math}`\mathrm{R}`                                                                                    |
| `rotation`           | {math}`\tilde R`                                                                                      |
| `translation`        | {math}`t`                                                                                             |
| `is_antiunitary`     | `True` for {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`                                  |

`permutation`, `phases` and `rotation_cartesian` are computed with the
symmetrized lattice and positions of {ref}`symmodes_symmetrized_geometry`.
`rotation` and `translation` are those that spglib returns.

(symmodes_symmetrized_geometry)=
## Symmetrized geometry

The relation {math}`T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)` (Eq.
{eq}`phirreps_product_phase` of {ref}`phonon_irreps`) and the orthogonality of
{math}`\mathrm{R}` hold only for a lattice and positions with
exact symmetry. An input file gives them with a finite number of digits, for
example one third as eight digits, and the error can exceed the tolerance used
to find degenerate eigenvalues in {ref}`symmodes_decomposition`. The lattice and
the positions are therefore symmetrized over all {math}`n_{\mathrm{op}}`
operations {math}`\mathrm{S}_s` of the space group before {math}`T` is built.

{math}`\mathrm{R}` is orthogonal exactly when
{math}`\tilde R^{\mathsf{T}}g\tilde R=g`, where {math}`g=L^{\mathsf{T}}L` is the
metric tensor. The metric tensor is therefore averaged over the rotations,

```{math}
g_{\mathrm{sym}}=\frac{1}{n_{\mathrm{op}}}\sum_s\tilde R_s^{\mathsf{T}}\,g\,\tilde R_s,
```

which satisfies this condition for every {math}`\tilde R_{s'}`, because
{math}`\tilde R_s\tilde R_{s'}` runs over all the rotations when {math}`s` does:

```{math}
\tilde R_{s'}^{\mathsf{T}}\,g_{\mathrm{sym}}\,\tilde R_{s'}
=\frac{1}{n_{\mathrm{op}}}\sum_s(\tilde R_s\tilde R_{s'})^{\mathsf{T}}\,g\,
(\tilde R_s\tilde R_{s'})
=g_{\mathrm{sym}}.
```

With the polar decomposition {math}`L=Qg^{1/2}`, where {math}`Q=Lg^{-1/2}` is
orthogonal, the lattice is replaced by

```{math}
L_{\mathrm{sym}}=Q\,g_{\mathrm{sym}}^{1/2}=L\,g^{-1/2}\,g_{\mathrm{sym}}^{1/2}.
```

{math}`L_{\mathrm{sym}}` has the metric tensor {math}`g_{\mathrm{sym}}`, so
{math}`L_{\mathrm{sym}}\tilde RL_{\mathrm{sym}}^{-1}` is orthogonal, and
{math}`L_{\mathrm{sym}}` differs from {math}`L` by the order of
{math}`g_{\mathrm{sym}}-g`. It is not in general the basis closest to
{math}`L` with this metric tensor, which is given by the orthogonal Procrustes
problem, but only the orthogonality of {math}`\mathrm{R}` is needed here.

Each position is replaced by the average of its images over the space group,
the projection onto the totally symmetric part:

```{math}
\bar x_j=\frac{1}{n_{\mathrm{op}}}\sum_s
\bigl[\tilde R_sx_{j'}+t_s+n_s\bigr],\qquad
j'=\sigma_{\mathrm{S}_s}^{-1}(j),
```

where {math}`n_s=\operatorname{rint}(x_j-\tilde R_sx_{j'}-t_s)` moves each image
next to {math}`x_j`. The translations {math}`t_s` from spglib are used
unchanged. The dynamical matrix is computed from the original structure, and the
difference is removed by its symmetrization in {ref}`symmodes_decomposition`.

(symmodes_decomposition)=
## Decomposition into irreducible subspaces

`SymmetryAdaptedModes` returns eigenvectors of the dynamical matrix that span
irreducible subspaces of the representation, defined below. The bands of one
irreducible subspace have the same frequency. Their number is the dimension of
the subspace, so no frequency tolerance enters.

The operations of {math}`\mathcal{G}_{\mathbf{q}}` are unitary and those of
{math}`\mathcal{A}_{\mathbf{q}}` are antiunitary. Each formula below has a part
for {math}`\mathcal{G}_{\mathbf{q}}` and a part for
{math}`\mathcal{A}_{\mathbf{q}}`, and the part for
{math}`\mathcal{A}_{\mathbf{q}}` drops out when {math}`\mathcal{A}_{\mathbf{q}}`
is empty. The paragraphs that begin with "When {math}`\mathcal{A}_{\mathbf{q}}`
is not empty" explain what the parts for {math}`\mathcal{A}_{\mathbf{q}}` add.
On a first reading, they can be skipped.

The group average of a {math}`3n_a\times3n_a` matrix {math}`M` is

```{math}
:label: symmodes_group_average
\langle M\rangle=\frac{1}{|\mathcal{G}_{\mathbf{q}}|+|\mathcal{A}_{\mathbf{q}}|}
\Bigl(\sum_{\mathrm{S}_{\mathbf{q}}\in \mathcal{G}_{\mathbf{q}}}T(\mathrm{S}_{\mathbf{q}})\,M\,T(\mathrm{S}_{\mathbf{q}})^\dagger
+\sum_{\mathrm{S}^\star\Theta\in \mathcal{A}_{\mathbf{q}}}T(\mathrm{S}^\star\Theta)\,M^*\,T(\mathrm{S}^\star\Theta)^\dagger\Bigr).
```

For a Hermitian {math}`M`, every term is Hermitian.

Since {math}`|\mathcal{A}_{\mathbf{q}}|` is either {math}`|\mathcal{G}_{\mathbf{q}}|` or zero (see
{ref}`symmodes_notation`), the denominator
{math}`|\mathcal{G}_{\mathbf{q}}|+|\mathcal{A}_{\mathbf{q}}|` is {math}`2|\mathcal{G}_{\mathbf{q}}|` or
{math}`|\mathcal{G}_{\mathbf{q}}|`.

{math}`\langle M\rangle` is the part of {math}`M` left unchanged by every
element of {math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}`.
For {math}`\mathrm{S}'_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`,

```{math}
T(\mathrm{S}'_{\mathbf{q}})\,\langle M\rangle\,T(\mathrm{S}'_{\mathbf{q}})^\dagger
=\frac{1}{|\mathcal{G}_{\mathbf{q}}|+|\mathcal{A}_{\mathbf{q}}|}
\Bigl(\sum_{\mathrm{S}_{\mathbf{q}}\in \mathcal{G}_{\mathbf{q}}}T(\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}})\,M\,T(\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}})^\dagger
+\sum_{\mathrm{S}^\star\Theta\in \mathcal{A}_{\mathbf{q}}}T(\mathrm{S}'_{\mathbf{q}}\mathrm{S}^\star\Theta)\,M^*\,T(\mathrm{S}'_{\mathbf{q}}\mathrm{S}^\star\Theta)^\dagger\Bigr)
=\langle M\rangle.
```

The first equality uses {math}`T(\mathrm{S}'_{\mathbf{q}})T(\mathrm{S}_{\mathbf{q}})=c\,T(\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}})`
and {math}`T(\mathrm{S}'_{\mathbf{q}})T(\mathrm{S}^\star\Theta)=c\,T(\mathrm{S}'_{\mathbf{q}}\mathrm{S}^\star\Theta)`
with {math}`|c|^2=1`, where a product of two elements in the argument of
{math}`T` denotes an element of the little group ({ref}`symmodes_notation`). The
second equality holds because {math}`\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}}` runs over
{math}`\mathcal{G}_{\mathbf{q}}` when {math}`\mathrm{S}_{\mathbf{q}}` does, and
{math}`\mathrm{S}'_{\mathbf{q}}\mathrm{S}^\star\Theta` runs over {math}`\mathcal{A}_{\mathbf{q}}` when
{math}`\mathrm{S}^\star\Theta` does. For
{math}`\mathrm{S}^{\star\prime}\Theta\in\mathcal{A}_{\mathbf{q}}`, the same rearrangement of
the two sums gives
{math}`T(\mathrm{S}^{\star\prime}\Theta)\,\langle M\rangle^*\,T(\mathrm{S}^{\star\prime}\Theta)^\dagger=\langle M\rangle`.

In the language of group theory, {math}`\langle M\rangle` is the projection of
{math}`M` onto the totally symmetric representation, in the space of
{math}`3n_a\times3n_a` matrices on which {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}` act as in Eq. {eq}`phirreps_t_action` of
{ref}`phonon_irreps`. Unlike the projections onto other irreducible
representations, it needs no character table, and it can include
{math}`\mathcal{A}_{\mathbf{q}}`.

The steps below find subspaces that are invariant and irreducible, in the sense
of the subsection on
{ref}`subspaces invariant under the unitary and antiunitary operations <phirreps_invariant>`
in {ref}`phonon_irreps`. A subspace is
invariant when {math}`T(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)\Theta` map it into itself, and irreducible
when no smaller nonzero subspace is invariant. The subsection on
{ref}`phirreps_three_cases` in {ref}`phonon_irreps` shows that the bands whose
eigenvectors span an irreducible subspace have the same frequency. For an orthonormal basis
{math}`U` ({math}`3n_a\times d`) of an invariant subspace, irreducible or not,
the {math}`d\times d` matrices {math}`\Gamma_U` are defined by
{math}`T(\mathrm{S}_{\mathbf{q}})U=U\Gamma_U(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)\Theta U=U\Gamma_U(\mathrm{S}^\star\Theta)`,
and are

```{math}
:label: symmodes_gamma_u
\Gamma_U(\mathrm{S}_{\mathbf{q}})=U^\dagger T(\mathrm{S}_{\mathbf{q}})U,
\qquad
\Gamma_U(\mathrm{S}^\star\Theta)=U^\dagger T(\mathrm{S}^\star\Theta)U^*.
```

### Steps

1. A complex matrix {math}`Y` with Gaussian random elements is drawn with a
   fixed seed, and {math}`X=\langle(Y+Y^\dagger)/2\rangle` is formed with
   Eq. {eq}`symmodes_group_average`. The dynamical matrix is averaged in the
   same way, {math}`D_{\mathrm{sym}}=\langle D^{\mathrm{C}}(\mathbf{q})\rangle`.
2. {math}`X` is diagonalized. Eigenvalues that differ by less than a relative
   tolerance are grouped, and each group of eigenvectors spans one subspace
   {math}`U^X_k` ({math}`3n_a\times d_k`). {math}`X` commutes with the
   operations, so each {math}`U^X_k` is invariant under them. For a random
   {math}`Y`, each {math}`U^X_k` is irreducible except by chance
   ({ref}`symmodes_commuting_matrices`), and step 3 checks it.
3. The character of subspace {math}`k` is computed for
   {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`,
   {math}`\chi_k(\mathrm{S}_{\mathbf{q}})=\operatorname{Tr}\Gamma_{U^X_k}(\mathrm{S}_{\mathbf{q}})`,
   where {math}`\Gamma_{U^X_k}` is given by Eq. {eq}`symmodes_gamma_u`. Each
   {math}`U^X_k` is checked to be irreducible by {math}`n_V=1`, where
   {math}`n_V` is defined around Eq. {eq}`phirreps_irreducibility` and is
   taken with {math}`V=U^X_k` ({ref}`phirreps_irreducibility_test`). When
   {math}`n_V\ne1` for one of the subspaces, steps 1 to 3 are run again with
   {math}`Y` drawn with another seed. When this fails for every {math}`Y`
   tried, the module stops with an error. Subspaces with the same dimension
   and the same characters to a tolerance are then collected into one type
   {math}`\mu`, which has {math}`m_\mu` subspaces of dimension {math}`d_\mu`.
   The subspaces are irreducible, so two of them with the same characters
   carry equivalent representations ({ref}`phirreps_three_cases`). The
   characters are those of the representative operations that spglib
   returns.
4. {math}`D_{\mathrm{sym}}` is diagonalized type by type. When
   {math}`m_\mu>1`, the eigenspaces {math}`U^X_k` of {math}`X` that have type
   {math}`\mu` are in general not eigenspaces of {math}`D_{\mathrm{sym}}`.
   Only the space that they span together is common to {math}`X` and
   {math}`D_{\mathrm{sym}}` ({ref}`symmodes_commuting_matrices`). For each type
   {math}`\mu`, the {math}`m_\mu` subspaces are therefore joined into
   {math}`B_\mu=(U^X_{k_1},\ldots,U^X_{k_{m_\mu}})`
   ({math}`3n_a\times m_\mu d_\mu`), and {math}`D_{\mathrm{sym}}` in this basis
   is

   ```{math}
   D_\mu=B_\mu^\dagger D_{\mathrm{sym}}B_\mu\qquad(m_\mu d_\mu\times m_\mu d_\mu).
   ```

   With the unitary matrix {math}`B=(B_{\mu_1},B_{\mu_2},\ldots)`,
   {math}`D_{\mathrm{sym}}` is block diagonal:

   ```{math}
   B^\dagger D_{\mathrm{sym}}B=\bigoplus_\mu D_\mu.
   ```

   Each {math}`D_\mu` is diagonalized:

   ```{math}
   Z_\mu^\dagger D_\mu Z_\mu=\Lambda_\mu,\qquad
   \Lambda_\mu=\operatorname{diag}(\lambda_{\mu,1}I_{d_\mu},\ldots,\lambda_{\mu,m_\mu}I_{d_\mu}),
   ```

   where {math}`Z_\mu` is unitary and the eigenvalues are in ascending order.
   Because {math}`B^\dagger D_{\mathrm{sym}}B` is block diagonal, the columns of
   {math}`B_\mu Z_\mu` are eigenvectors of {math}`D_{\mathrm{sym}}`. They are
   split into runs of {math}`d_\mu` columns,

   ```{math}
   B_\mu Z_\mu=(U^D_{\mu,1},\ldots,U^D_{\mu,m_\mu}),
   ```

   and the columns of each {math}`U^D_{\mu,n}` ({math}`3n_a\times d_\mu`) span
   one irreducible subspace with the eigenvalue {math}`\lambda_{\mu,n}`.
   {math}`\Lambda_\mu` has this form by Schur's lemma. In the computation, the {math}`d_\mu` values of a run
   differ slightly, and {math}`\lambda_{\mu,n}` is their mean.
5. The bases {math}`U^D_{\mu,n}` of one type are rotated so that they give the
   same matrices.
   `SymmetryAdaptedModes` runs this step, and
   `diagonalize_dynamical_matrices_by_symmetry` does not
   ({ref}`symmodes_many_qpoints`). {math}`U^D_{\mu,1}` is kept, and
   each {math}`U^D_{\mu,n}` with {math}`n\ge2` is replaced by
   {math}`U^D_{\mu,n}Q`, where the unitary {math}`d_\mu\times d_\mu` matrix
   {math}`Q` satisfies

   ```{math}
   :label: symmodes_align_relations
   Q^\dagger\Gamma_{U^D_{\mu,n}}(\mathrm{S}_{\mathbf{q}})\,Q=\Gamma_{U^D_{\mu,1}}(\mathrm{S}_{\mathbf{q}}),
   \qquad
   Q^\dagger\Gamma_{U^D_{\mu,n}}(\mathrm{S}^\star\Theta)\,Q^*=\Gamma_{U^D_{\mu,1}}(\mathrm{S}^\star\Theta),
   ```

   with {math}`\Gamma_{U^D_{\mu,n}}` given by Eq. {eq}`symmodes_gamma_u`.
   {math}`U^D_{\mu,n}Q` spans the same space as {math}`U^D_{\mu,n}`, so its
   columns are still eigenvectors with the same eigenvalue. {math}`Q` is found
   as in {ref}`symmodes_aligning_sets`.
6. The irreducible subspaces of all types are sorted by eigenvalue, and the
   frequencies are
   {math}`\operatorname{sgn}(\omega^2)\sqrt{|\omega^2|}` times the unit
   conversion factor.

The rotation of step 5 changes only the basis within each irreducible subspace.
The frequencies and the irreducible subspaces therefore stay the same, and so do
the characters, because
{math}`\operatorname{Tr}(Q^\dagger\Gamma_{U^D_{\mu,n}}(\mathrm{S}_{\mathbf{q}})Q)=\operatorname{Tr}\Gamma_{U^D_{\mu,n}}(\mathrm{S}_{\mathbf{q}})`.
The representation matrices change, and after the rotation
`get_representation_matrices` returns the same matrices for all irreducible
subspaces of one type. The common matrices
{math}`\Gamma_{U^D_{\mu,1}}(\mathrm{S}_{\mathbf{q}})` are not a standard form of
the irreducible representation. They depend on {math}`X` and on the basis
{math}`U^D_{\mu,1}` that the eigensolver in step 4 returns, so they cannot be
compared with the matrices in a table or with the matrices at another q-point.
The only guarantee is that all bases {math}`U^D_{\mu,n}` of one type give the
same matrices {math}`\Gamma_{U^D_{\mu,n}}`.

Two irreducible subspaces, with orthonormal bases {math}`U_1` and {math}`U_2`,
have the same type when a unitary matrix {math}`Q` gives
{math}`Q^\dagger\Gamma_{U_1}(\mathrm{S}_{\mathbf{q}})Q=\Gamma_{U_2}(\mathrm{S}_{\mathbf{q}})`
for all {math}`\mathrm{S}_{\mathbf{q}}`. Step 3 tells the types apart by the
dimension and the characters, which is enough because equivalent
representations have the same characters and inequivalent irreducible ones do
not.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty, the same type also requires
{math}`Q^\dagger\Gamma_{U_1}(\mathrm{S}^\star\Theta)Q^*=\Gamma_{U_2}(\mathrm{S}^\star\Theta)`
for all {math}`\mathrm{S}^\star\Theta`, and an irreducible subspace can carry
two irreducible representations of {math}`\mathcal{G}_{\mathbf{q}}`
({ref}`phirreps_corepresentations` in {ref}`phonon_irreps`). The dimension and
the characters for
{math}`\mathcal{G}_{\mathbf{q}}` are still enough to tell the types apart. No
character is computed for
{math}`\mathrm{S}^\star\Theta`. Its matrix
{math}`\Gamma_{U^X_k}(\mathrm{S}^\star\Theta)` changes to
{math}`W^\dagger\Gamma_{U^X_k}(\mathrm{S}^\star\Theta)W^*` under
{math}`U^X_k\to U^X_kW`, so for {math}`d_k=1` and {math}`W=e^{i\phi}` its
trace is multiplied by {math}`e^{-2i\phi}` and is not a property of the
subspace.
Tables of irreducible representations also give characters for
{math}`\mathcal{G}_{\mathbf{q}}` only.

When two irreducible subspaces of one type with {math}`d_\mu\ge2` have the same
eigenvalue to round-off, the eigensolver in step 4 returns an arbitrary
orthonormal basis of the {math}`2d_\mu`-dimensional eigenspace. A run of
{math}`d_\mu` of these vectors is then in general not an invariant subspace, and
the module does not detect this case.

(symmodes_commuting_matrices)=
### Form of a matrix that commutes with the operations

{math}`X` and {math}`D_{\mathrm{sym}}` are group averages, so both commute
with the operations of {math}`\mathcal{G}_{\mathbf{q}}`,
{math}`T(\mathrm{S}_{\mathbf{q}})XT(\mathrm{S}_{\mathbf{q}})^\dagger=X`, and the
same for {math}`D_{\mathrm{sym}}`. If {math}`X\mathbf{u}=\lambda\mathbf{u}`,
then
{math}`X(T(\mathrm{S}_{\mathbf{q}})\mathbf{u})=\lambda\,T(\mathrm{S}_{\mathbf{q}})\mathbf{u}`,
so each eigenspace of {math}`X` is closed under the operations. The same holds
for {math}`D_{\mathrm{sym}}`.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty,
{math}`T(\mathrm{S}^\star\Theta)X^*T(\mathrm{S}^\star\Theta)^\dagger=X`, and
because {math}`\lambda` is real,
{math}`X(T(\mathrm{S}^\star\Theta)\Theta\mathbf{u})=\lambda\,T(\mathrm{S}^\star\Theta)\Theta\mathbf{u}`.
The eigenspaces are therefore closed under {math}`\mathcal{A}_{\mathbf{q}}` as
well.

By Schur's lemma, a Hermitian matrix that commutes with the operations of
{math}`\mathcal{G}_{\mathbf{q}}` has, in a suitable basis, the form

```{math}
X=\bigoplus_\xi X_\xi\otimes I_{d_\xi},
```

where {math}`\xi` runs over the irreducible representations of
{math}`\mathcal{G}_{\mathbf{q}}`, {math}`d_\xi` is the dimension of {math}`\xi`,
and {math}`X_\xi` is a Hermitian {math}`m_\xi\times m_\xi` matrix, with
{math}`m_\xi` the number of times {math}`\xi` appears. Because of the factor
{math}`I_{d_\xi}`, each eigenvalue of {math}`X_\xi` is an eigenvalue of
{math}`X` with {math}`d_\xi` eigenvectors. They span a subspace that carries
{math}`\xi`, one irreducible component. An eigenspace of {math}`X` contains two
components only when two eigenvalues coincide. At
{math}`\Gamma` of NaCl, {math}`T_{1u}` appears twice, for the acoustic and the
optical modes, and {math}`X_{T_{1u}}` is {math}`2\times2`. The group average
makes {math}`X` a random matrix of this form, with a scale set by {math}`Y`
and not by the force constants. Eigenvalues of {math}`X` that belong to
different components fall within the relative tolerance of step 2 only by
chance. In the structures of `test/phonon/test_symmetry_adapted_modes.py`, the
eigenvalues in one component differ by at most {math}`3\times10^{-15}` and
those of different components by at least {math}`3\times10^{-5}`, relative to
the largest eigenvalue, against the tolerance of {math}`10^{-8}`. Each
eigenspace of {math}`X` is then one irreducible component, unless two
eigenvalues fall within the tolerance by chance.

{math}`D_{\mathrm{sym}}` has the same form in the same basis, with another
{math}`m_\xi\times m_\xi` matrix in place of {math}`X_\xi`. The two matrices
therefore share the space spanned by the components of one type, but in
general not the components themselves. At {math}`\Gamma` of NaCl, the space of
{math}`T_{1u}` is the whole six-dimensional space. The eigenvectors of
{math}`X_{T_{1u}}` split it into two components at random, and the
eigenvectors of {math}`D_{\mathrm{sym}}` split it into the acoustic and the
optical modes. {math}`X` gives the space of each type and its number of
components, and the split is found by diagonalizing
{math}`D_{\mathrm{sym}}` in that space (step 4).

{math}`D_{\mathrm{sym}}` is not used in place of {math}`X` because it is not
random. Accidental degeneracies make its eigenvalues coincide, and an
eigenspace of {math}`D_{\mathrm{sym}}` then contains more than one irreducible
component.

An eigenspace of {math}`D_{\mathrm{sym}}` is still closed. The subspace spanned
by each {math}`U^D_{\mu,n}` of step 4 is the intersection of one eigenspace of
{math}`D_{\mathrm{sym}}` with the space of type {math}`\mu`, and is closed
because both are. When two irreducible subspaces of one type have the same
eigenvalue, the subspace spanned by {math}`U^D_{\mu,n}` is only part of the
intersection and is in general not closed, the case that the module does not
detect.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty, {math}`X` is also unchanged
by {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`. This condition
relates the matrices {math}`X_\xi`, so that two of their eigenvalues can be
equal for every {math}`Y`, and two irreducible components of
{math}`\mathcal{G}_{\mathbf{q}}` then share one eigenspace, as in cases (b) and
(c) of {numref}`phirreps_corep_table`. Each eigenspace of {math}`X` is still
irreducible under {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}` together, except by chance. This is not proven
here, and step 3 checks it for every eigenspace with
Eq. {eq}`phirreps_irreducibility` of {ref}`phonon_irreps`
({ref}`phirreps_irreducibility_test`). For an invariant subspace with an
orthonormal basis {math}`V`, the number {math}`n_V` of that equation is the
dimension of a space of Hermitian matrices {math}`M_V`. These matrices are the
matrices {math}`V^\dagger XV` that {math}`X` of step 1 gives for different
{math}`Y`. When {math}`n_V=1`, {math}`V^\dagger XV` is a multiple of the
identity for every {math}`Y`, so that no {math}`X` splits {math}`V` into
eigenspaces with different eigenvalues.

(symmodes_many_qpoints)=
## Irreducible subspaces on many q-points

`diagonalize_dynamical_matrices_by_symmetry` diagonalizes the dynamical
matrices {math}`D^{\mathrm{C}}(\mathbf{q})` at many q-points, such as the
q-points of a mesh, and puts the bands into groups. A group is in general the
bands of one irreducible subspace. The exception is given at the end of this
section. The function returns the eigenvalues {math}`\omega^2`, the
eigenvectors, and for each band the smallest band index in the group of the
band. This is the same form as the result of `get_degenerate_ids` in
`phonopy.phonon.degeneracy`, which forms the groups from the frequencies. As
there, the bands are in ascending order of {math}`\omega^2`, and the bands of
one group are consecutive.

On a mesh, {math}`\mathcal{G}_{\mathbf{q}}` has only the identity at many
q-points. At such a q-point, {math}`\mathcal{A}_{\mathbf{q}}` is either empty or
has one element {math}`\mathrm{S}^\star\Theta`. When
{math}`\mathcal{A}_{\mathbf{q}}` is empty, the identity is the only element of
the little group. The identity sends every vector to itself, so every
one-dimensional space spanned by an eigenvector is invariant, and every
irreducible subspace is one-dimensional.

When {math}`\mathcal{A}_{\mathbf{q}}` has one element
{math}`\mathrm{S}^\star\Theta`, the subsection on {ref}`phirreps_antiunitary`
in {ref}`phonon_irreps` shows that the irreducible subspaces depend only on
{math}`\tilde q` and on the rotation {math}`\tilde R` and the translation
{math}`t` of {math}`\mathrm{S}^\star` in crystallographic coordinates. Let

```{math}
h=\tilde Rt+t.
```

The components of {math}`h` are integers, and {math}`\tilde q\cdot h` is an
integer or a half-integer.

- When {math}`\tilde q\cdot h` is an integer, every irreducible subspace is
  one-dimensional.
- When {math}`\tilde q\cdot h` is a half-integer, every irreducible subspace
  has an even dimension, and the bands form pairs of equal frequency.

In ZnO in `example/ZnO`, {math}`\mathrm{S}^\star` is the two-fold screw rotation
about the c axis, with {math}`\tilde R=\operatorname{diag}(-1,-1,1)` and
{math}`t=(0,0,\tfrac12)`, so {math}`h=(0,0,1)`. {math}`\tilde q\cdot h` is the
third component of {math}`\tilde q`. It is 1/2 at (0.1, 0.2, 0.5), where the
bands form pairs, and 0 at (0.1, 0.2, 0), where every irreducible subspace is
one-dimensional. In a crystal with inversion, the inversion is
{math}`\mathrm{S}^\star` at every q-point where {math}`\mathcal{G}_{\mathbf{q}}`
has only the identity, and {math}`h=0`. Every irreducible subspace is then
one-dimensional.

`diagonalize_dynamical_matrices_by_symmetry` uses this result, and
`SymmetryAdaptedModes` does not. `SymmetryAdaptedModes` finds each pair of bands
of the half-integer
case as one eigenspace of {math}`X` with dimension two
({ref}`symmodes_commuting_matrices`). When {math}`\mathcal{G}_{\mathbf{q}}` has
more operations than the identity, the module does not use the result of
{ref}`phirreps_antiunitary` for a single element
{math}`\mathrm{S}^\star\Theta`. {math}`X` is then averaged over
{math}`\mathcal{A}_{\mathbf{q}}` as well as over {math}`\mathcal{G}_{\mathbf{q}}`
by Eq. {eq}`symmodes_group_average`, and the eigenspaces of {math}`X` give the
irreducible subspaces ({ref}`symmodes_commuting_matrices`).

At a q-point where {math}`\mathcal{G}_{\mathbf{q}}` has only the identity and
time reversal does not pair the bands, the function does not run the method of
`SymmetryAdaptedModes`. The function finds the
little group of every q-point by Eqs. {eq}`phirreps_little_group` and
{eq}`phirreps_little_group_anti` of {ref}`phonon_irreps`, for all q-points at
once. It then divides the q-points
into two kinds.

1. At a q-point where {math}`\mathcal{G}_{\mathbf{q}}` has only the identity, and
   either {math}`\mathcal{A}_{\mathbf{q}}` is empty or {math}`\tilde q\cdot h`
   is an integer, every irreducible subspace is one-dimensional, as stated
   above. The eigenvalues and the eigenvectors there are those of the
   eigensolver, and the result for the groups is {math}`0,1,\ldots,3n_a-1`.
2. At the other q-points, steps 1 to 4 and step 6 of
   {ref}`symmodes_decomposition` are run, and the matrices of all these
   q-points are diagonalized together. Step 5 is not run. It rotates
   eigenvectors only inside an irreducible subspace, so it does not change the
   irreducible subspaces.

At the q-points of the second kind, the result depends on the option
`symmetry_adapted`. With `symmetry_adapted=True`, the eigenvalues, the
eigenvectors and the groups are those of `SymmetryAdaptedModes`, and every group
is one irreducible subspace. The eigenvalues and the eigenvectors are then those
of {math}`D_{\mathrm{sym}}` of step 1 instead of
{math}`D^{\mathrm{C}}(\mathbf{q})`. The two matrices are equal when
{math}`D^{\mathrm{C}}(\mathbf{q})` is unchanged by the operations of the little
group, as for force constants with the symmetry of the crystal.

The default is `symmetry_adapted=False`, which will change to `True` in v5. The
eigenvectors of {math}`D^{\mathrm{C}}(\mathbf{q})` from the eigensolver are
then used, with the bands in ascending order of frequency. These eigenvectors are
in general not those of `SymmetryAdaptedModes`, so each band is assigned to the
irreducible subspaces of `SymmetryAdaptedModes` by weights. Let
{math}`\mathbf{f}_i` be the eigenvectors of `SymmetryAdaptedModes` and
{math}`\mathbf{e}_j` the eigenvector of band {math}`j` from the eigensolver,
normalized to one. The weight of band {math}`j` in irreducible
subspace {math}`k` is

```{math}
w_{kj}=\sum_{i\in k}\bigl|\mathbf{f}_i^\dagger\mathbf{e}_j\bigr|^2,
```

where {math}`i` runs over the eigenvectors {math}`\mathbf{f}_i` that span
subspace {math}`k`, and the weights of one band sum to one over the irreducible
subspaces. Band {math}`j` is put in irreducible subspace {math}`k` when
{math}`w_{kj}>0.01`, and it is always put in the irreducible subspace of its
largest weight. Two bands put in one common irreducible subspace are in the same
group. Bands connected through other bands are also in the same group. For
example, when band 1 shares an irreducible subspace with band 2, and band 2
shares another with band 3, the three bands are in one group.

A band has a weight in two irreducible subspaces when the eigenvectors from the
eigensolver mix the two subspaces. This happens when the eigenvalues {math}`\omega^2` of the two
subspaces agree to round-off. The eigensolver can then return any mixture of the
eigenvectors of the two subspaces, and a group then contains the bands of more
than one irreducible subspace of `SymmetryAdaptedModes`. The three acoustic
modes at {math}`\Gamma` of ZnO at the top of this page are an example, because
their {math}`\omega^2` from the eigensolver are zero up to numerical noise.
`SymmetryAdaptedModes` finds a one-dimensional and a two-dimensional irreducible
subspace, and with the eigenvectors of the eigensolver the three bands form one
group. With `symmetry_adapted=True`, the two irreducible subspaces are two
groups.

The groups found from the weights need not consist of consecutive bands. When
three bands of one frequency belong to two groups, the eigensolver can return
them in the order of the groups A, B, A. The bands are then reordered to A, A, B,
and the eigenvalues and the eigenvectors are reordered with them. Two bands of
different groups change their order only when one of them lies between two
bands of the group of the other. These bands have the same {math}`\omega^2` to
round-off, so the bands stay in ascending order of {math}`\omega^2` to
round-off.

The dynamical matrices must be those at exactly the given q-points. The
dynamical matrix labelled {math}`\mathbf{q}+\mathbf{G}` differs from the one
labelled {math}`\mathbf{q}` by the factor {math}`V(\mathbf{G})`
({ref}`symmodes_notation`). This factor differs from atom to atom, so the
operations of the little group of {math}`\mathbf{q}` in general do not leave
such a matrix unchanged.

% (symmodes_irreducible_eigenspaces)=
% ## Appendix: Irreducibility of the eigenspaces of X
%
% This appendix shows that each eigenspace of {math}`X` in step 2 of
% {ref}`symmodes_decomposition` is irreducible under
% {math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}` together,
% except by chance.
%
% Let {math}`\mathcal{H}` be the set of the matrices
% {math}`\langle(Y+Y^\dagger)/2\rangle` for all complex {math}`3n_a\times3n_a`
% matrices {math}`Y`. A matrix {math}`M` is in {math}`\mathcal{H}` if and only if
% it is Hermitian and unchanged by the operations,
% {math}`T(\mathrm{S}_{\mathbf{q}})MT(\mathrm{S}_{\mathbf{q}})^\dagger=M` and
% {math}`T(\mathrm{S}^\star\Theta)M^*T(\mathrm{S}^\star\Theta)^\dagger=M`. The
% matrices in {math}`\mathcal{H}` are such matrices, as shown for {math}`X` at the
% beginning of {ref}`symmodes_commuting_matrices`. Conversely, for such an
% {math}`M`, every term of Eq. {eq}`symmodes_group_average` is {math}`M`, so
% {math}`Y=M` gives {math}`M`. For real {math}`a` and {math}`b`, {math}`aX_1+bX_2`
% is Hermitian and unchanged by the operations when {math}`X_1` and {math}`X_2`
% are, so {math}`\mathcal{H}` is a real vector space.
%
% Let {math}`N` be the largest number of distinct eigenvalues of a matrix in
% {math}`\mathcal{H}`, and let {math}`X_0\in\mathcal{H}` have {math}`N` distinct
% eigenvalues. Suppose that an eigenspace {math}`E` of {math}`X_0`, with the
% eigenvalue {math}`\lambda`, is reducible, that is, it contains a nonzero
% subspace {math}`E_1` smaller than {math}`E` that is closed under
% {math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}`. Let
% {math}`P=\sum_{i=1}^{m}\mathbf{v}_i\mathbf{v}_i^\dagger` be the orthogonal
% projector onto {math}`E_1`, where {math}`\mathbf{v}_1,\ldots,\mathbf{v}_m` form
% an orthonormal basis of {math}`E_1`. For every vector {math}`\mathbf{u}`,
% {math}`P\mathbf{u}` is in {math}`E_1`, and {math}`\mathbf{u}-P\mathbf{u}` is
% orthogonal to {math}`E_1`. {math}`P` is Hermitian.
% {math}`T(\mathrm{S}_{\mathbf{q}})` and {math}`T(\mathrm{S}^\star\Theta)\Theta`
% map {math}`E_1` onto itself and preserve orthonormality, so
% {math}`T(\mathrm{S}_{\mathbf{q}})\mathbf{v}_i` and
% {math}`T(\mathrm{S}^\star\Theta)\mathbf{v}_i^*` also form orthonormal bases of
% {math}`E_1`. Since {math}`\sum_i\mathbf{w}_i\mathbf{w}_i^\dagger` is {math}`P`
% for every orthonormal basis {math}`\mathbf{w}_i` of {math}`E_1`,
%
% ```{math}
% T(\mathrm{S}_{\mathbf{q}})PT(\mathrm{S}_{\mathbf{q}})^\dagger
% =\sum_i\bigl(T(\mathrm{S}_{\mathbf{q}})\mathbf{v}_i\bigr)\bigl(T(\mathrm{S}_{\mathbf{q}})\mathbf{v}_i\bigr)^\dagger=P,
% \qquad
% T(\mathrm{S}^\star\Theta)P^*T(\mathrm{S}^\star\Theta)^\dagger
% =\sum_i\bigl(T(\mathrm{S}^\star\Theta)\mathbf{v}_i^*\bigr)\bigl(T(\mathrm{S}^\star\Theta)\mathbf{v}_i^*\bigr)^\dagger=P,
% ```
%
% and {math}`P` is in {math}`\mathcal{H}`. Adding {math}`\varepsilon P` to
% {math}`X_0` shifts the eigenvalue only on {math}`E_1` and splits {math}`E` into
% two eigenspaces. Let {math}`\varepsilon` be real with
% {math}`0<|\varepsilon|<\min_{\lambda'\neq\lambda}|\lambda'-\lambda|`, where
% {math}`\lambda'` runs over the other eigenvalues of {math}`X_0`.
% {math}`X_0+\varepsilon P` is in {math}`\mathcal{H}`. Let {math}`E_2` be the set
% of the vectors of {math}`E` orthogonal to {math}`E_1`. Then
% {math}`E=E_1\oplus E_2`, and {math}`E_2` is not zero because {math}`E_1` is
% smaller than {math}`E`. With {math}`E_{\lambda'}` the eigenspace of {math}`X_0`
% with an eigenvalue {math}`\lambda'\neq\lambda`,
%
% ```{math}
% (X_0+\varepsilon P)\mathbf{u}=
% \begin{cases}
% (\lambda+\varepsilon)\mathbf{u}, & \mathbf{u}\in E_1,\\
% \lambda\mathbf{u}, & \mathbf{u}\in E_2,\\
% \lambda'\mathbf{u}, & \mathbf{u}\in E_{\lambda'},
% \end{cases}
% ```
%
% because {math}`P\mathbf{u}=\mathbf{u}` for {math}`\mathbf{u}\in E_1` and
% {math}`P\mathbf{u}=0` for {math}`\mathbf{u}` in {math}`E_2` and
% {math}`E_{\lambda'}`, which are orthogonal to {math}`E_1`.
% {math}`X_0+\varepsilon P` thus keeps the {math}`N-1` eigenvalues
% {math}`\lambda'` of {math}`X_0` other than {math}`\lambda`, keeps
% {math}`\lambda` on {math}`E_2`, which is not zero, and has
% {math}`\lambda+\varepsilon` on {math}`E_1`, which differs from {math}`\lambda`
% and from every {math}`\lambda'` by the choice of {math}`\varepsilon`. It has
% {math}`N+1` distinct eigenvalues, which is impossible by the definition of
% {math}`N`. No eigenspace of {math}`X_0` is therefore reducible. {math}`X_0` is
% any matrix in {math}`\mathcal{H}` with {math}`N` distinct eigenvalues, so every
% such matrix has irreducible eigenspaces.
%
% {math}`X` has {math}`N` distinct eigenvalues, except by chance, and therefore
% has irreducible eigenspaces. The matrices in {math}`\mathcal{H}` with fewer than
% {math}`N` distinct eigenvalues form a subset of {math}`\mathcal{H}` of measure
% zero, like a line in a plane. This follows from a general fact of real analysis.
% That a matrix has fewer than {math}`N` distinct eigenvalues can be written as a
% polynomial equation in the real and imaginary parts of its elements, which
% {math}`X_0` does not satisfy, and the solutions of such an equation form a
% subset of measure zero. {math}`X` is linear in the real and imaginary parts of
% {math}`Y` and takes every value in {math}`\mathcal{H}`. These parts are
% independent Gaussian random numbers in step 1, so {math}`X` falls into this
% subset only by chance. In the computation, two eigenvalues can also fall within
% the tolerance of step 2 by chance.

(symmodes_aligning_sets)=
## Appendix: Aligning the irreducible subspaces of one type

At {math}`\Gamma` of NaCl, the three acoustic modes and the three optical modes
each span an irreducible subspace, and both subspaces carry the type
{math}`\mu=T_{1u}`. Every orthonormal basis of such a subspace consists of
eigenvectors, so the basis is not unique, and the eigensolver in step 4 returns
one of the bases for each subspace. Which basis it returns can depend on the
eigensolver, the numerical library and the hardware. The matrices
{math}`\Gamma_{U^D_{\mu,1}}` and {math}`\Gamma_{U^D_{\mu,2}}` (Eq.
{eq}`symmodes_gamma_u`) of the two bases are therefore different, although the
two matrix representations are equivalent.

This appendix finds a unitary matrix {math}`Q` that rotates the basis
{math}`U^D_{\mu,n}` with {math}`n\ge2` within its irreducible subspace, so that
its matrices become those of the first basis {math}`U^D_{\mu,1}`. At
{math}`\Gamma` of NaCl, the matrices of the optical modes become those of the
acoustic modes. The rotated basis still consists of eigenvectors. One {math}`Q`
has to align the matrices of all operations at once, and finding such a
{math}`Q` is the problem that this appendix solves.

The method is shown first for {math}`\mathcal{G}_{\mathbf{q}}` alone. Let
{math}`Y_\mu` be a {math}`d_\mu\times d_\mu` complex Gaussian random matrix,
drawn with a fixed seed as {math}`Y` in step 1, and let

```{math}
:label: symmodes_align_sum
J_{\mu,n}=\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\Gamma_{U^D_{\mu,n}}(\mathrm{S}_{\mathbf{q}})\,Y_\mu\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}_{\mathbf{q}})^\dagger.
```

For {math}`\mathrm{S}'_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`,

```{math}
:label: symmodes_align_invariance
\Gamma_{U^D_{\mu,n}}(\mathrm{S}'_{\mathbf{q}})\,J_{\mu,n}\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})^\dagger
=\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\Gamma_{U^D_{\mu,n}}(\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}})\,Y_\mu\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}})^\dagger
=J_{\mu,n}.
```

The first equality uses
{math}`\Gamma_U(\mathrm{S}'_{\mathbf{q}})\Gamma_U(\mathrm{S}_{\mathbf{q}})=c\,\Gamma_U(\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}})`,
which follows from Eq. {eq}`symmodes_gamma_u` because
{math}`T(\mathrm{S}_{\mathbf{q}})U` lies in the space spanned by {math}`U`. The
phase factor {math}`c` of {math}`T` is the same for both bases and cancels. The
second equality holds because
{math}`\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}}` runs over
{math}`\mathcal{G}_{\mathbf{q}}` when {math}`\mathrm{S}_{\mathbf{q}}` does.
Products of operations are those of {ref}`symmodes_notation`.

To find {math}`Q`,
{math}`\Gamma_{U^D_{\mu,n}}(\mathrm{S}'_{\mathbf{q}})=Q\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})\,Q^\dagger`
from Eq. {eq}`symmodes_align_relations` is inserted into Eq.
{eq}`symmodes_align_invariance`, which gives

```{math}
\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})\,(Q^\dagger J_{\mu,n})\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})^\dagger=Q^\dagger J_{\mu,n},
```

so {math}`Q^\dagger J_{\mu,n}` commutes with every
{math}`\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})`. The representation is
irreducible, and by Schur's lemma {math}`Q^\dagger J_{\mu,n}=aI` with a complex
number {math}`a`, that is, {math}`J_{\mu,n}=aQ`. Taking the trace of
{math}`Q^\dagger J_{\mu,n}=aI`, with
{math}`Q^\dagger\Gamma_{U^D_{\mu,n}}(\mathrm{S}_{\mathbf{q}})=\Gamma_{U^D_{\mu,1}}(\mathrm{S}_{\mathbf{q}})\,Q^\dagger`
from Eq. {eq}`symmodes_align_relations`, gives

```{math}
a=\frac{|\mathcal{G}_{\mathbf{q}}|}{d_\mu}\operatorname{Tr}(Q^\dagger Y_\mu).
```

{math}`a` is zero only when {math}`\operatorname{Tr}(Q^\dagger Y_\mu)=0`, and
for a random {math}`Y_\mu` this happens only by chance. Since
{math}`J_{\mu,n}^\dagger J_{\mu,n}=|a|^2I`, the singular value decomposition
of {math}`J_{\mu,n}` is {math}`J_{\mu,n}=W(|a|I)Z^\dagger`, so that
{math}`WZ^\dagger=(a/|a|)Q=e^{i\theta}Q` with a real {math}`\theta`. For
{math}`\mathcal{G}_{\mathbf{q}}`, Eq. {eq}`symmodes_align_relations` fixes
{math}`Q` only up to such a phase factor, and the module chooses the
{math}`Q` with {math}`\theta=0`,

```{math}
Q=WZ^\dagger.
```

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty, Eq.
{eq}`symmodes_align_relations` for {math}`\mathrm{S}^\star\Theta` is rewritten
as

```{math}
:label: symmodes_align_relation_antiunitary
\Gamma_{U^D_{\mu,n}}(\mathrm{S}^\star\Theta)\,Q^*\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^\star\Theta)^\dagger=Q.
```

For {math}`\mathcal{G}_{\mathbf{q}}`, both {math}`Q` and {math}`e^{i\theta}Q`
satisfy Eq. {eq}`symmodes_align_relations`. In Eq.
{eq}`symmodes_align_relation_antiunitary`, replacing {math}`Q` with
{math}`e^{i\theta}Q` multiplies the left side by {math}`e^{-i\theta}` and the
right side by {math}`e^{i\theta}`, so {math}`e^{i\theta}Q` satisfies it only
when {math}`e^{2i\theta}=1`. {math}`WZ^\dagger` obtained from Eq.
{eq}`symmodes_align_sum` is {math}`e^{i\theta}Q` with {math}`\theta` set by
the random {math}`Y_\mu`, and in general does not satisfy Eq.
{eq}`symmodes_align_relation_antiunitary`. {math}`J_{\mu,n}` is therefore
given a second sum,

```{math}
J_{\mu,n}=\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\Gamma_{U^D_{\mu,n}}(\mathrm{S}_{\mathbf{q}})\,Y_\mu\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}_{\mathbf{q}})^\dagger
+\sum_{\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}}
\Gamma_{U^D_{\mu,n}}(\mathrm{S}^\star\Theta)\,Y_\mu^*\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^\star\Theta)^\dagger.
```

For {math}`\mathrm{S}'_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the
rearrangement in Eq. {eq}`symmodes_align_invariance` applies to each of the two
sums, and {math}`J_{\mu,n}` still satisfies Eq.
{eq}`symmodes_align_invariance`. For
{math}`\mathrm{S}^{\star\prime}\Theta\in\mathcal{A}_{\mathbf{q}}`,

```{math}
:label: symmodes_align_invariance_antiunitary
\Gamma_{U^D_{\mu,n}}(\mathrm{S}^{\star\prime}\Theta)\,J_{\mu,n}^*\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^{\star\prime}\Theta)^\dagger
=\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\Gamma_{U^D_{\mu,n}}(\mathrm{S}^{\star\prime}\mathrm{S}_{\mathbf{q}}\Theta)\,Y_\mu^*\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^{\star\prime}\mathrm{S}_{\mathbf{q}}\Theta)^\dagger
+\sum_{\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}}
\Gamma_{U^D_{\mu,n}}(\mathrm{S}^{\star\prime}\mathrm{S}^\star)\,Y_\mu\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^{\star\prime}\mathrm{S}^\star)^\dagger
=J_{\mu,n}.
```

The first equality uses
{math}`\Gamma_U(\mathrm{S}^{\star\prime}\Theta)\Gamma_U(\mathrm{S}_{\mathbf{q}})^*=c\,\Gamma_U(\mathrm{S}^{\star\prime}\mathrm{S}_{\mathbf{q}}\Theta)`
and
{math}`\Gamma_U(\mathrm{S}^{\star\prime}\Theta)\Gamma_U(\mathrm{S}^\star\Theta)^*=c\,\Gamma_U(\mathrm{S}^{\star\prime}\mathrm{S}^\star)`,
which follow from Eq. {eq}`symmodes_gamma_u` in the same way as for
{math}`\mathcal{G}_{\mathbf{q}}`. In the second equality,
{math}`\mathrm{S}^{\star\prime}\mathrm{S}_{\mathbf{q}}\Theta` runs over
{math}`\mathcal{A}_{\mathbf{q}}` when {math}`\mathrm{S}_{\mathbf{q}}` runs over
{math}`\mathcal{G}_{\mathbf{q}}`, and
{math}`\mathrm{S}^{\star\prime}\mathrm{S}^\star` runs over
{math}`\mathcal{G}_{\mathbf{q}}` when {math}`\mathrm{S}^\star\Theta` runs over
{math}`\mathcal{A}_{\mathbf{q}}`, so the two sums are exchanged.

Let {math}`M=Q^\dagger J_{\mu,n}`. Inserting
{math}`\Gamma_{U^D_{\mu,n}}(\mathrm{S}'_{\mathbf{q}})=Q\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})\,Q^\dagger`
and
{math}`\Gamma_{U^D_{\mu,n}}(\mathrm{S}^{\star\prime}\Theta)=Q\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^{\star\prime}\Theta)\,Q^{\mathsf{T}}`,
from Eqs. {eq}`symmodes_align_relations` and
{eq}`symmodes_align_relation_antiunitary`, into Eqs.
{eq}`symmodes_align_invariance` and
{eq}`symmodes_align_invariance_antiunitary` gives

```{math}
\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})\,M\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}'_{\mathbf{q}})^\dagger=M,
\qquad
\Gamma_{U^D_{\mu,1}}(\mathrm{S}^{\star\prime}\Theta)\,M^*\,\Gamma_{U^D_{\mu,1}}(\mathrm{S}^{\star\prime}\Theta)^\dagger=M.
```

Matrices with these two properties are closed under products and under the
Hermitian conjugate, so {math}`M^\dagger M` has them too. {math}`M^\dagger M` is
Hermitian and its eigenvalues are real, so its eigenspaces are closed under
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}`, as the
eigenspaces of {math}`X` in {ref}`symmodes_commuting_matrices`. The subspace
spanned by {math}`U^D_{\mu,1}` is irreducible under
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}` together
({ref}`symmodes_commuting_matrices`), so {math}`M^\dagger M` has one eigenvalue
{math}`r^2`, and {math}`V=M/r` is unitary. {math}`V` has the two properties
above, so {math}`QV` satisfies Eqs. {eq}`symmodes_align_relations` and
{eq}`symmodes_align_relation_antiunitary`, and {math}`J_{\mu,n}=r\,QV`. The
singular value decomposition gives {math}`WZ^\dagger=QV`, and the module takes
{math}`Q=WZ^\dagger` as before. {math}`r` is zero only when {math}`J_{\mu,n}=0`.
{math}`J_{\mu,n}` is linear in the real and imaginary parts of {math}`Y_\mu`, so
the {math}`Y_\mu` with {math}`J_{\mu,n}=0` form a linear subspace. This subspace
is not the whole space, because, for example, {math}`Y_\mu=Q` gives
{math}`J_{\mu,n}=(|\mathcal{G}_{\mathbf{q}}|+|\mathcal{A}_{\mathbf{q}}|)Q\neq0`.
A random {math}`Y_\mu` therefore falls into it only by chance.
