(symmetry_adapted_modes)=
# Symmetry-adapted phonon modes

This page explains the method of `phonopy/phonon/symmetry_adapted_modes.py`. The
class `SymmetryAdaptedModes` takes the dynamical matrix at one q-point and
returns the phonon frequencies, the eigenvectors and the degenerate sets. The
degenerate sets are decided by the symmetry of the q-point, including time
reversal, and not by how close the frequencies are. The function
`get_degenerate_ids_by_symmetry` of the same module gives only the degenerate
sets, at many q-points such as the q-points of a mesh. It does this with less
computation than `SymmetryAdaptedModes` run at each q-point. It diagonalizes no
matrix at a q-point where every band is a set of its own, and it diagonalizes
the matrices of the other q-points together ({ref}`symmodes_many_qpoints`).

Only a small part of this page is implemented directly in the module: the
matrices of the space-group operations, the average of a random matrix over the
little group, and the test of {ref}`symmodes_antiunitary`. The rest of the page
explains why these steps give the degenerate sets. This explanation rests on
the group theory of lattice vibrations and of time reversal developed by C.
Herring, A. A. Maradudin and S. H. Vosko, C. J. Bradley and A. P. Cracknell,
and others. {ref}`symmodes_literature` summarizes how this page relates to
their work.

At {math}`\Gamma` of ZnO in `example/ZnO`, the exact frequencies of the three
acoustic modes are zero, as in any crystal, because a uniform translation of the
crystal does not change its energy. The three modes have the same frequency, but
under the space-group operations and time reversal, which this page treats, they
need not form one set. One of the three modes belongs to the representation
{math}`A_1`, and the other two form a set of {math}`E_1`. `SymmetryAdaptedModes`
gives these two sets. If the bands are instead grouped by how close their
frequencies are, for example by putting bands whose frequencies differ by less
than a tolerance in one set, the three modes are in one set.

The module is used by the irreducible-representation calculation when the
`IRREPS_SYMMETRY_ADAPTED` tag ({ref}`irreps_symmetry_adapted_tag`) is `.TRUE.`,
the `--irreps-symmetry-adapted` option is given, or `Phonopy.run_irreps` is
called with `symmetry_adapted=True`.

## Usage

In `example/ZnO`, the following script prints the degenerate sets at one
q-point with `SymmetryAdaptedModes` and the degenerate sets at two q-points with
`get_degenerate_ids_by_symmetry`.

```python
import phonopy
from phonopy.phonon.symmetry_adapted_modes import (
    SymmetryAdaptedModes,
    get_degenerate_ids_by_symmetry,
)

ph = phonopy.load("phonopy_disp.yaml")
modes = SymmetryAdaptedModes(
    ph.dynamical_matrix, [0.1, 0.2, 0.5], ph.primitive_symmetry
)
print(modes.degenerate_sets)
ids = get_degenerate_ids_by_symmetry(
    ph.dynamical_matrix, [[0.1, 0.2, 0.5], [0.1, 0.2, 0]], ph.primitive_symmetry
)
print(ids)
```

The output is

```
[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
[[ 0  0  2  2  4  4  6  6  8  8 10 10]
 [ 0  1  2  3  4  5  6  7  8  9 10 11]]
```

At (0.1, 0.2, 0.5), the 12 bands form six pairs. For each band,
`get_degenerate_ids_by_symmetry` gives the smallest band index in the
degenerate set of the band. At (0.1, 0.2, 0), every band is a set of its own.
The reason for the difference is given in {ref}`symmodes_antiunitary`.

`SymmetryAdaptedModes` has these attributes and methods:

| Name                             | Content                                                                 |
| -------------------------------- | ----------------------------------------------------------------------- |
| `frequencies`                    | Frequencies of the bands in ascending order                             |
| `eigenvectors`                   | C-type eigenvectors; column {math}`i` is the eigenvector of band {math}`i` |
| `degenerate_sets`                | Band indices of each degenerate set                                     |
| `characters`                     | Characters of the unitary operations for each degenerate set            |
| `operations`                     | `LittleGroupOperation` of the little group, unitary ones first          |
| `get_representation_matrices(i)` | Matrices of the unitary operations for degenerate set {math}`i`         |

`SymmetryAdaptedModes` and `get_degenerate_ids_by_symmetry` take the option
`with_time_reversal`, which is `True` by default. With `False`, the antiunitary
operations ({ref}`symmodes_little_group_of_q`) are not used.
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
- {math}`\mathbf{r}(jl)=\mathbf{r}(l)+\mathbf{r}_{j0}` is the position of atom
  {math}`j` in unit cell {math}`l`. {math}`\mathbf{r}(l)` is the lattice point
  of cell {math}`l`, with {math}`\mathbf{r}(0)=0`, and {math}`\mathbf{r}_{j0}`
  is the position of the atom relative to the lattice point.
- {math}`L=(\mathbf{a}_1\ \mathbf{a}_2\ \mathbf{a}_3)` is the matrix whose
  columns are the basis vectors. In phonopy, `primitive.cell` stores the basis
  vectors as rows, so {math}`L` is `primitive.cell.T`.
- {math}`x_j` is the position of atom {math}`j` in crystallographic coordinates
  (a column vector), so that {math}`\mathbf{r}_{j0}=Lx_j`. It is row
  {math}`j` of `primitive.scaled_positions`. The module uses the symmetrized
  {math}`L` and {math}`x_j` of {ref}`symmodes_symmetrized_geometry` in place of
  the input ones.
- {math}`\tilde q` is the q-point in crystallographic coordinates of the
  reciprocal basis vectors (a column vector). It is the `qpoint` argument. The
  reciprocal basis vectors {math}`\mathbf{b}_k` satisfy
  {math}`\mathbf{a}_i\cdot\mathbf{b}_k=2\pi\delta_{ik}`, and
  {math}`\mathbf{q}\cdot\mathbf{r}_{j0}=2\pi\,\tilde q\cdot x_j`, where the dot
  between two crystallographic vectors is the sum of the products of their
  components, {math}`\tilde q\cdot x=\sum_i\tilde q_ix_i`.
- {math}`\mathbf{G}` is a reciprocal lattice vector. Its crystallographic
  coordinates {math}`\tilde G` are integers.
- {math}`\mathrm{S}=\{\mathrm{R}|\tau\}` is a space-group operation,
  {math}`\mathbf{r}\mapsto\mathrm{R}\mathbf{r}+\tau`, with the rotation
  {math}`\mathrm{R}` and the translation {math}`\tau` in Cartesian coordinates.
  spglib returns the integer matrix {math}`\tilde R` and the translation
  {math}`t` in crystallographic coordinates. They are related by
  {math}`\mathrm{R}=L\tilde RL^{-1}` and {math}`\tau=Lt`.
- The crystallographic coordinates of the rotated q-point
  {math}`\mathrm{R}\mathbf{q}` are not {math}`\tilde R\tilde q` but
  {math}`(\tilde R^{-1})^{\mathsf{T}}\tilde q`. The two differ because
  {math}`\tilde R` is not orthogonal in general, as for the six-fold rotation of
  a hexagonal lattice such as that of ZnO. To derive
  {math}`(\tilde R^{-1})^{\mathsf{T}}\tilde q`, let {math}`\tilde q'` be the
  coordinates of {math}`\mathrm{R}\mathbf{q}`. For {math}`\mathbf{r}=Lx`, the
  coordinates of {math}`\mathrm{R}\mathbf{r}` are {math}`\tilde Rx`.
  {math}`\mathrm{R}` is orthogonal, so a rotation does not change a scalar
  product,
  {math}`\mathrm{R}\mathbf{q}\cdot\mathrm{R}\mathbf{r}=\mathbf{q}\cdot\mathbf{r}`.
  In crystallographic coordinates, the equality is
  {math}`2\pi\,\tilde q'\cdot\tilde Rx=2\pi\,\tilde q\cdot x` for every
  {math}`x`. The left-hand side is
  {math}`2\pi\,(\tilde R^{\mathsf{T}}\tilde q')\cdot x`, so
  {math}`\tilde R^{\mathsf{T}}\tilde q'=\tilde q`, and
  {math}`\tilde q'=(\tilde R^{-1})^{\mathsf{T}}\tilde q`. The code stores
  q-points and positions as rows, so it computes
  {math}`(\tilde R^{-1})^{\mathsf{T}}\tilde q` as `qpoint @ inv(R)` and
  {math}`\tilde Rx` as `positions @ R.T`. In the code, {math}`L` is the
  symmetrized lattice of {ref}`symmodes_symmetrized_geometry`.
- {math}`I_3` is the {math}`3\times3` identity matrix and {math}`I_{3n_a}` the
  {math}`3n_a\times3n_a` identity matrix.
- {math}`\Delta(\mathbf{v})` is 1 when the vector {math}`\mathbf{v}` is a
  lattice vector and 0 otherwise.
- {math}`\sigma_{\mathrm{S}}(j')=j` is the atom to which {math}`\mathrm{S}` sends
  atom {math}`j'`, defined by
  {math}`\Delta(\mathbf{r}_{j0}-\mathrm{S}\mathbf{r}_{j'0})=1`.
- {math}`\Theta` is the complex-conjugation operator,
  {math}`\Theta\mathbf{e}=\mathbf{e}^*`. It is antilinear,
  {math}`\Theta(c\,\mathbf{e})=c^*\,\Theta\mathbf{e}` for a complex number
  {math}`c`, so it is not a matrix.

(symmodes_phase_convention)=
## Phase convention of the dynamical matrix

phonopy builds the dynamical matrix with a phase that contains the atomic
positions. This convention is called C-type:

```{math}
:label: symmodes_dc
D^{\mathrm{C}}_{\alpha\beta}(jj',\mathbf{q})=\frac{1}{\sqrt{m_jm_{j'}}}
\sum_{l'}\Phi_{\alpha\beta}(j0,j'l')
\exp\bigl(i\mathbf{q}\cdot[\mathbf{r}(j'l')-\mathbf{r}(j0)]\bigr),
```

where {math}`m_j` is the mass of atom {math}`j` and
{math}`\Phi_{\alpha\beta}(j0,j'l')` is the force constant between the
displacement along {math}`\alpha` of atom {math}`j` in cell 0 and the
displacement along {math}`\beta` of atom {math}`j'` in cell {math}`l'`.

The eigenvectors {math}`\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` of band
{math}`\nu` satisfy
{math}`D^{\mathrm{C}}(\mathbf{q})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\omega_\nu^2\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`,
and the displacement of atom {math}`j` in cell {math}`l` in the mode is
proportional to
{math}`m_j^{-1/2}\,e^{\mathrm{C}}_\alpha(j,\mathbf{q})\exp(i\mathbf{q}\cdot\mathbf{r}(jl))`.
`symmetry_adapted_modes.py` takes phonopy's `DynamicalMatrix` object, which
builds the C-type matrix, and returns C-type eigenvectors. Another common
convention, called D-type, is described in {ref}`symmodes_d_type`. The module
does not use it.

Replacing {math}`\mathbf{q}` by {math}`\mathbf{q}+\mathbf{G}` in the phase of
Eq. {eq}`symmodes_dc` multiplies each element by a factor,

```{math}
D^{\mathrm{C}}(jj',\mathbf{q}+\mathbf{G})
=e^{i\mathbf{G}\cdot(\mathbf{r}_{j'0}-\mathbf{r}_{j0})}\,
D^{\mathrm{C}}(jj',\mathbf{q}),
```

because {math}`e^{i\mathbf{G}\cdot\mathbf{r}(l')}=1`. The C-type matrix is
therefore not periodic in {math}`\mathbf{q}`. To write this relation as a
matrix product, let {math}`V(\mathbf{q})` be the {math}`3n_a\times3n_a` diagonal
matrix

```{math}
V(\mathbf{q})=\operatorname{diag}\bigl(
e^{i\mathbf{q}\cdot\mathbf{r}_{10}},e^{i\mathbf{q}\cdot\mathbf{r}_{10}},e^{i\mathbf{q}\cdot\mathbf{r}_{10}},
\ldots,
e^{i\mathbf{q}\cdot\mathbf{r}_{n_a0}},e^{i\mathbf{q}\cdot\mathbf{r}_{n_a0}},e^{i\mathbf{q}\cdot\mathbf{r}_{n_a0}}
\bigr),
\qquad
V_{j\alpha,j'\beta}(\mathbf{q})=e^{i\mathbf{q}\cdot\mathbf{r}_{j0}}\,\delta_{jj'}\delta_{\alpha\beta}.
```

Each atom {math}`j` has the same factor on its three Cartesian components.

One displacement pattern can be labelled with {math}`\mathbf{q}` or with
{math}`\mathbf{q}+\mathbf{G}`. The two labels give the same displacements when
{math}`e_\alpha(j,\mathbf{q})\exp(i\mathbf{q}\cdot\mathbf{r}(jl))
=e_\alpha(j,\mathbf{q}+\mathbf{G})\exp(i[\mathbf{q}+\mathbf{G}]\cdot\mathbf{r}(jl))`
for every atom and cell. With {math}`e^{i\mathbf{G}\cdot\mathbf{r}(l)}=1`, this
condition and the relation of the matrices above are

```{math}
:label: symmodes_ec_shift
\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})
=V(\mathbf{G})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q}+\mathbf{G}),
\qquad
D^{\mathrm{C}}(\mathbf{q})
=V(\mathbf{G})\,D^{\mathrm{C}}(\mathbf{q}+\mathbf{G})\,V^\dagger(\mathbf{G}).
```

The factor {math}`e^{i\mathbf{G}\cdot\mathbf{r}_{j0}}` differs from atom to atom,
so it is not an overall phase.

(symmodes_space_group_operation)=
## Action of a space-group operation

A space-group operation {math}`\mathrm{S}=\{\mathrm{R}|\tau\}` moves the atom at
{math}`\mathbf{r}` to {math}`\mathrm{S}\mathbf{r}` and rotates its displacement
by {math}`\mathrm{R}`. It sends a displacement field {math}`\mathbf{u}` to the
field {math}`\mathbf{u}'` with
{math}`\mathbf{u}'(\mathrm{S}\mathbf{r})=\mathrm{R}\,\mathbf{u}(\mathbf{r})`.
Let {math}`\mathrm{S}` send atom {math}`j'` in cell {math}`l'` to atom
{math}`j=\sigma_{\mathrm{S}}(j')` in cell {math}`l`, so that
{math}`\mathrm{S}\mathbf{r}(j'l')=\mathbf{r}(jl)`. The two atoms have the same
mass. For the mode with
{math}`\mathbf{u}(j'l')=m_{j'}^{-1/2}\,\mathbf{e}(j')\exp(i\mathbf{q}\cdot\mathbf{r}(j'l'))`,
where {math}`\mathbf{e}(j')` is the three-component part of
{math}`\mathbf{e}^{\mathrm{C}}(\mathbf{q})` for atom {math}`j'`,

```{math}
\mathbf{u}'(jl)=m_j^{-1/2}\,\mathrm{R}\,\mathbf{e}(j')
\exp\bigl(i\mathbf{q}\cdot\mathbf{r}(j'l')\bigr).
```

The phase is rewritten with the position of the image. Since
{math}`\mathbf{r}(j'l')=\mathrm{R}^{-1}(\mathbf{r}(jl)-\tau)` and
{math}`\mathrm{R}` is orthogonal,

```{math}
\mathbf{q}\cdot\mathbf{r}(j'l')
=\mathbf{q}\cdot\mathrm{R}^{-1}\bigl(\mathbf{r}(jl)-\tau\bigr)
=\mathrm{R}\mathbf{q}\cdot\mathbf{r}(jl)-\mathrm{R}\mathbf{q}\cdot\tau,
```

so

```{math}
\mathbf{u}'(jl)=m_j^{-1/2}\,
\bigl[\exp(-i\,\mathrm{R}\mathbf{q}\cdot\tau)\,\mathrm{R}\,\mathbf{e}(j')\bigr]
\exp\bigl(i\,\mathrm{R}\mathbf{q}\cdot\mathbf{r}(jl)\bigr).
```

This is a mode with the wave vector {math}`\mathrm{R}\mathbf{q}`. Its C-type
eigenvector has the part
{math}`\exp(-i\,\mathrm{R}\mathbf{q}\cdot\tau)\,\mathrm{R}\,\mathbf{e}(j')` on
atom {math}`j`, where {math}`j'=\sigma_{\mathrm{S}}^{-1}(j)`. The parts for all
atoms form a vector of {math}`3n_a` components, and this vector is the product
of the {math}`3n_a\times3n_a` matrix

```{math}
:label: symmodes_gamma
\Gamma^{\mathrm{C},\mathbf{q}}_{j\alpha,j'\beta}(\mathrm{S})
=\mathrm{R}_{\alpha\beta}\exp(-i\,\mathrm{R}\mathbf{q}\cdot\tau)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}\mathbf{r}_{j'0})
```

with {math}`\mathbf{e}^{\mathrm{C}}(\mathbf{q})`. For each atom {math}`j`, the
factor {math}`\Delta` is 1 only for {math}`j'=\sigma_{\mathrm{S}}^{-1}(j)`, so
the product picks the three components of {math}`\mathbf{e}(j')` and rotates
them by {math}`\mathrm{R}`. Written with this matrix, the displacement field
made by {math}`\mathrm{S}` is

```{math}
u'_\alpha(jl)=m_j^{-1/2}\sum_{j'\beta}
\Gamma^{\mathrm{C},\mathbf{q}}_{j\alpha,j'\beta}(\mathrm{S})\,e_\beta(j')
\exp\bigl(i\,\mathrm{R}\mathbf{q}\cdot\mathbf{r}(jl)\bigr).
```

The operation {math}`\mathrm{S}` therefore sends the mode with the wave vector
{math}`\mathbf{q}` and the C-type eigenvector
{math}`\mathbf{e}^{\mathrm{C}}(\mathbf{q})` to the mode with the wave vector
{math}`\mathrm{R}\mathbf{q}` and the C-type eigenvector
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\,\mathbf{e}^{\mathrm{C}}(\mathbf{q})`.

{math}`\mathrm{S}` sends every atom to the position of an atom of the same
species, so the crystal after the operation cannot be distinguished from the
crystal before it. A displacement field {math}`\mathbf{u}` and the field
{math}`\mathbf{u}'` made from it by {math}`\mathrm{S}` therefore have the same
potential energy. In the harmonic approximation, the potential energy of
{math}`\mathbf{u}` is

```{math}
E[\mathbf{u}]=\frac{1}{2}\sum_{jl,kl''}\sum_{\alpha\beta}
\Phi_{\alpha\beta}(jl,kl'')\,u_\alpha(jl)\,u_\beta(kl'').
```

Let {math}`\mathrm{S}` send atom {math}`j'` in cell {math}`l_a` to atom
{math}`j` in cell {math}`l`, and atom {math}`k'` in cell {math}`l_b` to atom
{math}`k` in cell {math}`l''`. Then
{math}`\mathbf{u}'(jl)=\mathrm{R}\,\mathbf{u}(j'l_a)` and
{math}`\mathbf{u}'(kl'')=\mathrm{R}\,\mathbf{u}(k'l_b)`. Every pair of atoms is
the image of exactly one pair, so the sum in {math}`E[\mathbf{u}']` can be
written as a sum over the pairs before the operation:

```{math}
E[\mathbf{u}']=\frac{1}{2}\sum_{j'l_a,k'l_b}\sum_{\gamma\delta}
\Bigl[\sum_{\alpha\beta}\mathrm{R}_{\alpha\gamma}\mathrm{R}_{\beta\delta}\,
\Phi_{\alpha\beta}(jl,kl'')\Bigr]\,u_\gamma(j'l_a)\,u_\delta(k'l_b).
```

{math}`E[\mathbf{u}']=E[\mathbf{u}]` for every {math}`\mathbf{u}`, so the
bracket is equal to {math}`\Phi_{\gamma\delta}(j'l_a,k'l_b)`. With the
{math}`3\times3` matrices {math}`\Phi(jl,kl'')` and
{math}`\Phi(j'l_a,k'l_b)`, this is
{math}`\mathrm{R}^{\mathsf{T}}\,\Phi(jl,kl'')\,\mathrm{R}=\Phi(j'l_a,k'l_b)`.
Since {math}`\mathrm{R}` is orthogonal,
{math}`\mathrm{R}^{\mathsf{T}}=\mathrm{R}^{-1}`, and

```{math}
:label: symmodes_fc_rotation
\Phi_{\alpha\beta}(jl,kl'')
=\sum_{\gamma\delta}\mathrm{R}_{\alpha\gamma}\mathrm{R}_{\beta\delta}\,
\Phi_{\gamma\delta}(j'l_a,k'l_b),
\qquad
\Phi(jl,kl'')=\mathrm{R}\,\Phi(j'l_a,k'l_b)\,\mathrm{R}^{\mathsf{T}}.
```

The force constant between the images of two atoms is the force constant
between the two atoms with both Cartesian indices rotated by
{math}`\mathrm{R}`.

In {math}`D^{\mathrm{C}}_{\alpha\beta}(jk,\mathrm{R}\mathbf{q})` of
Eq. {eq}`symmodes_dc`, the force constants are {math}`\Phi(j0,kl'')`. Apply
Eq. {eq}`symmodes_fc_rotation` with {math}`l=0`, where
{math}`j'=\sigma_{\mathrm{S}}^{-1}(j)` and
{math}`k'=\sigma_{\mathrm{S}}^{-1}(k)`, and {math}`l_a` and {math}`l_b` are
the cells of the two atoms before the operation. The translation
{math}`\tau` cancels in the difference of the two positions, and the phase
becomes

```{math}
\mathrm{R}\mathbf{q}\cdot\bigl[\mathbf{r}(kl'')-\mathbf{r}(j0)\bigr]
=\mathrm{R}\mathbf{q}\cdot\mathrm{R}\bigl[\mathbf{r}(k'l_b)-\mathbf{r}(j'l_a)\bigr]
=\mathbf{q}\cdot\bigl[\mathbf{r}(k'l_b)-\mathbf{r}(j'l_a)\bigr],
```

The sum over {math}`l''` is a sum over {math}`l_b`, and by the
lattice periodicity of the force constants, {math}`l_a` can be moved to cell 0.
Therefore

```{math}
D^{\mathrm{C}}(jk,\mathrm{R}\mathbf{q})
=\mathrm{R}\,D^{\mathrm{C}}(j'k',\mathbf{q})\,\mathrm{R}^{\mathsf{T}},
\qquad
D^{\mathrm{C}}(\mathrm{R}\mathbf{q})
=\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\,D^{\mathrm{C}}(\mathbf{q})\,
\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})^\dagger.
```

The overall phase {math}`\exp(-i\,\mathrm{R}\mathbf{q}\cdot\tau)` cancels in the
matrix relation, but it is part of the eigenvector.

The vector
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
is an eigenvector of {math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})` with the same
eigenvalue {math}`\omega_\nu^2`. A diagonalization of
{math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})` also returns eigenvectors with
this eigenvalue, but they are not always equal to
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`,
because the eigenvalue equation of {math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})`
does not determine its eigenvectors uniquely.

- When no other band has the eigenvalue {math}`\omega_\nu^2`, the eigenvector
  is determined up to a factor {math}`e^{i\phi}` common to all its components.
  {math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
  is then {math}`e^{i\phi}` times the eigenvector that the diagonalization
  returns.
- When {math}`d` bands have the eigenvalue {math}`\omega_\nu^2`, any
  orthonormal basis of the {math}`d`-dimensional space of their eigenvectors
  can be returned.
  {math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
  is then a linear combination
  {math}`\sum_{\nu'}\mathbf{e}^{\mathrm{C}}_{\nu'}(\mathrm{R}\mathbf{q})\,U_{\nu'\nu}`
  of the {math}`d` returned eigenvectors, where {math}`U` is a
  {math}`d\times d` unitary matrix and {math}`\nu'` runs over the {math}`d`
  bands.

In both cases,
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
is in the space of the eigenvectors with the eigenvalue {math}`\omega_\nu^2`,
and only the choice of the basis in that space differs.

(symmodes_time_reversal)=
## Time reversal

Taking the complex conjugate of Eq. {eq}`symmodes_dc` only reverses the sign of
{math}`\mathbf{q}` in its phase, because the force constants
{math}`\Phi_{\alpha\beta}(j0,j'l')` and the masses are real:

```{math}
:label: symmodes_dc_tr
D^{\mathrm{C}}(\mathbf{q})^*=D^{\mathrm{C}}(-\mathbf{q}).
```

The complex-conjugation operator {math}`\Theta` of {ref}`symmodes_notation`
acts on an eigenvector as

```{math}
:label: symmodes_theta
\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})^*.
```

Take the complex conjugate of the eigenvalue equation
{math}`D^{\mathrm{C}}(\mathbf{q})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\omega_\nu^2\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`.
The left-hand side becomes
{math}`D^{\mathrm{C}}(-\mathbf{q})\,\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
by Eq. {eq}`symmodes_dc_tr`, and the right-hand side becomes
{math}`\omega_\nu^2\,\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
because {math}`\omega_\nu^2` is real:

```{math}
:label: symmodes_theta_eigen
D^{\mathrm{C}}(-\mathbf{q})\,\bigl[\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})\bigr]
=\omega_\nu^2\,\bigl[\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})\bigr].
```

This is the eigenvalue equation of {math}`D^{\mathrm{C}}(-\mathbf{q})`. The
vector {math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` is its
eigenvector, and {math}`\omega_\nu^2` is its eigenvalue. {math}`\Theta`
therefore sends an eigenvector at {math}`\mathbf{q}` to an eigenvector at
{math}`-\mathbf{q}` with the same frequency.

The real displacement of atom {math}`j` in cell {math}`l` in mode {math}`\nu`
is proportional to

```{math}
\mathbf{u}_\nu(jl,t)=m_j^{-1/2}\Bigl[
\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})
\exp\bigl(i[\mathbf{q}\cdot\mathbf{r}(jl)-\omega_\nu t]\bigr)
+\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})^*
\exp\bigl(i[-\mathbf{q}\cdot\mathbf{r}(jl)+\omega_\nu t]\bigr)\Bigr],
```

where {math}`\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})` is the part of
{math}`\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` for atom {math}`j`. The second
term is the complex conjugate of the first, so the displacement is real.
Replacing {math}`t` by {math}`-t` runs this motion backward:

```{math}
\begin{aligned}
\mathbf{u}_\nu(jl,-t)
&=m_j^{-1/2}\Bigl[
\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})
\exp\bigl(i[\mathbf{q}\cdot\mathbf{r}(jl)+\omega_\nu t]\bigr)
+\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})^*
\exp\bigl(i[-\mathbf{q}\cdot\mathbf{r}(jl)-\omega_\nu t]\bigr)\Bigr]\\
&=m_j^{-1/2}\Bigl[
\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})^*
\exp\bigl(i[(-\mathbf{q})\cdot\mathbf{r}(jl)-\omega_\nu t]\bigr)
+\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})
\exp\bigl(i[-(-\mathbf{q})\cdot\mathbf{r}(jl)+\omega_\nu t]\bigr)\Bigr].
\end{aligned}
```

The second line has the same form as {math}`\mathbf{u}_\nu(jl,t)`, with
{math}`-\mathbf{q}` in place of {math}`\mathbf{q}` and
{math}`\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})^*` in place of
{math}`\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})`. By Eq. {eq}`symmodes_theta`,
{math}`\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})^*` is the part of
{math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` for atom {math}`j`. By
Eq. {eq}`symmodes_theta_eigen`,
{math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` is an eigenvector of
{math}`D^{\mathrm{C}}(-\mathbf{q})` with the eigenvalue {math}`\omega_\nu^2`.
The second line is therefore the displacement of a normal mode at
{math}`-\mathbf{q}` with the frequency {math}`\omega_\nu` and the eigenvector
{math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`. Running the motion of
mode {math}`\nu` at {math}`\mathbf{q}` backward in time gives the motion of
this mode at {math}`-\mathbf{q}`. For this reason {math}`\Theta` is called time
reversal.

Let {math}`\mathbf{u}[\mathbf{q},\mathbf{e}](jl,t)` denote
{math}`\mathbf{u}_\nu(jl,t)` written with the wave vector {math}`\mathbf{q}`
and the eigenvector {math}`\mathbf{e}`. The result of this section is

```{math}
\mathbf{u}\bigl[\mathbf{q},\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})\bigr](jl,-t)
=\mathbf{u}\bigl[-\mathbf{q},\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})\bigr](jl,t).
```

(symmodes_little_group_of_q)=
## Little group of q

In the usual definition, the little group of {math}`\mathbf{q}` is the set of
space-group operations {math}`\mathrm{S}` with
{math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}`. A crystal without magnetic
order is also unchanged by the time reversal {math}`\Theta` of
{ref}`symmodes_time_reversal`. Its symmetry group is the space group together
with the products of its operations with {math}`\Theta`, which is called a grey
group. This page uses the little group of {math}`\mathbf{q}` in the grey group.
Besides the operations of the usual definition, it contains the products
{math}`\mathrm{S}\Theta` that send an eigenvector at {math}`\mathbf{q}` to an
eigenvector at {math}`\mathbf{q}`.

For one rotation {math}`\mathrm{R}`, the space group has the operations
{math}`\{\mathrm{R}|\tau+\mathbf{r}(l)\}` for every lattice point
{math}`\mathbf{r}(l)`, so it has infinitely many operations. They differ from
{math}`\{\mathrm{R}|\tau\}` by a lattice translation, which moves every atom to
the same atom in another cell. A lattice translation by {math}`\mathbf{r}(l)`
multiplies a C-type eigenvector at {math}`\mathbf{q}` by the overall phase
{math}`\exp(-i\mathbf{q}\cdot\mathbf{r}(l))`. This is Eq. {eq}`symmodes_gamma`
of {ref}`symmodes_space_group_operation` with {math}`\mathrm{R}=I_3` and
{math}`\tau=\mathbf{r}(l)`. The operations with one rotation therefore act on
the eigenvectors in the same way up to an overall phase, and one of them is
enough. The module uses the one operation for each rotation that spglib returns
for the primitive cell. This page calls them the representative operations.

A space-group operation {math}`\mathrm{S}_{\mathbf{q}}=\{\mathrm{R}|\tau\}` with
{math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}` sends an eigenvector at
{math}`\mathbf{q}` to an eigenvector at {math}`\mathbf{q}+\mathbf{G}`.
Multiplied by {math}`V(\mathbf{G})`, it is an eigenvector at {math}`\mathbf{q}`
that gives the same displacements, by Eq. {eq}`symmodes_ec_shift`. By Eq.
{eq}`symmodes_theta_eigen`, {math}`\Theta` sends an eigenvector at
{math}`\mathbf{q}` to an eigenvector at {math}`-\mathbf{q}`. {math}`\Theta` alone
therefore belongs to the little group only when
{math}`-\mathbf{q}=\mathbf{q}+\mathbf{G}`, as at {math}`\Gamma`.

At the other q-points, a space-group operation
{math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` with
{math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}` is applied after
{math}`\Theta`. By {ref}`symmodes_space_group_operation`,
{math}`\mathrm{S}^\star` sends the eigenvector at {math}`-\mathbf{q}` to an
eigenvector at {math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}`. The
product {math}`\mathrm{S}^\star\Theta` therefore sends an eigenvector at
{math}`\mathbf{q}` to
an eigenvector at {math}`\mathbf{q}+\mathbf{G}`. Multiplied by
{math}`V(\mathbf{G})`, it is an eigenvector at {math}`\mathbf{q}`, by Eq.
{eq}`symmodes_ec_shift`.

With the representative operations, the little group used on this page
consists of the two sets

```{math}
:label: symmodes_little_group
\mathcal{G}_{\mathbf{q}}
=\{\mathrm{S}_{\mathbf{q}}\mid\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}\},
\qquad
\mathcal{A}_{\mathbf{q}}
=\{\mathrm{S}^\star\Theta\mid\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta}\},
```

where {math}`\mathrm{R}` is the rotation of {math}`\mathrm{S}_{\mathbf{q}}` or
{math}`\mathrm{S}^\star`, and {math}`\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}` and
{math}`\mathbf{G}_{\mathrm{S}^\star\Theta}` are reciprocal lattice vectors. On
the rest of this page, {math}`\mathrm{S}_{\mathbf{q}}` is an element of
{math}`\mathcal{G}_{\mathbf{q}}`, {math}`\mathrm{S}^\star\Theta` is an element
of {math}`\mathcal{A}_{\mathbf{q}}`, and {math}`\mathrm{S}` without a mark is
any space-group operation. In crystallographic coordinates, the two
conditions are
{math}`(\tilde R^{-1})^{\mathsf{T}}\tilde q-\tilde q\in\mathbb{Z}^3` and
{math}`-(\tilde R^{-1})^{\mathsf{T}}\tilde q-\tilde q\in\mathbb{Z}^3`.
`get_little_group_operations` returns {math}`\mathcal{G}_{\mathbf{q}}` first
and then {math}`\mathcal{A}_{\mathbf{q}}`.

The elements of {math}`\mathcal{A}_{\mathbf{q}}` can make bands degenerate that
are not degenerate under {math}`\mathcal{G}_{\mathbf{q}}` alone, such as the
pairs of bands of ZnO at (0.1, 0.2, 0.5). For the case in which
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity,
{ref}`symmodes_antiunitary` derives that the square of the element of
{math}`\mathcal{A}_{\mathbf{q}}` decides whether it makes bands degenerate.
With `with_time_reversal=False`, the module uses
{math}`\mathcal{G}_{\mathbf{q}}` only.

The rotations of the operations in {math}`\mathcal{G}_{\mathbf{q}}`,
{math}`\{\mathrm{R}\mid\{\mathrm{R}|\tau\}\in\mathcal{G}_{\mathbf{q}}\}`, form a
point group, the little co-group of {math}`\mathbf{q}`.
{math}`\mathcal{G}_{\mathbf{q}}` has one operation per rotation, so
{math}`|\mathcal{G}_{\mathbf{q}}|` is the order of this point group. At most
q-points, no rotation other than the identity sends {math}`\mathbf{q}` to
{math}`\mathbf{q}+\mathbf{G}`, and
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity. (0.1, 0.2, 0) of ZnO in
`example/ZnO` is an example.

{math}`|\mathcal{A}_{\mathbf{q}}|` is either zero or
{math}`|\mathcal{G}_{\mathbf{q}}|`. Fix one {math}`\mathrm{S}^\star\Theta` in
{math}`\mathcal{A}_{\mathbf{q}}`. For every
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the product
{math}`\mathrm{S}^\star\mathrm{S}_{\mathbf{q}}` also sends {math}`\mathbf{q}` to
{math}`-\mathbf{q}` up to a reciprocal lattice vector, so
{math}`\mathrm{S}^\star\mathrm{S}_{\mathbf{q}}\Theta` is in {math}`\mathcal{A}_{\mathbf{q}}` up
to a lattice translation. Conversely, for any
{math}`\mathrm{S}^{\star\prime}\Theta\in\mathcal{A}_{\mathbf{q}}`, the product
{math}`(\mathrm{S}^\star)^{-1}\mathrm{S}^{\star\prime}` sends {math}`\mathbf{q}` to
{math}`\mathbf{q}` up to a reciprocal lattice vector and is therefore in
{math}`\mathcal{G}_{\mathbf{q}}` up to a lattice translation. Therefore

```{math}
\mathcal{A}_{\mathbf{q}}
=\{\mathrm{S}^\star\mathrm{S}_{\mathbf{q}}\Theta\mid\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}\},
```

where each {math}`\mathrm{S}^\star\mathrm{S}_{\mathbf{q}}` stands for the representative
operation with the same rotation. When no such {math}`\mathrm{S}^\star` exists,
{math}`\mathcal{A}_{\mathbf{q}}` is empty.

- In a crystal with inversion, the inversion is such an {math}`\mathrm{S}^\star`
  at every q-point, and {math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|`.
- At a q-point with {math}`-\mathbf{q}=\mathbf{q}+\mathbf{G}`, the identity is
  such an {math}`\mathrm{S}^\star`, and
  {math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|`. These are the
  q-points at which every component of {math}`\tilde q` is 0 or 1/2 up to an
  integer, such as {math}`\Gamma`.
- In a crystal without inversion, at a q-point where {math}`\mathbf{q}` and
  {math}`-\mathbf{q}` are not equivalent, {math}`\mathcal{A}_{\mathbf{q}}` is empty.

The table lists values from the structures in `test/phonon/test_symmetry_adapted_modes.py`.

| Space group | q-point                         | {math}`\|\mathcal{G}_{\mathbf{q}}\|` | {math}`\|\mathcal{A}_{\mathbf{q}}\|` |
| ----------- | ------------------------------- | -------------------------- | -------------------------- |
| P-43m       | {math}`\Gamma`                  | 24                         | 24                         |
| P-43m       | (0.1, 0.1, 0.1)                 | 6                          | 0                          |
| Pa-3        | {math}`\Gamma`                  | 24                         | 24                         |
| P-3m1       | (1/3, 1/3, 0)                   | 6                          | 6                          |
| P222_1      | (0.2, 0.3, 0.5)                 | 1                          | 1                          |
| P222_1      | (0.2, 0.3, 0.4)                 | 1                          | 0                          |

P-43m has no inversion, and along (0.1, 0.1, 0.1) the directions
{math}`[111]` and {math}`[\bar1\bar1\bar1]` are not equivalent under its point
group. At (0.2, 0.3, 0.5) of P222_1, {math}`\mathcal{G}_{\mathbf{q}}` has only
the identity, and the one element of {math}`\mathcal{A}_{\mathbf{q}}` makes
every band doubly degenerate. The reason is given in
{ref}`symmodes_antiunitary`.

(symmodes_representation_matrix)=
## Representation matrix

For {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the matrix
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S}_{\mathbf{q}})` of Eq. {eq}`symmodes_gamma`
sends an eigenvector at {math}`\mathbf{q}` to an eigenvector at
{math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}`. For
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, {math}`\Theta` sends an
eigenvector at {math}`\mathbf{q}` to an eigenvector at {math}`-\mathbf{q}` by
Eq. {eq}`symmodes_theta_eigen`, and
{math}`\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star)` sends it to an eigenvector
at {math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta}`.
Multiplied by {math}`V(\mathbf{G}_{\mathrm{S}_{\mathbf{q}}})` or
{math}`V(\mathbf{G}_{\mathrm{S}^\star\Theta})`, the result is an eigenvector at
{math}`\mathbf{q}`, by Eq. {eq}`symmodes_ec_shift`. The representation
matrices used in the module are therefore

```{math}
:label: symmodes_t
T(\mathrm{S}_{\mathbf{q}})=V(\mathbf{G}_{\mathrm{S}_{\mathbf{q}}})\,\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S}_{\mathbf{q}}),
\qquad
T(\mathrm{S}^\star\Theta)=V(\mathbf{G}_{\mathrm{S}^\star\Theta})\,
\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star).
```

Both are unitary matrices. {math}`\mathrm{S}_{\mathbf{q}}` acts on an eigenvector at
{math}`\mathbf{q}` as {math}`T(\mathrm{S}_{\mathbf{q}})`, and {math}`\mathrm{S}^\star\Theta` acts
as the antiunitary operator {math}`T(\mathrm{S}^\star\Theta)\Theta`. An
operator {math}`O` that acts on eigenvectors acts on a matrix {math}`M` as
{math}`M\mapsto OMO^{-1}`. Since {math}`\Theta^2` is the identity,
{math}`\Theta^{-1}=\Theta`, and {math}`\Theta M\Theta^{-1}=\Theta M\Theta=M^*`,
because {math}`\Theta M\Theta\mathbf{v}=(M\mathbf{v}^*)^*=M^*\mathbf{v}`. The
actions on an eigenvector and on a matrix are

| Element                                           | Eigenvector                                                                              | Matrix                                                                                                             |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`      | {math}`\mathbf{e}\mapsto T(\mathrm{S}_{\mathbf{q}})\mathbf{e}`                                         | {math}`M\mapsto T(\mathrm{S}_{\mathbf{q}})MT(\mathrm{S}_{\mathbf{q}})^\dagger`                                                                |
| {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}` | {math}`\mathbf{e}\mapsto T(\mathrm{S}^\star\Theta)\Theta\mathbf{e}=T(\mathrm{S}^\star\Theta)\mathbf{e}^*` | {math}`M\mapsto T(\mathrm{S}^\star\Theta)\Theta M\Theta^{-1}T(\mathrm{S}^\star\Theta)^\dagger=T(\mathrm{S}^\star\Theta)M^*T(\mathrm{S}^\star\Theta)^\dagger` |

The dynamical matrix is unchanged by both:
{math}`D^{\mathrm{C}}(\mathbf{q})=T(\mathrm{S}_{\mathbf{q}})D^{\mathrm{C}}(\mathbf{q})T(\mathrm{S}_{\mathbf{q}})^\dagger`
and
{math}`D^{\mathrm{C}}(\mathbf{q})=T(\mathrm{S}^\star\Theta)D^{\mathrm{C}}(\mathbf{q})^*T(\mathrm{S}^\star\Theta)^\dagger`.

The matrices {math}`T` of the representative operations form a group only up to
phase factors. The product of two representative operations is a
representative operation times a lattice translation, and the lattice
translation contributes an overall phase. Therefore
{math}`T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)`, where
{math}`\mathrm{S}_3` is the representative operation with the rotation
{math}`\mathrm{R}_1\mathrm{R}_2` and {math}`|c|=1`. At (0, 0, 1/2) of ZnO in
`example/ZnO`, {math}`c` is {math}`+1` for some products and {math}`-1` for
others. The phases cancel in the actions on a matrix in the table above, so
they do not affect the group average of {ref}`symmodes_decomposition`.

The two matrices of Eq. {eq}`symmodes_t` have the same form, and the rest of
this section treats them together. For
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, let
{math}`\eta=+1` and let {math}`\mathrm{S}`, {math}`T` and {math}`\mathbf{G}`
stand for {math}`\mathrm{S}_{\mathbf{q}}`, {math}`T(\mathrm{S}_{\mathbf{q}})`
and {math}`\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}`. For
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, let {math}`\eta=-1`
and let them stand for {math}`\mathrm{S}^\star`,
{math}`T(\mathrm{S}^\star\Theta)` and {math}`\mathbf{G}_{\mathrm{S}^\star\Theta}`.
The matrix elements of {math}`T` are

```{math}
T_{j\alpha,j'\beta}=\mathrm{R}_{\alpha\beta}\,
\exp\bigl(i\,[\mathbf{G}\cdot\mathbf{r}_{j0}-\mathbf{q}'\cdot\tau]\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}\mathbf{r}_{j'0}),
\qquad \mathbf{q}'=\mathrm{R}(\eta\mathbf{q})=\mathbf{q}+\mathbf{G}.
```

In crystallographic coordinates, {math}`\tilde q'=\eta\,(\tilde R^{-1})^{\mathsf{T}}\tilde q`,
and the phase of the element that sends atom {math}`j'` to atom
{math}`j=\sigma_{\mathrm{S}}(j')` is

```{math}
:label: symmodes_phase
\exp\bigl(2\pi i\,[(\tilde q'-\tilde q)\cdot x_j-\tilde q'\cdot t]\bigr).
```

This is `LittleGroupOperation.phases[j']`.

The same phase can be written without {math}`\tau`. Let
{math}`\mathrm{S}\mathbf{r}_{j'0}=\mathbf{r}_{j0}+\mathbf{r}(l)`, where
{math}`\mathbf{r}(l)` is the lattice point that takes the image back into the
unit cell. Three steps rewrite the exponent. First,
{math}`\mathbf{r}_{j0}=\mathrm{R}\mathbf{r}_{j'0}+\tau-\mathbf{r}(l)`, and
{math}`\mathbf{G}\cdot\mathbf{r}(l)` is a multiple of {math}`2\pi`, so

```{math}
\mathbf{G}\cdot\mathbf{r}_{j0}-\mathbf{q}'\cdot\tau
\equiv\mathbf{G}\cdot\mathrm{R}\mathbf{r}_{j'0}
+\mathbf{G}\cdot\tau-\mathbf{q}'\cdot\tau
\pmod{2\pi}.
```

Second, {math}`\mathbf{G}=\mathbf{q}'-\mathbf{q}`, so the right-hand
side is
{math}`\mathbf{q}'\cdot\mathrm{R}\mathbf{r}_{j'0}-\mathbf{q}\cdot\mathrm{R}\mathbf{r}_{j'0}-\mathbf{q}\cdot\tau`.
Third, {math}`\mathrm{R}` is orthogonal, so
{math}`\mathbf{q}'\cdot\mathrm{R}\mathbf{r}_{j'0}=\mathrm{R}(\eta\mathbf{q})\cdot\mathrm{R}\mathbf{r}_{j'0}=\eta\,\mathbf{q}\cdot\mathbf{r}_{j'0}`.
Together,

```{math}
T_{j\alpha,j'\beta}=\mathrm{R}_{\alpha\beta}\,
\exp\bigl(-i\,\mathbf{q}\cdot(\mathrm{S}\mathbf{r}_{j'0}-\eta\,\mathbf{r}_{j'0})\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}\mathbf{r}_{j'0}).
```

For {math}`\mathrm{S}=\mathrm{S}_{\mathbf{q}}`,
{math}`\mathrm{S}\mathbf{r}_{j'0}-\mathbf{r}_{j'0}` is
the whole vector by which {math}`\mathrm{S}` moves atom {math}`j'`, including the
lattice vector.

`LittleGroupOperation` stores {math}`T` without building the dense matrix.

| Field                | Content                                                         |
| -------------------- | --------------------------------------------------------------- |
| `permutation[j']`    | {math}`\sigma_{\mathrm{S}}(j')`                                    |
| `phases[j']`         | Eq. {eq}`symmodes_phase`                                         |
| `rotation_cartesian` | {math}`\mathrm{R}`                                              |
| `rotation`           | {math}`\tilde R`                                                |
| `translation`        | {math}`t`                                                       |
| `is_antiunitary`     | `True` for {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`  |

(symmodes_symmetrized_geometry)=
## Symmetrized geometry

The relation {math}`T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)` and the
orthogonality of {math}`\mathrm{R}` hold only for a lattice and positions with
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
## Decomposition into degenerate sets

`SymmetryAdaptedModes` finds the degenerate sets from the representation, then
diagonalizes the dynamical matrix inside each of them. The size of a degenerate
set is the dimension of a subspace, so no frequency tolerance enters.

The operations of {math}`\mathcal{G}_{\mathbf{q}}` are unitary and those of
{math}`\mathcal{A}_{\mathbf{q}}` are antiunitary. Each formula below has a part
for {math}`\mathcal{G}_{\mathbf{q}}` and a part for
{math}`\mathcal{A}_{\mathbf{q}}`, and the part for
{math}`\mathcal{A}_{\mathbf{q}}` drops out when {math}`\mathcal{A}_{\mathbf{q}}`
is empty. The paragraphs that begin with "When {math}`\mathcal{A}_{\mathbf{q}}`
is not empty" explain what the parts for {math}`\mathcal{A}_{\mathbf{q}}` add.
On a first reading, they can be skipped, together with
{ref}`symmodes_antiunitary`, {ref}`symmodes_corepresentations` and
{ref}`symmodes_literature`.

The group average of a {math}`3n_a\times3n_a` matrix {math}`M` is

```{math}
\langle M\rangle=\frac{1}{|\mathcal{G}_{\mathbf{q}}|+|\mathcal{A}_{\mathbf{q}}|}
\Bigl(\sum_{\mathrm{S}_{\mathbf{q}}\in \mathcal{G}_{\mathbf{q}}}T(\mathrm{S}_{\mathbf{q}})\,M\,T(\mathrm{S}_{\mathbf{q}})^\dagger
+\sum_{\mathrm{S}^\star\Theta\in \mathcal{A}_{\mathbf{q}}}T(\mathrm{S}^\star\Theta)\,M^*\,T(\mathrm{S}^\star\Theta)^\dagger\Bigr).
```

For a Hermitian {math}`M`, every term is Hermitian.

Since {math}`|\mathcal{A}_{\mathbf{q}}|` is either {math}`|\mathcal{G}_{\mathbf{q}}|` or zero (see
{ref}`symmodes_little_group_of_q`), the denominator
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
with {math}`|c|^2=1`, where {math}`\mathrm{S}'_{\mathbf{q}}\mathrm{S}_{\mathbf{q}}` stands for the
representative operation with the rotation {math}`\mathrm{R}'\mathrm{R}`. The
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
{math}`\mathcal{A}_{\mathbf{q}}` act as in the table of
{ref}`symmodes_representation_matrix`. Unlike the projections onto other
irreducible representations, it needs no character table, and it can include
{math}`\mathcal{A}_{\mathbf{q}}`.

The steps below find subspaces that are invariant and irreducible. A subspace
is invariant when {math}`T(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)\Theta` map it into itself, and irreducible
when no smaller nonzero subspace is invariant. An invariant subspace of
dimension {math}`d`, irreducible or not, with an orthonormal basis {math}`V`
({math}`3n_a\times d`) carries a representation with the {math}`d\times d`
matrices

```{math}
\Gamma_V(\mathrm{S}_{\mathbf{q}})=V^\dagger T(\mathrm{S}_{\mathbf{q}})V,
\qquad
\Gamma_V(\mathrm{S}^\star\Theta)=V^\dagger T(\mathrm{S}^\star\Theta)V^*,
```

so that
{math}`T(\mathrm{S}_{\mathbf{q}})V=V\Gamma_V(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)\Theta V=V\Gamma_V(\mathrm{S}^\star\Theta)`.

### Steps

1. A complex matrix {math}`Y` with Gaussian random elements is drawn with a
   fixed seed, and {math}`X=\langle(Y+Y^\dagger)/2\rangle` is formed. The
   dynamical matrix is averaged in the same way,
   {math}`D_{\mathrm{sym}}=\langle D^{\mathrm{C}}(\mathbf{q})\rangle`.
2. {math}`X` is diagonalized. Eigenvalues that differ by less than a relative
   tolerance are grouped, and each group of eigenvectors spans one subspace
   {math}`U_k` ({math}`3n_a\times d_k`). {math}`X` commutes with the operations,
   so each subspace is invariant under them. For a random {math}`Y`, each
   subspace is irreducible ({ref}`symmodes_why_irreducible`).
3. The character of subspace {math}`k` is computed for
   {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`,
   {math}`\chi_k(\mathrm{S}_{\mathbf{q}})=\operatorname{Tr}\Gamma_{U_k}(\mathrm{S}_{\mathbf{q}})`.
   Subspaces with the same dimension and the same characters to a tolerance
   are collected into one type {math}`\mu`, which has {math}`m_\mu` subspaces
   of dimension {math}`d_\mu`. The characters are those of the representative
   operations that spglib returns.
4. For each type {math}`\mu`, the {math}`m_\mu` subspaces are joined into
   {math}`B_\mu=(U_{k_1},\ldots,U_{k_{m_\mu}})` ({math}`3n_a\times m_\mu d_\mu`).
   By Schur's lemma ({ref}`symmodes_why_irreducible`), {math}`D_{\mathrm{sym}}`
   has no matrix elements between different types. With the unitary matrix
   {math}`B=(B_{\mu_1},B_{\mu_2},\ldots)`, it is therefore block diagonal:

   ```{math}
   B^\dagger D_{\mathrm{sym}}B=\bigoplus_\mu B_\mu^\dagger D_{\mathrm{sym}}B_\mu.
   ```

   Each block is diagonalized:

   ```{math}
   B_\mu^\dagger D_{\mathrm{sym}}B_\mu\,Z=Z\Lambda,\qquad
   \Lambda=\operatorname{diag}(\lambda_0I_{d_\mu},\ldots,\lambda_{m_\mu-1}I_{d_\mu}),\qquad
   B_\mu Z=(E_0,\ldots,E_{m_\mu-1}),
   ```

   where {math}`Z` is unitary and the eigenvalues are in ascending order.
   Because the block is closed, the columns of {math}`B_\mu Z` are
   eigenvectors of {math}`D_{\mathrm{sym}}`, and each {math}`E_c`
   ({math}`3n_a\times d_\mu`) is one degenerate set with the eigenvalue
   {math}`\lambda_c`. {math}`\Lambda` has this form by Schur's lemma. In the
   computation, the {math}`d_\mu` values of a run differ slightly, and
   {math}`\lambda_c` is their mean.

   The subspaces of one type are joined because, when {math}`\mu` appears more
   than once, those from {math}`X` are one random choice of the irreducible
   components. The eigenvectors of the dynamical matrix are mixtures of them,
   such as the acoustic and optical modes of NaCl at {math}`\Gamma`.
5. The sets of one type are made to transform by the same matrices.
   {math}`E_0` is kept, and each {math}`E_c` with {math}`c\ge1` is replaced by
   {math}`E_cQ`, where the unitary {math}`d_\mu\times d_\mu` matrix {math}`Q`
   satisfies

   ```{math}
   Q^\dagger\Gamma_{E_c}(\mathrm{S}_{\mathbf{q}})\,Q=\Gamma_{E_0}(\mathrm{S}_{\mathbf{q}}),
   \qquad
   Q^\dagger\Gamma_{E_c}(\mathrm{S}^\star\Theta)\,Q^*=\Gamma_{E_0}(\mathrm{S}^\star\Theta).
   ```

   {math}`E_cQ` spans the same space as {math}`E_c`, so its columns are still
   eigenvectors with the same eigenvalue. {math}`Q` is found as in
   {ref}`symmodes_aligning_sets`.
6. The sets of all types are sorted by eigenvalue, and the frequencies are
   {math}`\operatorname{sgn}(\omega^2)\sqrt{|\omega^2|}` times the unit
   conversion factor.

Two irreducible subspaces {math}`V_1` and {math}`V_2` have the same type when a
unitary matrix {math}`Q` gives
{math}`Q^\dagger\Gamma_{V_1}(\mathrm{S}_{\mathbf{q}})Q=\Gamma_{V_2}(\mathrm{S}_{\mathbf{q}})`
for all {math}`\mathrm{S}_{\mathbf{q}}`. Step 3 tells the types apart by the
dimension and the characters, which is enough because equivalent
representations have the same characters and inequivalent irreducible ones do
not.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty, the same type also requires
{math}`Q^\dagger\Gamma_{V_1}(\mathrm{S}^\star\Theta)Q^*=\Gamma_{V_2}(\mathrm{S}^\star\Theta)`
for all {math}`\mathrm{S}^\star\Theta`, and an irreducible subspace can carry
two irreducible representations of {math}`\mathcal{G}_{\mathbf{q}}`
({ref}`symmodes_corepresentations`). The dimension and the characters for
{math}`\mathcal{G}_{\mathbf{q}}` are still enough to tell the types apart. No
character is computed for
{math}`\mathrm{S}^\star\Theta`. Its matrix
{math}`\Gamma_{U_k}(\mathrm{S}^\star\Theta)` changes to
{math}`W^\dagger\Gamma_{U_k}(\mathrm{S}^\star\Theta)W^*` under
{math}`U_k\to U_kW`, so for {math}`d_k=1` and {math}`W=e^{i\phi}` its trace is
multiplied by {math}`e^{-2i\phi}` and is not a property of the subspace.
Tables of irreducible representations also give characters for
{math}`\mathcal{G}_{\mathbf{q}}` only.

When two sets of one type with {math}`d_\mu\ge2` have the same eigenvalue to
round-off, the eigensolver in step 4 returns an arbitrary orthonormal basis of
the {math}`2d_\mu`-dimensional eigenspace. A run of {math}`d_\mu` of these
vectors is then in general not an invariant subspace, and the module does not
detect this case.

(symmodes_why_irreducible)=
### Why the eigenspaces of X are irreducible

{math}`X` commutes with every operation, {math}`TXT^\dagger=X`. If
{math}`X\mathbf{u}=\lambda\mathbf{u}`, then
{math}`X(T\mathbf{u})=\lambda\,T\mathbf{u}`, so each eigenspace of {math}`X` is
closed under the operations.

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
makes {math}`X` a random matrix of this form, whose eigenvalues do not
coincide, so each eigenspace of {math}`X` is one irreducible component.

The dynamical matrix has the same form, but it is not random. Accidental
degeneracies make its eigenvalues coincide, and numerical noise in the force
constants splits eigenvalues that are equal by symmetry. The subspaces are
therefore taken from {math}`X`.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty, {math}`X` is also unchanged
by {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, and two
irreducible components of {math}`\mathcal{G}_{\mathbf{q}}` can share one
eigenspace, as in the second and third rows of the table in
{ref}`symmodes_corepresentations`. That each eigenspace is then irreducible, one
row of that table, is not proven here. It was checked for the structures in
`test/phonon/test_symmetry_adapted_modes.py`.

(symmodes_aligning_sets)=
### Aligning the sets of one type

At {math}`\Gamma` of NaCl, the three acoustic modes and the three optical modes
each form a degenerate set, and both sets carry {math}`T_{1u}`. Every
orthonormal basis of a degenerate set consists of eigenvectors, and the
eigensolver in step 4 returns one of them for each set. The matrices
{math}`\Gamma_{E_0}` and {math}`\Gamma_{E_1}` of the two sets are therefore
different, although the two representations are equivalent. Because they are equivalent, the basis of
the optical modes can be rotated within its set so that its matrices become
those of the acoustic modes, and the rotated basis still consists of
eigenvectors. This section shows how the rotation is found.

Let {math}`E_0` and {math}`E_c` be as in step 5. Multiplying the relations
required of {math}`Q` in step 5 by {math}`Q` from the left and by
{math}`\Gamma_{E_0}^\dagger` from the right gives

```{math}
\Gamma_{E_c}(\mathrm{S}_{\mathbf{q}})\,Q\,\Gamma_{E_0}(\mathrm{S}_{\mathbf{q}})^\dagger=Q,
\qquad
\Gamma_{E_c}(\mathrm{S}^\star\Theta)\,Q^*\,\Gamma_{E_0}(\mathrm{S}^\star\Theta)^\dagger=Q
```

for every {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}` and
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`. {math}`Q` is thus
left unchanged by every element of {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}` acting in this way, as
{math}`\langle M\rangle` is left unchanged by the operations, and it is found
in the same way, by an average over the group. For a {math}`d_\mu\times d_\mu`
matrix {math}`R`,

```{math}
J(R)=\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\Gamma_{E_c}(\mathrm{S}_{\mathbf{q}})\,R\,\Gamma_{E_0}(\mathrm{S}_{\mathbf{q}})^\dagger
+\sum_{\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}}
\Gamma_{E_c}(\mathrm{S}^\star\Theta)\,R^*\,\Gamma_{E_0}(\mathrm{S}^\star\Theta)^\dagger
```

satisfies these relations for any {math}`R`, by the same rearrangement of the
sums as for {math}`\langle M\rangle`. With the first sum only, Schur's lemma
makes {math}`J(R)` a multiple of a unitary matrix. That this also holds with
the second sum was checked for the structures in
`test/phonon/test_symmetry_adapted_modes.py` and is not proven here.

{math}`J(R)` can be zero, so {math}`R` is taken from a fixed set of matrices.
Let {math}`P^{(ab)}` be the real {math}`d_\mu\times d_\mu` matrix whose element
{math}`(a,b)` is one and whose other elements are zero. For {math}`d_\mu=2`,

```{math}
P^{(00)}=\begin{pmatrix}1&0\\0&0\end{pmatrix},\quad
P^{(01)}=\begin{pmatrix}0&1\\0&0\end{pmatrix},\quad
P^{(10)}=\begin{pmatrix}0&0\\1&0\end{pmatrix},\quad
P^{(11)}=\begin{pmatrix}0&0\\0&1\end{pmatrix}.
```

Let {math}`J_{\mathcal{G}}^{(ab)}` and {math}`J_{\mathcal{A}}^{(ab)}` be the
first and the second sum with {math}`R=P^{(ab)}`. Because of {math}`R^*`,
{math}`J(R)` is linear in {math}`R` over the real numbers only, so {math}`R`
runs over {math}`P^{(ab)}` and {math}`iP^{(ab)}`, for which

```{math}
J(P^{(ab)})=J_{\mathcal{G}}^{(ab)}+J_{\mathcal{A}}^{(ab)},
\qquad
J(iP^{(ab)})=i\bigl(J_{\mathcal{G}}^{(ab)}-J_{\mathcal{A}}^{(ab)}\bigr).
```

With {math}`P^{(ab)}` alone, {math}`J` is zero for every {math}`(a,b)` when
{math}`Q` is {math}`i` times a real matrix. When {math}`\mathcal{A}_{\mathbf{q}}`
is empty, {math}`J(R)` is linear over the complex numbers, and
{math}`P^{(ab)}` alone is used. Among these {math}`2d_\mu^2` matrices
({math}`d_\mu^2` when {math}`\mathcal{A}_{\mathbf{q}}` is empty), the one of
the largest norm is used. With the singular value decomposition
{math}`J=W\Sigma Z^\dagger`, the set is
rotated to {math}`E_cWZ^\dagger`, that is, {math}`Q=WZ^\dagger`. After the
rotation, the matrices {math}`\Gamma_{E_c}` and {math}`\Gamma_{E_0}` are equal
for every element of {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}`.

The second sum is included because the first sum alone leaves a phase
undetermined. With the first sum only, {math}`Q` is fixed up to a complex
factor {math}`\lambda`. A factor {math}`\lambda` leaves
{math}`\Gamma_{E_cQ}(\mathrm{S}_{\mathbf{q}})` unchanged and multiplies
{math}`\Gamma_{E_cQ}(\mathrm{S}^\star\Theta)` by {math}`\lambda^{*2}`, so the matrices
of {math}`\mathcal{A}_{\mathbf{q}}` can still differ by a phase between the two
sets.

The rotation changes only the basis within each set. The frequencies and the
degenerate sets therefore stay the same, and so do the characters, because
{math}`\operatorname{Tr}(Q^\dagger\Gamma_{E_c}(\mathrm{S}_{\mathbf{q}})Q)=\operatorname{Tr}\Gamma_{E_c}(\mathrm{S}_{\mathbf{q}})`.
What changes are the representation matrices: after the rotation,
`get_representation_matrices` returns the same matrices for all sets of one
type.

The common matrices {math}`\Gamma_{E_0}(\mathrm{S}_{\mathbf{q}})` are not a
standard form of the irreducible representation. They depend on {math}`X` and
on the basis that the eigensolver in step 4 returns for the first set, so they
cannot be compared with the matrices in a table or with the matrices at another
q-point. The only guarantee is that all sets of one type have the same matrices
{math}`\Gamma_{E_c}`.

(symmodes_antiunitary)=
## Degeneracy from the antiunitary operations

ZnO in `example/ZnO` has the space group P6_3mc. At
{math}`\tilde q=(0.1,0.2,0.5)`, its 12 bands form six pairs, and the two bands
of each pair have the same frequency. There, {math}`\mathcal{G}_{\mathbf{q}}`
has only the identity, which does not require these pairs. The pairs come from
the one element {math}`\mathrm{S}^\star\Theta` of {math}`\mathcal{A}_{\mathbf{q}}`,
where {math}`\mathrm{S}^\star` is the screw rotation about the c axis with
{math}`\tilde R=\operatorname{diag}(-1,-1,1)` and {math}`t=(0,0,\tfrac12)`. At
{math}`\tilde q=(0.1,0.2,0)`, {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}` are the same as at
{math}`\tilde q=(0.1,0.2,0.5)`, and each of the 12
bands is a set of its own. This section derives the condition that decides
between the two cases when {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity.

Let {math}`\mathcal{G}_{\mathbf{q}}` have only the identity and
{math}`\mathcal{A}_{\mathbf{q}}=\{\mathrm{S}^\star\Theta\}`. The operation
{math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` has the rotation {math}`\tilde R` and
the translation {math}`t` in crystallographic coordinates. Let
{math}`T=T(\mathrm{S}^\star\Theta)`. By the table in
{ref}`symmodes_representation_matrix`, {math}`\mathrm{S}^\star\Theta` sends an
eigenvector {math}`\mathbf{e}` at {math}`\mathbf{q}` to
{math}`T\Theta\mathbf{e}=T\mathbf{e}^*`. {math}`\Theta` keeps the frequency by
Eq. {eq}`symmodes_theta_eigen`, and so does {math}`\mathrm{S}^\star`, so
{math}`T\mathbf{e}^*` is an eigenvector at
{math}`\mathbf{q}` with the same frequency as {math}`\mathbf{e}`. If
{math}`T\mathbf{e}^*` is a multiple of {math}`\mathbf{e}`, the band of
{math}`\mathbf{e}` can be a set of its own. If it is not, the two vectors are
linearly independent, and the band of {math}`\mathbf{e}` has a second band with
the same frequency.

Applying {math}`\mathrm{S}^\star\Theta` twice gives

```{math}
(T\Theta)(T\Theta)\,\mathbf{e}=T\bigl(T\mathbf{e}^*\bigr)^*=TT^*\mathbf{e}.
```

{math}`(\mathrm{S}^\star\Theta)^2` therefore acts on the eigenvectors with the
unitary matrix {math}`TT^*`. Suppose that {math}`T\mathbf{e}^*=c\,\mathbf{e}` with a
complex number {math}`c`. Since {math}`T` is unitary, {math}`|c|=1`, and

```{math}
:label: symmodes_tt_multiple
TT^*\mathbf{e}=T\bigl(c\,\mathbf{e}\bigr)^*=c^*\,T\mathbf{e}^*=c^*c\,\mathbf{e}=\mathbf{e}.
```

If {math}`TT^*\mathbf{e}=-\mathbf{e}`, the vector {math}`T\mathbf{e}^*` is
therefore not a multiple of {math}`\mathbf{e}`. The square {math}`TT^*`
decides whether {math}`\mathrm{S}^\star\Theta` makes bands degenerate.

{math}`\Theta` commutes with {math}`\mathrm{S}^\star` and {math}`\Theta^2` is the
identity, so {math}`(\mathrm{S}^\star\Theta)^2=(\mathrm{S}^\star)^2`.
{math}`\mathrm{S}^\star` sends {math}`\mathbf{q}` to {math}`-\mathbf{q}` up to a
reciprocal lattice vector, so {math}`(\mathrm{S}^\star)^2` sends {math}`\mathbf{q}`
to {math}`\mathbf{q}` up to a reciprocal lattice vector.
{math}`(\mathrm{S}^\star)^2` is therefore in {math}`\mathcal{G}_{\mathbf{q}}` up to a
lattice translation. Since {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity, the rotation of {math}`(\mathrm{S}^\star)^2` is the identity,
{math}`\tilde R^2=I_3`, and {math}`(\mathrm{S}^\star)^2` is the pure translation by

```{math}
h=\tilde Rt+t
```

in crystallographic coordinates. In the primitive cell, a pure translation is a
lattice vector, so {math}`h` is an integer vector. A pure translation sends
each atom to the same atom in another cell, so
{math}`\sigma_{\mathrm{S}^\star}(\sigma_{\mathrm{S}^\star}(k))=k` for every atom {math}`k`. In
ZnO, {math}`h=(0,0,1)`.

The elements of {math}`T` are given by the second form of the phase in
{ref}`symmodes_representation_matrix`, written in crystallographic coordinates
with {math}`\eta=-1` for {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`.
The element that sends component {math}`\beta` of atom
{math}`j'` to component {math}`\alpha` of atom {math}`\sigma_{\mathrm{S}^\star}(j')`
is {math}`\mathrm{R}_{\alpha\beta}\varphi_{j'}`, with

```{math}
\varphi_{j'}=\exp\bigl(-2\pi i\,\tilde q\cdot(\tilde Rx_{j'}+t+x_{j'})\bigr).
```

In the product {math}`TT^*`, the matrix {math}`T^*` sends atom {math}`k` to
atom {math}`\sigma_{\mathrm{S}^\star}(k)`, and {math}`T` sends that atom to
{math}`\sigma_{\mathrm{S}^\star}(\sigma_{\mathrm{S}^\star}(k))=k`. The product is therefore
diagonal in the atoms. With {math}`\mathrm{R}^2=I_3`,

```{math}
(TT^*)_{j\alpha,k\gamma}
=\sum_\beta\mathrm{R}_{\alpha\beta}\mathrm{R}_{\beta\gamma}\,
\varphi_{\sigma_{\mathrm{S}^\star}(k)}\,\varphi_k^*\,\delta_{jk}
=\delta_{\alpha\gamma}\,\varphi_{\sigma_{\mathrm{S}^\star}(k)}\,\varphi_k^*\,\delta_{jk}.
```

To evaluate the product of the two phases,
{math}`\tilde Rx_{\sigma_{\mathrm{S}^\star}(k)}+t` is written in terms of
{math}`x_k`. Let {math}`\tilde Rx_k+t=x_{\sigma_{\mathrm{S}^\star}(k)}+n_k`, where the
integer vector {math}`n_k` takes the image back into the unit cell. Applying
{math}`\mathrm{S}^\star` once more gives

```{math}
\tilde Rx_{\sigma_{\mathrm{S}^\star}(k)}+t
=\tilde R\bigl(\tilde Rx_k+t-n_k\bigr)+t
=x_k+h-\tilde Rn_k.
```

Inserting the two images in the phases gives

```{math}
\begin{aligned}
\varphi_{\sigma_{\mathrm{S}^\star}(k)}\,\varphi_k^*
&=\exp\Bigl(-2\pi i\,\tilde q\cdot\bigl[
\bigl(x_k+h-\tilde Rn_k+x_{\sigma_{\mathrm{S}^\star}(k)}\bigr)
-\bigl(x_{\sigma_{\mathrm{S}^\star}(k)}+n_k+x_k\bigr)\bigr]\Bigr)\\
&=\exp\bigl(-2\pi i\,\tilde q\cdot h\bigr)\,
\exp\bigl(2\pi i\,\tilde q\cdot(\tilde R+I_3)\,n_k\bigr).
\end{aligned}
```

Since {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, the condition for
{math}`\mathcal{A}_{\mathbf{q}}` in Eq. {eq}`symmodes_little_group` gives
{math}`-(\tilde R^{-1})^{\mathsf{T}}\tilde q-\tilde q=\tilde G` with an integer
vector {math}`\tilde G`. Since {math}`\tilde R^2=I_3`,
{math}`\tilde R^{-1}=\tilde R`, and the condition is
{math}`(\tilde R^{\mathsf{T}}+I_3)\tilde q=-\tilde G`. In the second factor,

```{math}
\tilde q\cdot(\tilde R+I_3)\,n_k
=\bigl[(\tilde R^{\mathsf{T}}+I_3)\tilde q\bigr]\cdot n_k
=-\tilde G\cdot n_k,
```

and {math}`\tilde G\cdot n_k` is an integer, so the second factor is 1 for
every atom. Therefore

```{math}
:label: symmodes_tt_star
TT^*=\exp\bigl(-2\pi i\,\tilde q\cdot h\bigr)\,I_{3n_a}.
```

The factor in Eq. {eq}`symmodes_tt_star` is {math}`+1` or {math}`-1`. The
vector {math}`h` satisfies {math}`\tilde Rh=\tilde R^2t+\tilde Rt=h`, and
{math}`\tilde R^{\mathsf{T}}\tilde q=-\tilde q-\tilde G`, so

```{math}
\tilde q\cdot h=\tilde q\cdot\tilde Rh=(\tilde R^{\mathsf{T}}\tilde q)\cdot h
=(-\tilde q-\tilde G)\cdot h,
\qquad
2\,\tilde q\cdot h=-\tilde G\cdot h.
```

{math}`\tilde G\cdot h` is an integer, so {math}`\tilde q\cdot h` is an integer or a
half-integer. In ZnO, {math}`\tilde q\cdot h` is the third component of
{math}`\tilde q`. It is 1/2 at {math}`\tilde q=(0.1,0.2,0.5)` and 0 at
{math}`\tilde q=(0.1,0.2,0)`.

When {math}`\tilde q\cdot h` is a half-integer, {math}`TT^*=-I_{3n_a}`. By Eq.
{eq}`symmodes_tt_multiple`, {math}`T\mathbf{e}^*` is not a multiple of
{math}`\mathbf{e}` for any eigenvector {math}`\mathbf{e}`. The two vectors are
moreover orthogonal. Since {math}`T` is unitary,
{math}`T^*=-T^{-1}=-T^\dagger`. Taking the complex conjugate of this equation
gives {math}`T=-T^{\mathsf{T}}`, so {math}`T` is antisymmetric. The scalar
product of {math}`\mathbf{e}` and {math}`T\mathbf{e}^*` is

```{math}
\mathbf{e}^\dagger T\mathbf{e}^*=\sum_{ab}e_a^*\,T_{ab}\,e_b^*=0.
```

The sum is zero because {math}`T_{ab}=-T_{ba}`, so the terms with
{math}`(a,b)` and {math}`(b,a)` cancel. The two eigenvectors
{math}`\mathbf{e}` and {math}`T\mathbf{e}^*` are therefore orthogonal, and the
band of {math}`\mathbf{e}` has a second band with the same frequency.

The other eigenvectors with the same frequency form pairs in the same way. Let
{math}`\mathbf{v}` be an eigenvector with the same frequency that is
orthogonal to {math}`\mathbf{e}` and to {math}`T\mathbf{e}^*`. The vector
{math}`T\mathbf{v}^*` is also orthogonal to these two vectors,

```{math}
(T\mathbf{e}^*)^\dagger\,T\mathbf{v}^*
=\mathbf{e}^{\mathsf{T}}\,T^\dagger T\,\mathbf{v}^*
=(\mathbf{e}^\dagger\mathbf{v})^*=0,
\qquad
\mathbf{e}^\dagger T\mathbf{v}^*
=-\mathbf{v}^\dagger T\mathbf{e}^*
=-\bigl((T\mathbf{e}^*)^\dagger\mathbf{v}\bigr)^*=0.
```

The second equation uses {math}`T=-T^{\mathsf{T}}`. The pair
{math}`\mathbf{v}` and {math}`T\mathbf{v}^*` is therefore orthogonal to the
pair {math}`\mathbf{e}` and {math}`T\mathbf{e}^*`. Repeating the argument with
the eigenvectors orthogonal to both pairs divides all the eigenvectors of one
frequency into orthogonal pairs. Every degenerate set therefore has an even
number of bands. In ZnO at {math}`\tilde q=(0.1,0.2,0.5)`, the 12 bands form
six sets of two bands.

When {math}`\tilde q\cdot h` is an integer, {math}`TT^*=I_{3n_a}`, so
{math}`TT^*\mathbf{e}=\mathbf{e}` for every eigenvector. This is what Eq.
{eq}`symmodes_tt_multiple` requires of a band that is a set of its own, and
{math}`\mathrm{S}^\star\Theta` does not force a second band with the same
frequency. In ZnO at
{math}`\tilde q=(0.1,0.2,0)`, each band is a set of its own. In a crystal with
inversion, the inversion {math}`\{-I_3|t\}` is {math}`\mathrm{S}^\star` at every
q-point where {math}`\mathcal{G}_{\mathbf{q}}` has only the identity, and
{math}`h=-t+t=0`. At every such q-point of a crystal with inversion, every band
is therefore a set of its own.

`get_degenerate_ids_by_symmetry` uses this result. At a q-point where
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity, it takes every band as a set of
its own when {math}`\mathcal{A}_{\mathbf{q}}` is empty or {math}`\tilde q\cdot h` is an
integer, and it diagonalizes no matrix at that q-point. See
{ref}`symmodes_many_qpoints`. `SymmetryAdaptedModes` does not use the result.
It finds each pair as one eigenspace of {math}`X` with dimension two
({ref}`symmodes_why_irreducible`).

When {math}`\mathcal{G}_{\mathbf{q}}` has more operations than the identity, the
module does not analyze {math}`\mathcal{A}_{\mathbf{q}}` in this way.
{math}`X` is averaged over {math}`\mathcal{A}_{\mathbf{q}}` as well, and the
eigenspaces of {math}`X` give
the degenerate sets ({ref}`symmodes_why_irreducible`).

(symmodes_many_qpoints)=
## Degenerate sets on many q-points

`get_degenerate_ids_by_symmetry` gives the degenerate sets of the bands at many
q-points, such as the q-points of a mesh. For each band, it returns the
smallest band index in the degenerate set of the band. This is the same form as
the result of `get_degenerate_ids` in `phonopy.phonon.degeneracy`, which forms
the sets from the frequencies.

On a mesh, {math}`\mathcal{G}_{\mathbf{q}}` has only the identity at many q-points.
Where time reversal does not pair the bands at such a q-point, no matrix is
diagonalized there. The function finds the little group of every q-point by
Eq. {eq}`symmodes_little_group`, for all q-points at once. It then treats the
q-points in two groups.

1. At a q-point where {math}`\mathcal{G}_{\mathbf{q}}` has only the identity, and either
   {math}`\mathcal{A}_{\mathbf{q}}` is empty or {math}`\tilde q\cdot h` is an integer, every
   band is a set of its own ({ref}`symmodes_antiunitary`). The result there is
   {math}`0,1,\ldots,3n_a-1` whatever eigenvectors are given.
2. At the other q-points, steps 1 to 4 and step 6 of
   {ref}`symmodes_decomposition` are run, and the matrices of all these
   q-points are diagonalized together. Step 5 is not run. It rotates
   eigenvectors only inside a set, so it does not change the sets.

The band indices in the result refer to the eigenvectors given by the parameter
`eigenvectors`. Without them, the eigenvectors of
{math}`D^{\mathrm{C}}(\mathbf{q})` from the eigensolver are used, with the bands
in ascending order of frequency. These eigenvectors are in general not those of
`SymmetryAdaptedModes`, so each band is assigned to the sets of
`SymmetryAdaptedModes` by weights. Let {math}`\mathbf{f}_i` be the eigenvectors
of `SymmetryAdaptedModes` and {math}`\mathbf{e}_j` the given eigenvector of band
{math}`j`, normalized to one. The weight of band {math}`j` in set {math}`k` is

```{math}
w_{kj}=\sum_{i\in k}\bigl|\mathbf{f}_i^\dagger\mathbf{e}_j\bigr|^2,
```

and the weights of one band sum to one over the sets. Band {math}`j` is put in
set {math}`k` when {math}`w_{kj}>0.01`, and it is always put in the set of its
largest weight. Two bands put in one common set are in the same degenerate
set. Bands connected through other bands are also in the same degenerate set.
For example, when band 1 shares a set with band 2, and band 2 shares another
set with band 3, the three bands are in one degenerate set.

A band has a weight in two sets when the given eigenvectors mix the two sets.
This happens when the eigenvalues {math}`\omega^2` of the two sets agree to
round-off. The eigensolver can then return any mixture of the eigenvectors of
the two sets, and the result is coarser than the sets of `SymmetryAdaptedModes`.
The three acoustic modes at {math}`\Gamma` of ZnO at the top of this page are an
example, because their {math}`\omega^2` from the eigensolver are zero up to
numerical noise. `SymmetryAdaptedModes` finds a set of one band and a set of two
bands, and with the eigenvectors of the eigensolver the three bands form one
set.

The eigenvectors must be those at exactly the given q-points. An eigenvector
labelled {math}`\mathbf{q}+\mathbf{G}` differs from the one labelled
{math}`\mathbf{q}` by the factor {math}`V(\mathbf{G})` of Eq.
{eq}`symmodes_ec_shift`. This factor differs from atom to atom, so the weights
computed with such an eigenvector are wrong.

(symmodes_d_type)=
## Appendix: D-type dynamical matrix

Besides the C-type convention of {ref}`symmodes_phase_convention`, another
common convention puts only the lattice vectors in the phase. It is called
D-type:

```{math}
D^{\mathrm{D}}_{\alpha\beta}(jj',\mathbf{q})=\frac{1}{\sqrt{m_jm_{j'}}}
\sum_{l'}\Phi_{\alpha\beta}(j0,j'l')
\exp\bigl(i\mathbf{q}\cdot[\mathbf{r}(l')-\mathbf{r}(0)]\bigr).
```

phonopy uses it internally in `RandomDisplacements`. With {math}`V(\mathbf{q})`
of {ref}`symmodes_phase_convention`, the two types are related by

```{math}
D^{\mathrm{C}}(\mathbf{q})=V^\dagger(\mathbf{q})\,D^{\mathrm{D}}(\mathbf{q})\,V(\mathbf{q}),
\qquad
\mathbf{e}^{\mathrm{D}}_\nu(\mathbf{q})=V(\mathbf{q})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q}).
```

The D-type matrix is periodic in {math}`\mathbf{q}`,
{math}`D^{\mathrm{D}}(\mathbf{q}+\mathbf{G})=D^{\mathrm{D}}(\mathbf{q})`, because
{math}`e^{i\mathbf{G}\cdot\mathbf{r}(l')}=1`. Inserting the relation above on
both sides, with {math}`V(\mathbf{q}+\mathbf{G})=V(\mathbf{q})V(\mathbf{G})`,
gives Eq. {eq}`symmodes_ec_shift` again.

A D-type matrix is in general not left unchanged by the matrices {math}`T` of
{ref}`symmodes_representation_matrix` at a q-point other than {math}`\Gamma`.
`symmetry_adapted_modes.py` gives wrong results with a D-type matrix.

(symmodes_corepresentations)=
## Appendix: Representations with time reversal

This appendix states, without proof, the facts about the representations with
{math}`\mathcal{A}_{\mathbf{q}}` that step 3 of {ref}`symmodes_decomposition`
uses. They are treated in Chap. 7 of Bradley and Cracknell
({ref}`symmodes_literature`).

Fix one {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, and let a
subspace {math}`V` of dimension {math}`d` carry an irreducible representation
{math}`D` of {math}`\mathcal{G}_{\mathbf{q}}`. For
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the product
{math}`(\mathrm{S}^\star)^{-1}\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star` is in
{math}`\mathcal{G}_{\mathbf{q}}` up to a lattice translation. The image of
{math}`V` by {math}`T(\mathrm{S}^\star\Theta)\Theta` therefore carries the
representation

```{math}
\bar D(\mathrm{S}_{\mathbf{q}})
=D\bigl((\mathrm{S}^\star)^{-1}\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star\bigr)^*
```

up to phase factors, where the complex conjugate comes from {math}`\Theta`.
{math}`\bar D` is irreducible and has dimension {math}`d`. The smallest space
that contains {math}`V` and is closed under {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}` is one of three:

| {math}`\bar D` | Space | Restriction to {math}`\mathcal{G}_{\mathbf{q}}` | {math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert` |
| --- | --- | --- | --- |
| equivalent to {math}`D` | {math}`V` | {math}`D` | 1 |
| equivalent to {math}`D` | {math}`V\oplus T(\mathrm{S}^\star\Theta)\Theta V` | {math}`D\oplus D` | 4 |
| not equivalent to {math}`D` | {math}`V\oplus T(\mathrm{S}^\star\Theta)\Theta V` | {math}`D\oplus\bar D` | 2 |

When {math}`\bar D` is equivalent to {math}`D`, the test of Herring decides
between the first two rows. When {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity, the test is Eq. {eq}`symmodes_tt_star`. The last column follows from
the orthogonality of characters, and `test_sets_are_irreducible` checks it.

The restriction to {math}`\mathcal{G}_{\mathbf{q}}` determines the row and
{math}`D`. An irreducible restriction {math}`D` is the first row,
{math}`D\oplus D` is the second, and {math}`D\oplus D'` with {math}`D'` not
equivalent to {math}`D` is the third, with {math}`\bar D=D'`. In the third row,
starting from {math}`\bar D` gives the same space, because
{math}`(\mathrm{S}^\star\Theta)^2` is in {math}`\mathcal{G}_{\mathbf{q}}` up to
a lattice translation. The characters for {math}`\mathcal{G}_{\mathbf{q}}` and
the dimension therefore tell the types of step 3 apart.

(symmodes_literature)=
## Appendix: Relation to the literature

When {math}`\mathcal{G}_{\mathbf{q}}` has more operations than the identity, an
antiunitary operation, an element {math}`\mathrm{S}^\star\Theta` of
{math}`\mathcal{A}_{\mathbf{q}}`, acts on the degenerate sets of
{math}`\mathcal{G}_{\mathbf{q}}` in one of the three ways of the table in
{ref}`symmodes_corepresentations`. C. Herring, Phys. Rev. **52**, 361 (1937) gave a test that decides among
the three from the characters of the squares of the antiunitary operations.

A. A. Maradudin and S. H. Vosko, Rev. Mod. Phys. **40**, 1 (1968) wrote the
test for the dynamical matrix of a crystal, including the phase factors of
nonsymmorphic space groups. Their dynamical matrix, Eq. (2.15), has only the
lattice vectors in the phase, as the D-type matrix of {ref}`symmodes_d_type`
does. Their matrix
{math}`\Gamma(\mathbf{k};\{\mathrm{S}|\mathbf{v}(\mathrm{S})+\mathbf{x}(m)\})`
of Eq. (2.37), which corresponds to
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})` of Eq. {eq}`symmodes_gamma`,
therefore differs in the phase factor, which contains the positions of the
atoms. The multipliers and the squares of the elements of
{math}`\mathcal{A}_{\mathbf{q}}` used below
do not depend on this difference. Their symbols correspond to those of this
page as follows.

| Maradudin and Vosko                                          | This page                                                              |
| ------------------------------------------------------------ | ---------------------------------------------------------------------- |
| {math}`\mathbf{k}`                                           | {math}`\mathbf{q}`                                                     |
| {math}`K_0`, Eq. (3.33)                                      | {math}`\Theta`, Eq. {eq}`symmodes_theta`                               |
| {math}`K_0D(\mathbf{k})K_0=D(-\mathbf{k})`, Eqs. (3.34), (3.35) | Eq. {eq}`symmodes_dc_tr`                                            |
| {math}`G_{\mathbf{k}}`                                       | {math}`\mathcal{G}_{\mathbf{q}}`                                                 |
| {math}`G_{\mathbf{k};-\mathbf{k}}`                           | {math}`\mathcal{G}_{\mathbf{q}}` together with {math}`\mathcal{A}_{\mathbf{q}}`            |
| {math}`T(\mathbf{k};\mathrm{R})`, Eq. (3.17)                 | {math}`T(\mathrm{S}_{\mathbf{q}})`, {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`    |
| {math}`T(\mathbf{k};\mathrm{A})`, Eq. (3.40)                 | {math}`T(\mathrm{S}^\star\Theta)\Theta`, {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}` |
| multiplier {math}`\phi`, Eqs. (3.45)–(3.47)                  | {math}`c` in {math}`T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)` |
| {math}`\tilde{\mathbf{e}}=T(\mathbf{k};\mathrm{A}_0)\mathbf{e}`, Eq. (5.8) | {math}`T\Theta\mathbf{e}=T\mathbf{e}^*` in {ref}`symmodes_antiunitary` |

They divide the representations of {math}`G_{\mathbf{k}}` into three types.
The first, second and third types are the rows of the table in
{ref}`symmodes_corepresentations`, in this order.
Their test, Eq. (5.60), sums over {math}`G_{\mathbf{k}}`, and its alternative
form, Eq. (5.61), sums over the antiunitary operations, which correspond to
{math}`\mathcal{A}_{\mathbf{q}}`. The sum is
{math}`|G_{\mathbf{k}}|`, {math}`-|G_{\mathbf{k}}|` or 0 for the first, second
or third type.

When {math}`\mathcal{G}_{\mathbf{q}}` has only the identity, their test reduces to Eq.
{eq}`symmodes_tt_star`. {math}`\mathcal{A}_{\mathbf{q}}` has one element
{math}`\mathrm{S}^\star\Theta`, with {math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` and
{math}`\mathrm{R}^2=I_3`.
Write {math}`\mathbf{k}` as {math}`\mathbf{q}` and
{math}`\mathrm{A}` for the rotation of this operation. The square
{math}`\mathrm{A}^2` is the identity, and its matrix is {math}`I_{3n_a}`. By
their Eqs. (3.45) and (3.47), the operation applied twice is

```{math}
T(\mathbf{q};\mathrm{A})^2
=\phi(\mathbf{q};\mathrm{A},\mathrm{A})\,I_{3n_a},
\qquad
\phi(\mathbf{q};\mathrm{A},\mathrm{A})
=\exp\bigl(-i[\mathbf{q}+\mathrm{R}^{-1}\mathbf{q}]\cdot\tau\bigr).
```

With {math}`\mathrm{R}^{-1}=\mathrm{R}` and
{math}`\mathrm{R}\mathbf{q}=-\mathbf{q}+\mathbf{G}`, the vector
{math}`\mathbf{q}+\mathrm{R}^{-1}\mathbf{q}` is {math}`\mathbf{G}`. In
crystallographic coordinates, its coordinates are
{math}`(\tilde R^{\mathsf{T}}+I_3)\tilde q=-\tilde G`, as in
{ref}`symmodes_antiunitary`, so
{math}`\mathbf{G}\cdot\tau=-2\pi\,\tilde G\cdot t`. On the other hand,
{math}`\tilde q\cdot h=\tilde q\cdot(\tilde Rt+t)=\bigl[(\tilde R^{\mathsf{T}}+I_3)\tilde q\bigr]\cdot t=-\tilde G\cdot t`.
Therefore

```{math}
\phi(\mathbf{q};\mathrm{A},\mathrm{A})=\exp\bigl(2\pi i\,\tilde G\cdot t\bigr)
=\exp\bigl(-2\pi i\,\tilde q\cdot h\bigr),
```

the factor of Eq. {eq}`symmodes_tt_star`. Besides the change between the D-type
and C-type conventions, the operator {math}`T(\mathbf{q};\mathrm{A})` and the
operator {math}`T(\mathrm{S}^\star\Theta)\Theta` of this page can differ by an
overall phase {math}`\lambda`. The square does not depend on it, because
{math}`\lambda` and its complex conjugate multiply to 1. With only
the identity in {math}`G_{\mathbf{k}}`, the sum of Eq. (5.61) has one term, and
it is this factor. The value {math}`+1` is the first type, and the band is a
set of its own. The value {math}`-1` is the second type, and the bands form
pairs. The third type does not occur, because the only representation of a
group with only the identity is equivalent to its complex conjugate.

Maradudin and Vosko first build the group of all these matrices, with the
multipliers of all products, and then derive the test for any
{math}`G_{\mathbf{k}}`. This page derives only the case in which
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity, and leaves the other cases to the
eigenspaces of {math}`X`. Their Sec. 5 starts from the question of
{ref}`symmodes_antiunitary`, whether {math}`\tilde{\mathbf{e}}` is linearly
independent of {math}`\mathbf{e}`.

Representations of groups with antiunitary operations are called
corepresentations. They are treated in Chap. 7 of C. J. Bradley and A. P.
Cracknell, *The Mathematical Theory of Symmetry in Solids* (Oxford, 1972).
