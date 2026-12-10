(phonon_irreps)=
# Irreducible representations of phonons

At {math}`\tilde q=(0.1,0.2,0.5)` of ZnO in `example/ZnO`, the 12 bands form
six pairs, and the two bands of each pair have the same frequency. No rotation
other than the identity sends this q-point to itself. The pairs come from time
reversal combined with a two-fold screw rotation. At {math}`\tilde q=(0.1,0.2,0)`,
the same combination is a symmetry too, but it does not pair the bands.

{numref}`fig_phirreps_zno_bands` shows the bands of ZnO along
K–{math}`\Gamma`–A–L–H. On the line {math}`\Gamma`–A, the bands in pairs span
irreducible subspaces of the space-group operations alone. On the lines A–L and
L–H, which lie in the plane {math}`\tilde q_3=1/2` as (0.1, 0.2, 0.5) does,
every band is in a pair, and every pair comes only with time reversal. The pairs
are of case (b) of {numref}`phirreps_corep_table` on the line A–L and of case
(c) on the line L–H. On the line K–{math}`\Gamma`, in the plane
{math}`\tilde q_3=0`, no two bands form a pair.

```{figure} ZnO-band-groups.png
:name: fig_phirreps_zno_bands

Phonon bands of ZnO in `example/ZnO`, drawn by the irreducible subspaces that
`SymmetryAdaptedModes` gives. Cases (a), (b) and (c) are those of
{numref}`phirreps_corep_table`. The dots mark irreducible subspaces of two bands
of case (a) at K and of four bands of case (c) at A. The frequencies at
{math}`\Gamma` are the limits {math}`\mathbf{q}\to 0` along each line with the
non-analytical term correction, not those at exactly {math}`\Gamma`.
```

This page derives how the space-group operations and time reversal act on the
phonon eigenvectors at one q-point, and which bands they require to have the
same frequency. It is the group theory on which {ref}`symmetry_adapted_modes`
rests. The page treats these topics in order.

- The phase convention of the dynamical matrix that phonopy uses.
- How a space-group operation and time reversal act on the eigenvectors.
- The little group of q, which includes time reversal.
- The matrices that represent the operations of the little group, as
  `phonopy/phonon/symmetry_adapted_modes.py` builds them.
- Invariant and irreducible subspaces of these matrices.
- Why time reversal pairs the bands at some q-points, such as the pairs of ZnO
  above.

This explanation rests on the group theory of lattice vibrations and of time
reversal developed by C. Herring, A. A. Maradudin and S. H. Vosko, C. J.
Bradley and A. P. Cracknell, and others. {ref}`phirreps_literature` summarizes
how this page relates to their work.

(phirreps_notation)=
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
  {math}`j` of `primitive.scaled_positions`.
- {math}`\tilde q` is the q-point in crystallographic coordinates of the
  reciprocal basis vectors (a column vector). It is the `qpoint` argument. The
  reciprocal basis vectors {math}`\mathbf{b}_k` satisfy
  {math}`\mathbf{a}_i\cdot\mathbf{b}_k=2\pi\delta_{ik}`, and
  {math}`\mathbf{q}\cdot\mathbf{r}_{j0}=2\pi\,\tilde q\cdot x_j`, where the dot
  between two crystallographic vectors is the sum of the products of their
  components, {math}`\tilde q\cdot x=\sum_i\tilde q_ix_i`. Eq.
  {eq}`eq_rec_basis_vectors` of {doc}`formulation` defines the reciprocal basis
  vectors without the factor {math}`2\pi`, and the phases on that page include
  the factor without showing it. Both conventions give the same phase
  {math}`2\pi\,\tilde q\cdot x_j`.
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
  {math}`\tilde Rx` as `positions @ R.T`.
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

(phirreps_phase_convention)=
## Phase convention of the dynamical matrix

phonopy builds the dynamical matrix with a phase that contains the atomic
positions. This convention is called C-type:

```{math}
:label: phirreps_dc
D^{\mathrm{C}}_{\alpha\beta}(jj',\mathbf{q})=\frac{1}{\sqrt{m_jm_{j'}}}
\sum_{l'}\Phi_{\alpha\beta}(j0,j'l')
\exp\bigl(i\mathbf{q}\cdot[\mathbf{r}(j'l')-\mathbf{r}(j0)]\bigr),
```

where {math}`m_j` is the mass of atom {math}`j` and
{math}`\Phi_{\alpha\beta}(j0,j'l')` is the force constant between the
displacement along {math}`\alpha` of atom {math}`j` in cell 0 and the
displacement along {math}`\beta` of atom {math}`j'` in cell {math}`l'`. This is
the dynamical matrix of Eq. {eq}`eq_dynmat` in {doc}`formulation`, written with
the superscript C.

The eigenvectors {math}`\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` of band
{math}`\nu` satisfy
{math}`D^{\mathrm{C}}(\mathbf{q})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\omega_\nu^2\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`,
and the displacement of atom {math}`j` in cell {math}`l` in the mode is
proportional to
{math}`m_j^{-1/2}\,e^{\mathrm{C}}_\alpha(j,\mathbf{q})\exp(i\mathbf{q}\cdot\mathbf{r}(jl))`.
`symmetry_adapted_modes.py` takes phonopy's `DynamicalMatrix` object, which
builds the C-type matrix, and returns C-type eigenvectors. Another common
convention, called D-type, is described in {ref}`phirreps_d_type`. The module
does not use it.

Replacing {math}`\mathbf{q}` by {math}`\mathbf{q}+\mathbf{G}` in the phase of
Eq. {eq}`phirreps_dc` multiplies each element by a factor,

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
:label: phirreps_ec_shift
\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})
=V(\mathbf{G})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q}+\mathbf{G}),
\qquad
D^{\mathrm{C}}(\mathbf{q})
=V(\mathbf{G})\,D^{\mathrm{C}}(\mathbf{q}+\mathbf{G})\,V^\dagger(\mathbf{G}).
```

The factor {math}`e^{i\mathbf{G}\cdot\mathbf{r}_{j0}}` differs from atom to atom,
so it is not an overall phase.

(phirreps_space_group_operation)=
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
:label: phirreps_gamma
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
:label: phirreps_fc_rotation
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
Eq. {eq}`phirreps_dc`, the force constants are {math}`\Phi(j0,kl'')`. Apply
Eq. {eq}`phirreps_fc_rotation` with {math}`l=0`, where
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

(phirreps_time_reversal)=
## Time reversal

Taking the complex conjugate of Eq. {eq}`phirreps_dc` only reverses the sign of
{math}`\mathbf{q}` in its phase, because the force constants
{math}`\Phi_{\alpha\beta}(j0,j'l')` and the masses are real:

```{math}
:label: phirreps_dc_tr
D^{\mathrm{C}}(\mathbf{q})^*=D^{\mathrm{C}}(-\mathbf{q}).
```

The complex-conjugation operator {math}`\Theta` of {ref}`phirreps_notation`
acts on an eigenvector as

```{math}
:label: phirreps_theta
\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})^*.
```

Take the complex conjugate of the eigenvalue equation
{math}`D^{\mathrm{C}}(\mathbf{q})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\omega_\nu^2\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`.
The left-hand side becomes
{math}`D^{\mathrm{C}}(-\mathbf{q})\,\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
by Eq. {eq}`phirreps_dc_tr`, and the right-hand side becomes
{math}`\omega_\nu^2\,\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
because {math}`\omega_\nu^2` is real:

```{math}
:label: phirreps_theta_eigen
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
{math}`\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})`. By Eq. {eq}`phirreps_theta`,
{math}`\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})^*` is the part of
{math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` for atom {math}`j`. By
Eq. {eq}`phirreps_theta_eigen`,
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

(phirreps_little_group_of_q)=
## Little group of q

In the usual definition, the little group of {math}`\mathbf{q}` is the set of
space-group operations {math}`\mathrm{S}` with
{math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}`. A crystal without magnetic
order is also unchanged by the time reversal {math}`\Theta` of
{ref}`phirreps_time_reversal`. Its symmetry group is the space group together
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
{math}`\exp(-i\mathbf{q}\cdot\mathbf{r}(l))`. This is Eq. {eq}`phirreps_gamma`
of {ref}`phirreps_space_group_operation` with {math}`\mathrm{R}=I_3` and
{math}`\tau=\mathbf{r}(l)`. The operations with one rotation therefore act on
the eigenvectors in the same way up to an overall phase, and one of them is
enough. The module uses the one operation for each rotation that spglib returns
for the primitive cell. This page calls them the representative operations.

A space-group operation {math}`\mathrm{S}_{\mathbf{q}}=\{\mathrm{R}|\tau\}` with
{math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}` sends an eigenvector at
{math}`\mathbf{q}` to an eigenvector at {math}`\mathbf{q}+\mathbf{G}`.
Multiplied by {math}`V(\mathbf{G})`, it is an eigenvector at {math}`\mathbf{q}`
that gives the same displacements, by Eq. {eq}`phirreps_ec_shift`. By Eq.
{eq}`phirreps_theta_eigen`, {math}`\Theta` sends an eigenvector at
{math}`\mathbf{q}` to an eigenvector at {math}`-\mathbf{q}`. {math}`\Theta` alone
therefore belongs to the little group only when
{math}`-\mathbf{q}=\mathbf{q}+\mathbf{G}`, as at {math}`\Gamma`.

At the other q-points, a space-group operation
{math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` with
{math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}` is applied after
{math}`\Theta`. By {ref}`phirreps_space_group_operation`,
{math}`\mathrm{S}^\star` sends the eigenvector at {math}`-\mathbf{q}` to an
eigenvector at {math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}`. The
product {math}`\mathrm{S}^\star\Theta` therefore sends an eigenvector at
{math}`\mathbf{q}` to
an eigenvector at {math}`\mathbf{q}+\mathbf{G}`. Multiplied by
{math}`V(\mathbf{G})`, it is an eigenvector at {math}`\mathbf{q}`, by Eq.
{eq}`phirreps_ec_shift`.

With the representative operations, the little group used on this page
consists of the two sets

```{math}
:label: phirreps_little_group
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

The elements of {math}`\mathcal{A}_{\mathbf{q}}` can make bands degenerate that
are not degenerate under {math}`\mathcal{G}_{\mathbf{q}}` alone, such as the
pairs of bands of ZnO at (0.1, 0.2, 0.5). For the case in which
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity,
{ref}`phirreps_antiunitary` derives a condition from the square of the element
of {math}`\mathcal{A}_{\mathbf{q}}`. This square multiplies every eigenvector at
{math}`\mathbf{q}` by the same factor, {math}`+1` or {math}`-1`. When the factor
is {math}`-1`, the bands form pairs of equal frequency. When the factor is
{math}`+1`, every irreducible subspace is one-dimensional. With
`with_time_reversal=False`, the module uses {math}`\mathcal{G}_{\mathbf{q}}`
only.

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

where each {math}`\mathrm{S}^\star\mathrm{S}_{\mathbf{q}}` denotes
{math}`\mathrm{S}_3` of Eq. {eq}`phirreps_product` below, the representative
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
{ref}`phirreps_antiunitary`.

(phirreps_representation_matrix)=
## Representation matrix

For {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the matrix
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S}_{\mathbf{q}})` of Eq. {eq}`phirreps_gamma`
sends an eigenvector at {math}`\mathbf{q}` to an eigenvector at
{math}`\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}`. For
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, {math}`\Theta` sends an
eigenvector at {math}`\mathbf{q}` to an eigenvector at {math}`-\mathbf{q}` by
Eq. {eq}`phirreps_theta_eigen`, and
{math}`\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star)` sends it to an eigenvector
at {math}`\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta}`.
Multiplied by {math}`V(\mathbf{G}_{\mathrm{S}_{\mathbf{q}}})` or
{math}`V(\mathbf{G}_{\mathrm{S}^\star\Theta})`, the result is an eigenvector at
{math}`\mathbf{q}`, by Eq. {eq}`phirreps_ec_shift`. The representation
matrices used in the module are therefore

```{math}
:label: phirreps_t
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
phase factors. For two representative operations
{math}`\mathrm{S}_1=\{\mathrm{R}_1|\tau_1\}` and
{math}`\mathrm{S}_2=\{\mathrm{R}_2|\tau_2\}`,

```{math}
:label: phirreps_product
\mathrm{S}_1\mathrm{S}_2=\{\mathrm{R}_1\mathrm{R}_2|\mathrm{R}_1\tau_2+\tau_1\}
=\{\mathrm{E}|\mathbf{t}\}\,\mathrm{S}_3,
```

where {math}`\mathrm{S}_3` is the representative operation with the rotation
{math}`\mathrm{R}_1\mathrm{R}_2` and {math}`\mathbf{t}` is a lattice vector.
Since {math}`\Theta` commutes with the spatial operations and
{math}`\Theta^2` is the identity, the same holds when {math}`\mathrm{S}_1` or
{math}`\mathrm{S}_2` is an element {math}`\mathrm{S}^\star\Theta` of
{math}`\mathcal{A}_{\mathbf{q}}`, with {math}`\mathrm{R}` and {math}`\tau` of
{math}`\mathrm{S}^\star`. Then {math}`\mathrm{S}_3` is in
{math}`\mathcal{A}_{\mathbf{q}}` when exactly one of {math}`\mathrm{S}_1` and
{math}`\mathrm{S}_2` is. The actions on an eigenvector in the table above
compose as the operations do, and {math}`\{\mathrm{E}|\mathbf{t}\}`
multiplies an eigenvector at {math}`\mathbf{q}` by
{math}`e^{-i\mathbf{q}\cdot\mathbf{t}}`, by Eq. {eq}`phirreps_phase` below
with {math}`\mathrm{R}=\mathrm{E}`. Therefore

```{math}
:label: phirreps_product_phase
T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)
\quad(\mathrm{S}_1\in\mathcal{G}_{\mathbf{q}}),
\qquad
T(\mathrm{S}_1)T(\mathrm{S}_2)^*=c\,T(\mathrm{S}_3)
\quad(\mathrm{S}_1\in\mathcal{A}_{\mathbf{q}}),
\qquad
c=e^{-i\mathbf{q}\cdot\mathbf{t}}.
```

On this page, a product of two operations in the argument of {math}`T` or
{math}`\Gamma` denotes {math}`\mathrm{S}_3`. Since {math}`\mathbf{t}` is a
lattice vector, {math}`c` is {math}`\pm1` at a q-point whose crystallographic
coordinates are 0 or 1/2, such as (0, 0, 1/2) of ZnO in `example/ZnO`. The
phases cancel in the actions on a matrix in the table above, so they do not
affect the group average that {ref}`symmetry_adapted_modes` uses
({ref}`symmodes_decomposition`).

The two matrices of Eq. {eq}`phirreps_t` have the same form, and the rest of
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
:label: phirreps_phase
\exp\bigl(2\pi i\,[(\tilde q'-\tilde q)\cdot x_j-\tilde q'\cdot t]\bigr).
```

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
:label: phirreps_t_elements
T_{j\alpha,j'\beta}=\mathrm{R}_{\alpha\beta}\,
\exp\bigl(-i\,\mathbf{q}\cdot(\mathrm{S}\mathbf{r}_{j'0}-\eta\,\mathbf{r}_{j'0})\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}\mathbf{r}_{j'0}).
```

For {math}`\mathrm{S}=\mathrm{S}_{\mathbf{q}}`,
{math}`\mathrm{S}\mathbf{r}_{j'0}-\mathbf{r}_{j'0}` is
the whole vector by which {math}`\mathrm{S}` moves atom {math}`j'`, including the
lattice vector.

(phirreps_invariant_subspaces)=
## Invariant and irreducible subspaces

The eigenvectors of {math}`D^{\mathrm{C}}(\mathbf{q})` are vectors with
{math}`3n_a` complex components. A subspace of the space of these vectors is
invariant when {math}`T(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)\Theta` map it into itself for every
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}` and
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`. An invariant
subspace is irreducible when no smaller nonzero subspace of it is invariant.
When an irreducible subspace is
spanned by eigenvectors of the dynamical matrix, the dynamical matrix is a
multiple of the identity in it by Schur's lemma, and the bands of these
eigenvectors have the same frequency. An invariant subspace of
dimension {math}`d`, irreducible or not, spanned by the columns of an
orthonormal basis {math}`U` ({math}`3n_a\times d`), carries a representation
with the {math}`d\times d` matrices

```{math}
:label: phirreps_gamma_u
\Gamma_U(\mathrm{S}_{\mathbf{q}})=U^\dagger T(\mathrm{S}_{\mathbf{q}})U,
\qquad
\Gamma_U(\mathrm{S}^\star\Theta)=U^\dagger T(\mathrm{S}^\star\Theta)U^*,
```

so that
{math}`T(\mathrm{S}_{\mathbf{q}})U=U\Gamma_U(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)\Theta U=U\Gamma_U(\mathrm{S}^\star\Theta)`.

(phirreps_antiunitary)=
## Degeneracy from the antiunitary operations

ZnO in `example/ZnO` has the space group P6_3mc and four atoms in the primitive
cell, so it has 12 bands at each q-point. At {math}`\tilde q=(0.1,0.2,0.5)`, the
12 bands form six pairs, and the two bands of each pair have the same
frequency. At this q-point, {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity. The identity sends every eigenvector to itself, so it does not
require any two bands to have the same frequency.
{math}`\mathcal{A}_{\mathbf{q}}` has one element,
{math}`\mathrm{S}^\star\Theta`. The operation
{math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` is the two-fold screw rotation
about the c axis. In crystallographic coordinates, its rotation is
{math}`\tilde R=\operatorname{diag}(-1,-1,1)` and its translation is
{math}`t=(0,0,\tfrac12)`. This section shows that
{math}`\mathrm{S}^\star\Theta` requires the two bands of each pair to have the
same frequency.

At {math}`\tilde q=(0.1,0.2,0)`, {math}`\mathcal{G}_{\mathbf{q}}` also has only
the identity, and {math}`\mathcal{A}_{\mathbf{q}}` also has the one element
{math}`\mathrm{S}^\star\Theta` with the same {math}`\mathrm{S}^\star`. At this
q-point, {math}`\mathrm{S}^\star\Theta` does not require any two of the 12 bands
to have the same frequency. This section derives a condition that tells whether
{math}`\mathrm{S}^\star\Theta` requires the bands to form pairs of the same
frequency, at a q-point where {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity and {math}`\mathcal{A}_{\mathbf{q}}` has one element. The condition
uses only {math}`\tilde q` and the rotation and the translation of
{math}`\mathrm{S}^\star`.

Let {math}`\mathcal{G}_{\mathbf{q}}` have only the identity, and let
{math}`\mathcal{A}_{\mathbf{q}}=\{\mathrm{S}^\star\Theta\}`. As in
{ref}`phirreps_notation`, {math}`\tilde R` and {math}`t` are the rotation and
the translation of {math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` in
crystallographic coordinates. Let {math}`T=T(\mathrm{S}^\star\Theta)` be the
matrix of Eq. {eq}`phirreps_t`, and let {math}`\mathbf{e}` be an eigenvector of
{math}`D^{\mathrm{C}}(\mathbf{q})` with the eigenvalue {math}`\omega^2`. By the
table of the actions on an eigenvector and on a matrix in
{ref}`phirreps_representation_matrix`, {math}`\mathrm{S}^\star\Theta` sends
{math}`\mathbf{e}` to the vector {math}`T\Theta\mathbf{e}=T\mathbf{e}^*`.

The vector {math}`T\mathbf{e}^*` is an eigenvector of
{math}`D^{\mathrm{C}}(\mathbf{q})` with the same eigenvalue {math}`\omega^2`.
This follows from two facts. First, the dynamical matrix is unchanged by
{math}`\mathrm{S}^\star\Theta`, that is,
{math}`D^{\mathrm{C}}(\mathbf{q})=TD^{\mathrm{C}}(\mathbf{q})^*T^\dagger`
({ref}`phirreps_representation_matrix`). Second, {math}`\omega^2` is real, so
the complex conjugate of
{math}`D^{\mathrm{C}}(\mathbf{q})\mathbf{e}=\omega^2\mathbf{e}` is
{math}`D^{\mathrm{C}}(\mathbf{q})^*\mathbf{e}^*=\omega^2\mathbf{e}^*`. With
{math}`T^\dagger T=I_{3n_a}`,

```{math}
D^{\mathrm{C}}(\mathbf{q})\,T\mathbf{e}^*
=TD^{\mathrm{C}}(\mathbf{q})^*T^\dagger T\mathbf{e}^*
=TD^{\mathrm{C}}(\mathbf{q})^*\mathbf{e}^*
=\omega^2\,T\mathbf{e}^*.
```

Two cases are distinguished by whether {math}`T\mathbf{e}^*` is a multiple of
{math}`\mathbf{e}`.

- {math}`T\mathbf{e}^*=\zeta\,\mathbf{e}` with a complex number {math}`\zeta`.
  Then {math}`\mathrm{S}^\star\Theta` sends a multiple {math}`a\,\mathbf{e}` of
  {math}`\mathbf{e}` to {math}`T(a\,\mathbf{e})^*=a^*\zeta\,\mathbf{e}`, which
  is again a multiple of {math}`\mathbf{e}`. The identity, the only element of
  {math}`\mathcal{G}_{\mathbf{q}}`, also sends a multiple of {math}`\mathbf{e}`
  to a multiple of {math}`\mathbf{e}`. The one-dimensional space spanned by
  {math}`\mathbf{e}` is therefore an invariant subspace in the sense of
  {ref}`phirreps_invariant_subspaces`. A space of one dimension has no smaller
  nonzero subspace, so this invariant subspace is also irreducible.
  {math}`\mathrm{S}^\star\Theta` therefore does not require another band to have
  the frequency of {math}`\mathbf{e}`.
- {math}`T\mathbf{e}^*` is not a multiple of {math}`\mathbf{e}`. Then
  {math}`\mathbf{e}` and {math}`T\mathbf{e}^*` are two linearly independent
  eigenvectors with the eigenvalue {math}`\omega^2`. At least two bands
  therefore have the frequency of {math}`\mathbf{e}`.

Applying {math}`\mathrm{S}^\star\Theta` twice to {math}`\mathbf{e}` gives

```{math}
(T\Theta)(T\Theta)\,\mathbf{e}=T\bigl(T\mathbf{e}^*\bigr)^*=TT^*\mathbf{e}.
```

The operation {math}`(\mathrm{S}^\star\Theta)^2` therefore acts on an
eigenvector at {math}`\mathbf{q}` as the matrix {math}`TT^*`. Suppose that
{math}`T\mathbf{e}^*=\zeta\,\mathbf{e}` with a complex number {math}`\zeta`.
The matrix {math}`T` is unitary, so the length of {math}`T\mathbf{e}^*` is the
length of {math}`\mathbf{e}^*`, which is the length of {math}`\mathbf{e}`.
Therefore {math}`|\zeta|=1`, and

```{math}
:label: phirreps_tt_multiple
TT^*\mathbf{e}=T\bigl(\zeta\,\mathbf{e}\bigr)^*=\zeta^*\,T\mathbf{e}^*
=\zeta^*\zeta\,\mathbf{e}=\mathbf{e}.
```

Eq. {eq}`phirreps_tt_multiple` shows that every eigenvector {math}`\mathbf{e}`
with {math}`T\mathbf{e}^*=\zeta\,\mathbf{e}` satisfies
{math}`TT^*\mathbf{e}=\mathbf{e}`. Let an eigenvector {math}`\mathbf{e}`
satisfy {math}`TT^*\mathbf{e}=-\mathbf{e}` instead. Since
{math}`-\mathbf{e}\ne\mathbf{e}` for a nonzero {math}`\mathbf{e}`, this
eigenvector does not satisfy {math}`T\mathbf{e}^*=\zeta\,\mathbf{e}` for any
{math}`\zeta`. For this eigenvector, {math}`T\mathbf{e}^*` is therefore not a
multiple of {math}`\mathbf{e}`, and at least two bands have the frequency of
{math}`\mathbf{e}`. The condition {math}`TT^*\mathbf{e}=-\mathbf{e}`
involves only the matrix {math}`TT^*`, and not {math}`T` itself. The rest of
this section computes {math}`TT^*`.

{math}`\Theta` commutes with {math}`\mathrm{S}^\star`, and {math}`\Theta^2` is
the identity. Therefore
{math}`(\mathrm{S}^\star\Theta)^2=(\mathrm{S}^\star)^2\Theta^2=(\mathrm{S}^\star)^2`.
By the condition for {math}`\mathcal{A}_{\mathbf{q}}` in Eq.
{eq}`phirreps_little_group`, the rotation {math}`\mathrm{R}` of
{math}`\mathrm{S}^\star` satisfies
{math}`\mathrm{R}\mathbf{q}=-\mathbf{q}-\mathbf{G}_{\mathrm{S}^\star\Theta}`.
Applying {math}`\mathrm{R}` to both sides gives

```{math}
\mathrm{R}^2\mathbf{q}
=-\mathrm{R}\mathbf{q}-\mathrm{R}\mathbf{G}_{\mathrm{S}^\star\Theta}
=\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta}
-\mathrm{R}\mathbf{G}_{\mathrm{S}^\star\Theta}.
```

The rotation {math}`\mathrm{R}` sends a reciprocal lattice vector to a
reciprocal lattice vector, so
{math}`\mathbf{G}_{\mathrm{S}^\star\Theta}-\mathrm{R}\mathbf{G}_{\mathrm{S}^\star\Theta}`
is a reciprocal lattice vector. The rotation {math}`\mathrm{R}^2` therefore
satisfies the condition for {math}`\mathcal{G}_{\mathbf{q}}` in Eq.
{eq}`phirreps_little_group`. Since {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity, the only rotation that satisfies this condition is the identity.
Therefore {math}`\mathrm{R}^2=I_3`, and {math}`\tilde R^2=I_3` because
{math}`\mathrm{R}=L\tilde RL^{-1}`. By the first equality of Eq.
{eq}`phirreps_product`,
{math}`(\mathrm{S}^\star)^2=\{\mathrm{R}^2|\mathrm{R}\tau+\tau\}=\{\mathrm{E}|\mathrm{R}\tau+\tau\}`.
The operation {math}`(\mathrm{S}^\star)^2` is therefore the pure translation by
{math}`\mathrm{R}\tau+\tau`. In crystallographic coordinates, this translation
is

```{math}
h=\tilde Rt+t.
```

{math}`(\mathrm{S}^\star)^2` is the product of two space-group operations, so
it maps the crystal onto itself. The module works with the primitive cell. In
a primitive cell, every pure translation that maps the crystal onto itself is a
translation by a lattice vector. The components of {math}`h` are therefore
integers. A translation by a lattice vector sends each atom to the same atom in
another cell. The atom to which {math}`(\mathrm{S}^\star)^2` sends atom
{math}`k` is {math}`\sigma_{\mathrm{S}^\star}(\sigma_{\mathrm{S}^\star}(k))`,
so {math}`\sigma_{\mathrm{S}^\star}(\sigma_{\mathrm{S}^\star}(k))=k` for every
atom {math}`k`. In ZnO, {math}`h=(0,0,1)`.

The matrix elements of {math}`T` are given by Eq. {eq}`phirreps_t_elements` in
{ref}`phirreps_representation_matrix`, with {math}`\mathrm{S}^\star` in place
of {math}`\mathrm{S}` and with {math}`\eta=-1`, because
{math}`\mathrm{S}^\star\Theta` is an element of
{math}`\mathcal{A}_{\mathbf{q}}`. By the definition of
{math}`\sigma_{\mathrm{S}^\star}` in {ref}`phirreps_notation`, the factor
{math}`\Delta(\mathbf{r}_{j0}-\mathrm{S}^\star\mathbf{r}_{j'0})` is 1 only for
{math}`j=\sigma_{\mathrm{S}^\star}(j')`. In crystallographic coordinates,
{math}`\mathrm{S}^\star\mathbf{r}_{j'0}=L(\tilde Rx_{j'}+t)` and
{math}`\mathbf{r}_{j'0}=Lx_{j'}`, and
{math}`\mathbf{q}\cdot Lx=2\pi\,\tilde q\cdot x` for every {math}`x`. The
nonzero matrix elements of {math}`T` are therefore

```{math}
T_{\sigma_{\mathrm{S}^\star}(j')\alpha,\,j'\beta}=\mathrm{R}_{\alpha\beta}\,\varphi_{j'},
\qquad
\varphi_{j'}=\exp\bigl(-2\pi i\,\tilde q\cdot(\tilde Rx_{j'}+t+x_{j'})\bigr).
```

The matrix element of {math}`TT^*` in row {math}`(j,\alpha)` and column
{math}`(k,\gamma)` is

```{math}
(TT^*)_{j\alpha,k\gamma}=\sum_{i\beta}T_{j\alpha,i\beta}\,T^*_{i\beta,k\gamma}.
```

The factor {math}`T^*_{i\beta,k\gamma}` is nonzero only for
{math}`i=\sigma_{\mathrm{S}^\star}(k)`, and its value for this {math}`i` is
{math}`\mathrm{R}_{\beta\gamma}\varphi_k^*`, because {math}`\mathrm{R}` is real.
The factor {math}`T_{j\alpha,\sigma_{\mathrm{S}^\star}(k)\beta}` is nonzero only
for {math}`j=\sigma_{\mathrm{S}^\star}(\sigma_{\mathrm{S}^\star}(k))=k`, and
its value for this {math}`j` is
{math}`\mathrm{R}_{\alpha\beta}\varphi_{\sigma_{\mathrm{S}^\star}(k)}`.
The matrix element of {math}`TT^*` is therefore zero for {math}`j\ne k`. With
{math}`\mathrm{R}^2=I_3`,

```{math}
(TT^*)_{j\alpha,k\gamma}
=\sum_\beta\mathrm{R}_{\alpha\beta}\mathrm{R}_{\beta\gamma}\,
\varphi_{\sigma_{\mathrm{S}^\star}(k)}\,\varphi_k^*\,\delta_{jk}
=\delta_{\alpha\gamma}\,\varphi_{\sigma_{\mathrm{S}^\star}(k)}\,\varphi_k^*\,\delta_{jk}.
```

The product {math}`\varphi_{\sigma_{\mathrm{S}^\star}(k)}\varphi_k^*` is evaluated
with the positions of the images of atom {math}`k` and of atom
{math}`\sigma_{\mathrm{S}^\star}(k)` under {math}`\mathrm{S}^\star`. The image
of atom {math}`k` is at {math}`\tilde Rx_k+t`. This position and
{math}`x_{\sigma_{\mathrm{S}^\star}(k)}` differ by a lattice vector. Let the
integer vector {math}`n_k` be this lattice vector in crystallographic
coordinates,

```{math}
\tilde Rx_k+t=x_{\sigma_{\mathrm{S}^\star}(k)}+n_k.
```

The image of atom {math}`\sigma_{\mathrm{S}^\star}(k)` is at
{math}`\tilde Rx_{\sigma_{\mathrm{S}^\star}(k)}+t`. Substituting
{math}`x_{\sigma_{\mathrm{S}^\star}(k)}=\tilde Rx_k+t-n_k` and using
{math}`\tilde R^2=I_3` and {math}`h=\tilde Rt+t` gives

```{math}
\tilde Rx_{\sigma_{\mathrm{S}^\star}(k)}+t
=\tilde R\bigl(\tilde Rx_k+t-n_k\bigr)+t
=x_k+h-\tilde Rn_k.
```

Inserting the two positions in {math}`\varphi_{\sigma_{\mathrm{S}^\star}(k)}` and
{math}`\varphi_k` gives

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

The second factor is 1 for every atom {math}`k`. To show this, the condition
for {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}` in Eq.
{eq}`phirreps_little_group` is used in crystallographic coordinates
({ref}`phirreps_little_group_of_q`),
{math}`-(\tilde R^{-1})^{\mathsf{T}}\tilde q-\tilde q=\tilde G`. Here
{math}`\tilde G` are the crystallographic coordinates of
{math}`\mathbf{G}_{\mathrm{S}^\star\Theta}`, which are integers. Since
{math}`\tilde R^2=I_3`, {math}`\tilde R^{-1}=\tilde R`, and the condition is
{math}`(\tilde R^{\mathsf{T}}+I_3)\tilde q=-\tilde G`. The exponent of the
second factor contains

```{math}
\tilde q\cdot(\tilde R+I_3)\,n_k
=\bigl[(\tilde R^{\mathsf{T}}+I_3)\tilde q\bigr]\cdot n_k
=-\tilde G\cdot n_k.
```

{math}`\tilde G\cdot n_k` is an integer, because both {math}`\tilde G` and
{math}`n_k` have integer components. The second factor is therefore
{math}`\exp(-2\pi i\,\tilde G\cdot n_k)=1`. The product
{math}`\varphi_{\sigma_{\mathrm{S}^\star}(k)}\varphi_k^*` is then
{math}`\exp(-2\pi i\,\tilde q\cdot h)` for every atom {math}`k`, and

```{math}
:label: phirreps_tt_star
TT^*=\exp\bigl(-2\pi i\,\tilde q\cdot h\bigr)\,I_{3n_a}.
```

The factor {math}`\exp(-2\pi i\,\tilde q\cdot h)` in Eq. {eq}`phirreps_tt_star`
is {math}`+1` or {math}`-1`. Two relations show this. First, {math}`\tilde R`
does not change {math}`h`, because
{math}`\tilde Rh=\tilde R^2t+\tilde Rt=t+\tilde Rt=h`. Second, the condition
{math}`(\tilde R^{\mathsf{T}}+I_3)\tilde q=-\tilde G` gives
{math}`\tilde R^{\mathsf{T}}\tilde q=-\tilde q-\tilde G`. With these two
relations,

```{math}
\tilde q\cdot h=\tilde q\cdot\tilde Rh=(\tilde R^{\mathsf{T}}\tilde q)\cdot h
=(-\tilde q-\tilde G)\cdot h,
\qquad
2\,\tilde q\cdot h=-\tilde G\cdot h.
```

The second equation follows from the first by adding {math}`\tilde q\cdot h`
to both sides. {math}`\tilde G\cdot h` is an integer, because both
{math}`\tilde G` and {math}`h` have integer components. By the second equation,
{math}`2\,\tilde q\cdot h` is an integer, so {math}`\tilde q\cdot h` is an
integer or a half-integer, that is, an integer plus 1/2. The factor
{math}`\exp(-2\pi i\,\tilde q\cdot h)` is {math}`+1` when
{math}`\tilde q\cdot h` is an integer and {math}`-1` when
{math}`\tilde q\cdot h` is a half-integer. In ZnO, {math}`h=(0,0,1)`, so
{math}`\tilde q\cdot h` is the third component of {math}`\tilde q`. It is 1/2
at {math}`\tilde q=(0.1,0.2,0.5)` and 0 at {math}`\tilde q=(0.1,0.2,0)`.

When {math}`\tilde q\cdot h` is a half-integer, {math}`TT^*=-I_{3n_a}`, and
every eigenvector {math}`\mathbf{e}` satisfies
{math}`TT^*\mathbf{e}=-\mathbf{e}`. By Eq. {eq}`phirreps_tt_multiple`, an
eigenvector with {math}`T\mathbf{e}^*=\zeta\,\mathbf{e}` would satisfy
{math}`TT^*\mathbf{e}=\mathbf{e}`. Therefore {math}`T\mathbf{e}^*` is not a
multiple of {math}`\mathbf{e}` for any eigenvector {math}`\mathbf{e}`, and at
least two bands have the frequency of {math}`\mathbf{e}`.

When {math}`\tilde q\cdot h` is a half-integer, {math}`\mathbf{e}` and
{math}`T\mathbf{e}^*` are moreover orthogonal. The proof uses that {math}`T`
is antisymmetric. {math}`TT^*=-I_{3n_a}` gives {math}`T^*=-T^{-1}`. Since {math}`T` is unitary,
{math}`T^{-1}=T^\dagger`, so {math}`T^*=-T^\dagger`. Taking the complex
conjugate of {math}`T^*=-T^\dagger` gives {math}`T=-T^{\mathsf{T}}`, that is,
{math}`T_{ab}=-T_{ba}`, where {math}`a` and {math}`b` run over the
{math}`3n_a` components. The scalar product of {math}`\mathbf{e}` and
{math}`T\mathbf{e}^*` is

```{math}
\mathbf{e}^\dagger T\mathbf{e}^*=\sum_{ab}e_a^*\,T_{ab}\,e_b^*=0.
```

The sum is zero because {math}`T_{ab}=-T_{ba}`. The term with
{math}`(a,b)` and the term with {math}`(b,a)` cancel, and the terms with
{math}`a=b` are zero. The two eigenvectors {math}`\mathbf{e}` and
{math}`T\mathbf{e}^*` are therefore orthogonal, and both have the eigenvalue
{math}`\omega^2`.

The other eigenvectors with the eigenvalue {math}`\omega^2` also form
orthogonal pairs. Let {math}`\mathbf{v}` be an eigenvector with the eigenvalue
{math}`\omega^2` that is orthogonal to {math}`\mathbf{e}` and to
{math}`T\mathbf{e}^*`. The vector {math}`T\mathbf{v}^*` is an eigenvector with
the eigenvalue {math}`\omega^2`, by the argument given above for
{math}`T\mathbf{e}^*`. The scalar products of {math}`T\mathbf{v}^*` with
{math}`T\mathbf{e}^*` and with {math}`\mathbf{e}` are

```{math}
(T\mathbf{e}^*)^\dagger\,T\mathbf{v}^*
=\mathbf{e}^{\mathsf{T}}\,T^\dagger T\,\mathbf{v}^*
=(\mathbf{e}^\dagger\mathbf{v})^*=0,
\qquad
\mathbf{e}^\dagger T\mathbf{v}^*
=-\mathbf{v}^\dagger T\mathbf{e}^*
=-\bigl((T\mathbf{e}^*)^\dagger\mathbf{v}\bigr)^*=0.
```

The first equation uses {math}`T^\dagger T=I_{3n_a}` and
{math}`\mathbf{e}^\dagger\mathbf{v}=0`. The second equation uses
{math}`T=-T^{\mathsf{T}}` and {math}`(T\mathbf{e}^*)^\dagger\mathbf{v}=0`. The
vector {math}`T\mathbf{v}^*` is therefore orthogonal to {math}`\mathbf{e}` and
to {math}`T\mathbf{e}^*`. By {math}`\mathbf{e}^\dagger T\mathbf{e}^*=0` with
{math}`\mathbf{v}` in place of {math}`\mathbf{e}`, the vectors
{math}`\mathbf{v}` and {math}`T\mathbf{v}^*` are orthogonal to each other. The
pair {math}`\mathbf{v}` and {math}`T\mathbf{v}^*` is therefore orthogonal to the
pair {math}`\mathbf{e}` and {math}`T\mathbf{e}^*`. Repeating the argument with
the eigenvectors that are orthogonal to both pairs divides the space of the
eigenvectors with the eigenvalue {math}`\omega^2` into orthogonal pairs. The
dimension of this space is therefore even.

An irreducible subspace spanned by eigenvectors with the eigenvalue
{math}`\omega^2` is invariant, so {math}`\mathrm{S}^\star\Theta` sends every
vector of it to a vector of the same subspace. The argument of the previous
paragraph, with {math}`\mathbf{e}` and {math}`\mathbf{v}` taken from this
subspace, divides it into orthogonal pairs. Every such irreducible subspace
therefore has an even dimension. In ZnO at {math}`\tilde q=(0.1,0.2,0.5)`, the
12 bands form six pairs, and each pair spans a two-dimensional irreducible
subspace.

When {math}`\tilde q\cdot h` is an integer, {math}`TT^*=I_{3n_a}`, and every
eigenvector {math}`\mathbf{e}` satisfies {math}`TT^*\mathbf{e}=\mathbf{e}`.
The argument of the half-integer case used an eigenvector with
{math}`TT^*\mathbf{e}=-\mathbf{e}`. No eigenvector satisfies
{math}`TT^*\mathbf{e}=-\mathbf{e}` here, so that argument does not apply. Every
space of the eigenvectors with one eigenvalue {math}`\omega^2` instead contains
a vector {math}`\mathbf{p}` with {math}`T\mathbf{p}^*=\mathbf{p}`. For an
eigenvector {math}`\mathbf{e}` with the eigenvalue {math}`\omega^2`, let
{math}`\mathbf{p}=\mathbf{e}+T\mathbf{e}^*`. Then

```{math}
T\mathbf{p}^*=T\mathbf{e}^*+TT^*\mathbf{e}=T\mathbf{e}^*+\mathbf{e}=\mathbf{p}.
```

When {math}`\mathbf{e}+T\mathbf{e}^*=0`, let {math}`\mathbf{p}=i\,\mathbf{e}`
instead. Then {math}`T\mathbf{p}^*=-i\,T\mathbf{e}^*=i\,\mathbf{e}=\mathbf{p}`.
In both cases, {math}`\mathbf{p}` is a nonzero eigenvector with the eigenvalue
{math}`\omega^2`, and {math}`T\mathbf{p}^*=\zeta\,\mathbf{p}` holds with
{math}`\zeta=1`. By the case {math}`T\mathbf{e}^*=\zeta\,\mathbf{e}` above, with
{math}`\mathbf{p}` in place of {math}`\mathbf{e}`, the space spanned by
{math}`\mathbf{p}` is a one-dimensional irreducible subspace.

Let {math}`\mathbf{v}` be an eigenvector with the eigenvalue {math}`\omega^2`
that is orthogonal to {math}`\mathbf{p}`. The vector {math}`T\mathbf{v}^*` is again orthogonal to
{math}`\mathbf{p}`, because

```{math}
\mathbf{p}^\dagger T\mathbf{v}^*
=(T\mathbf{p}^*)^\dagger\,T\mathbf{v}^*
=\mathbf{p}^{\mathsf{T}}\,T^\dagger T\,\mathbf{v}^*
=(\mathbf{p}^\dagger\mathbf{v})^*=0.
```

Repeating the construction of {math}`\mathbf{p}` with the eigenvectors that are
orthogonal to {math}`\mathbf{p}` divides the space of the eigenvectors with the
eigenvalue {math}`\omega^2` into orthogonal one-dimensional irreducible
subspaces. {math}`\mathrm{S}^\star\Theta` therefore does not require any two
bands to have the same frequency, and every irreducible subspace is
one-dimensional. This is the case of ZnO at {math}`\tilde q=(0.1,0.2,0)`.

Let a crystal have inversion, and let {math}`\mathcal{G}_{\mathbf{q}}` have only
the identity at a q-point of this crystal. The inversion has the rotation
{math}`\tilde R=-I_3`, so
{math}`-(\tilde R^{-1})^{\mathsf{T}}\tilde q-\tilde q=\tilde q-\tilde q=0`, and
the inversion satisfies the condition for {math}`\mathcal{A}_{\mathbf{q}}` at
every q-point. At this q-point,
{math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|=1`
({ref}`phirreps_little_group_of_q`). The inversion is therefore the operation
{math}`\mathrm{S}^\star` of this q-point, and {math}`h=\tilde Rt+t=-t+t=0`. The
number {math}`\tilde q\cdot h=0` is an integer. At every q-point of a crystal
with inversion where {math}`\mathcal{G}_{\mathbf{q}}` has only the identity,
every irreducible subspace is therefore one-dimensional.

(phirreps_corepresentations)=
## Representations with time reversal

This section states, without proof, the facts about the representations with
{math}`\mathcal{A}_{\mathbf{q}}`. They are treated in Chap. 7 of Bradley and
Cracknell ({ref}`phirreps_literature`). {ref}`symmetry_adapted_modes` uses them
in step 3 of {ref}`symmodes_decomposition`, where irreducible subspaces are
told apart by their dimensions and their characters for
{math}`\mathcal{G}_{\mathbf{q}}`. These facts assume that
{math}`\mathcal{A}_{\mathbf{q}}` is not empty. When it is empty, time reversal
adds no degeneracy at {math}`\mathbf{q}`, and the irreducible subspaces are
those of {math}`\mathcal{G}_{\mathbf{q}}` alone.

Fix one {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, and let a
subspace with an orthonormal basis {math}`U` ({math}`3n_a\times d`) be closed
under {math}`\mathcal{G}_{\mathbf{q}}` and carry an irreducible representation
of {math}`\mathcal{G}_{\mathbf{q}}`. Its matrices
{math}`\Gamma_U(\mathrm{S}_{\mathbf{q}})=U^\dagger T(\mathrm{S}_{\mathbf{q}})U`
are those of Eq. {eq}`phirreps_gamma_u`, which needs only that the subspace is
closed under {math}`\mathcal{G}_{\mathbf{q}}`. For
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the product
{math}`(\mathrm{S}^\star)^{-1}\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star` is in
{math}`\mathcal{G}_{\mathbf{q}}` up to a lattice translation. The columns of
{math}`\bar U=T(\mathrm{S}^\star\Theta)\Theta U=T(\mathrm{S}^\star\Theta)U^*`
are orthonormal, because {math}`T(\mathrm{S}^\star\Theta)` is unitary, and they
therefore span a subspace closed under {math}`\mathcal{G}_{\mathbf{q}}` with the
matrices

```{math}
\Gamma_{\bar U}(\mathrm{S}_{\mathbf{q}})
=\Gamma_U\bigl((\mathrm{S}^\star)^{-1}\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star\bigr)^*
```

up to phase factors, where the complex conjugate comes from {math}`\Theta`.
{math}`\Gamma_{\bar U}` is irreducible and has dimension {math}`d`. By the
definition of {math}`\bar U`, {math}`\mathrm{S}^\star\Theta` sends the columns
of {math}`U` to the columns of {math}`\bar U`. Every element of
{math}`\mathcal{A}_{\mathbf{q}}` is the product of an element of
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathrm{S}^\star\Theta`.

{math}`\operatorname{span}U` is the subspace spanned by the columns of
{math}`U`. The subspaces {math}`\operatorname{span}U` and
{math}`\operatorname{span}\bar U` are both closed under
{math}`\mathcal{G}_{\mathbf{q}}`, and so is their intersection. The intersection
is a subspace of {math}`\operatorname{span}U`, and {math}`\Gamma_U` is
irreducible. The intersection is therefore either {math}`\operatorname{span}U`
itself or only the zero vector. In the first case,
{math}`\operatorname{span}\bar U=\operatorname{span}U`, because both subspaces
have dimension {math}`d`.

When {math}`\operatorname{span}\bar U=\operatorname{span}U`, the columns of
{math}`\bar U` are in {math}`\operatorname{span}U`, and {math}`\bar U=UW` with
a {math}`d\times d` unitary matrix {math}`W`. By the definition of
{math}`\bar U`, {math}`\mathrm{S}^\star\Theta` sends a vector
{math}`U\boldsymbol{\alpha}` of {math}`\operatorname{span}U` to

```{math}
T(\mathrm{S}^\star\Theta)\,(U\boldsymbol{\alpha})^*=\bar U\boldsymbol{\alpha}^*
=UW\boldsymbol{\alpha}^*,
```

which is again in {math}`\operatorname{span}U`. The subspace
{math}`\operatorname{span}U` is therefore closed under
{math}`\mathcal{A}_{\mathbf{q}}` as well. It is then the smallest subspace that
contains the columns of {math}`U` and is closed under
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}`. Since
{math}`\bar U=UW`, {math}`\Gamma_{\bar U}=W^\dagger\Gamma_U W`, which is
equivalent to {math}`\Gamma_U`.

When the intersection is only the zero vector, the smallest such subspace is the
direct sum {math}`\operatorname{span}U\oplus\operatorname{span}\bar U`, which
has dimension {math}`2d`. Let {math}`[\,U\ \ \bar U\,]` be the
{math}`3n_a\times 2d` matrix whose columns are those of {math}`U` followed by
those of {math}`\bar U`. Its columns are a basis of this direct sum. Both
{math}`\operatorname{span}U` and {math}`\operatorname{span}\bar U` are closed
under {math}`\mathcal{G}_{\mathbf{q}}`, so that

```{math}
T(\mathrm{S}_{\mathbf{q}})\,[\,U\ \ \bar U\,]=[\,U\ \ \bar U\,]
\begin{pmatrix}\Gamma_U(\mathrm{S}_{\mathbf{q}}) & 0\\
0 & \Gamma_{\bar U}(\mathrm{S}_{\mathbf{q}})\end{pmatrix}.
```

This is the restriction {math}`\Gamma_U\oplus\Gamma_{\bar U}` to
{math}`\mathcal{G}_{\mathbf{q}}` in {numref}`phirreps_corep_table`.
{math}`\mathrm{S}^\star\Theta` sends the columns of {math}`\bar U` into
{math}`\operatorname{span}U`, because {math}`(\mathrm{S}^\star\Theta)^2` is in
{math}`\mathcal{G}_{\mathbf{q}}` up to a lattice translation.
{math}`\operatorname{span}U\oplus\operatorname{span}\bar U` is therefore closed
under {math}`\mathcal{A}_{\mathbf{q}}`. In this case, {math}`\Gamma_{\bar U}`
can be equivalent to {math}`\Gamma_U` or not.

{numref}`phirreps_corep_table` lists the three cases, named (a), (b) and (c).

~~~{table} Smallest invariant space that contains the columns of {math}`U`
:name: phirreps_corep_table

| Case | {math}`\operatorname{span}U\cap\operatorname{span}\bar U` | {math}`\Gamma_{\bar U}` | Smallest invariant space | Dimension | Restriction to {math}`\mathcal{G}_{\mathbf{q}}` | {math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert` |
| --- | --- | --- | --- | --- | --- | --- |
| (a) | {math}`\operatorname{span}U` | equivalent to {math}`\Gamma_U` | {math}`\operatorname{span}U` | {math}`d` | {math}`\Gamma_U` | 1 |
| (b) | {math}`\{0\}` | equivalent to {math}`\Gamma_U` | {math}`\operatorname{span}U\oplus\operatorname{span}\bar U` | {math}`2d` | {math}`\Gamma_U\oplus\Gamma_U` | 4 |
| (c) | {math}`\{0\}` | not equivalent to {math}`\Gamma_U` | {math}`\operatorname{span}U\oplus\operatorname{span}\bar U` | {math}`2d` | {math}`\Gamma_U\oplus\Gamma_{\bar U}` | 2 |
~~~

When {math}`\Gamma_{\bar U}` is equivalent to {math}`\Gamma_U`, the test of
Herring tells case (a) from case (b). When {math}`\mathcal{G}_{\mathbf{q}}` has
only the identity, the test is Eq. {eq}`phirreps_tt_star`. The values in the
last column of {numref}`phirreps_corep_table` follow from the orthogonality of
characters, and `test_sets_are_irreducible` checks them.

The restriction to {math}`\mathcal{G}_{\mathbf{q}}` determines the case and
{math}`\Gamma_U`. In case (a), the restriction is irreducible. In case (b), it
is the sum of two equivalent irreducible representations. In case (c), it is the
sum of two irreducible representations that are not equivalent. {math}`\Gamma_U`
is one of the two, and {math}`\Gamma_{\bar U}` is the other. In case (c), the
smallest such subspace that contains the columns of {math}`\bar U` is also
{math}`\operatorname{span}U\oplus\operatorname{span}\bar U`, so the case does
not depend on which of the two is called {math}`\Gamma_U`. Two irreducible
subspaces with the same dimension and the same characters for
{math}`\mathcal{G}_{\mathbf{q}}` therefore have the same case and equivalent
{math}`\Gamma_U`.

(phirreps_irreducibility_test)=
### Test of irreducibility

Every irreducible invariant subspace has a value of
{math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert` in the last
column of {numref}`phirreps_corep_table`, which is 1, 4 or 2. A reducible
subspace can have one of these values too. An example, when
{math}`\mathcal{A}_{\mathbf{q}}` is not empty, is the subspace spanned by two
invariant subspaces that each are of case (a) in
{numref}`phirreps_corep_table`. When the two are of different types, the
subspace that they span has
{math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert=2`, which is
the value of case (c). When the two are of the same type, it has 4, which
is the value of case (b). The last column of
{numref}`phirreps_corep_table` therefore does not tell these reducible
subspaces from irreducible ones.

For an invariant subspace with an orthonormal basis {math}`V`
({math}`3n_a\times d_V`), the number {math}`n_V` is defined by

```{math}
:label: phirreps_irreducibility
n_V=\frac{1}{|\mathcal{G}_{\mathbf{q}}|+|\mathcal{A}_{\mathbf{q}}|}
\Bigl(\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\bigl|\operatorname{tr}\Gamma_V(\mathrm{S}_{\mathbf{q}})\bigr|^2
+\sum_{\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}}
\operatorname{tr}\bigl(\Gamma_V(\mathrm{S}^\star\Theta)\,
\Gamma_V(\mathrm{S}^\star\Theta)^*\bigr)\Bigr)
```

with {math}`\Gamma_V` of Eq. {eq}`phirreps_gamma_u`. The subspace is
irreducible if and only if {math}`n_V=1`.

{math}`n_V` is the dimension of the real vector space of the
{math}`d_V\times d_V` Hermitian matrices {math}`M_V` that satisfy

```{math}
\Gamma_V(\mathrm{S}_{\mathbf{q}})\,M_V\,\Gamma_V(\mathrm{S}_{\mathbf{q}})^\dagger=M_V,
\qquad
\Gamma_V(\mathrm{S}^\star\Theta)\,M_V^*\,\Gamma_V(\mathrm{S}^\star\Theta)^\dagger=M_V
```

for all {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}` and
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`. The identity matrix satisfies the conditions, so {math}`n_V\ge1`. If the
subspace is reducible, the projection onto a smaller invariant subspace inside
it also satisfies the conditions and is not a multiple of the identity, so
{math}`n_V\ge2`. If the subspace is irreducible, each eigenspace of an
{math}`M_V` is invariant and is therefore the whole subspace, so {math}`M_V` is
a multiple of the identity and {math}`n_V=1`.

The trace in Eq. {eq}`phirreps_irreducibility` comes from a projection. The
average of the two actions on {math}`M_V` in the equation above, over all
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}` and
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, is a projection onto
the space of the matrices {math}`M_V` that satisfy it. The trace of a projection is the dimension of
the space that it projects onto. This trace is that of a linear map on the
{math}`d_V\times d_V` Hermitian matrices, and it is not the trace of a
{math}`d_V\times d_V` matrix. The map
{math}`M_V\mapsto\Gamma_V(\mathrm{S}_{\mathbf{q}})M_V\Gamma_V(\mathrm{S}_{\mathbf{q}})^\dagger`
has the trace
{math}`\lvert\operatorname{tr}\Gamma_V(\mathrm{S}_{\mathbf{q}})\rvert^2`. The
map
{math}`M_V\mapsto\Gamma_V(\mathrm{S}^\star\Theta)M_V^*\Gamma_V(\mathrm{S}^\star\Theta)^\dagger`
has the trace
{math}`\operatorname{tr}\bigl(\Gamma_V(\mathrm{S}^\star\Theta)\Gamma_V(\mathrm{S}^\star\Theta)^*\bigr)`.
The average of these traces is Eq. {eq}`phirreps_irreducibility`.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty,
{math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|`. The two sums in
Eq. {eq}`phirreps_irreducibility`, each divided by
{math}`|\mathcal{G}_{\mathbf{q}}|`, are listed in
{numref}`phirreps_irreducibility_table`.

~~~{table} The two sums in Eq. {eq}`phirreps_irreducibility`, each divided by {math}`|\mathcal{G}_{\mathbf{q}}|`, when {math}`\mathcal{A}_{\mathbf{q}}` is not empty
:name: phirreps_irreducibility_table

| Subspace | First sum | Second sum | {math}`n_V` |
| --- | --- | --- | --- |
| Case (a) of {numref}`phirreps_corep_table` | 1 | 1 | 1 |
| Case (b) of {numref}`phirreps_corep_table` | 4 | −2 | 1 |
| Case (c) of {numref}`phirreps_corep_table` | 2 | 0 | 1 |
| Two of case (a), of different types | 2 | 2 | 2 |
| Two of case (a), of the same type | 4 | 2 | 3 |
~~~

The first sum is
{math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert` of the last
column of {numref}`phirreps_corep_table`. For the two reducible subspaces it is
equal to that of cases (c) and (b) of {numref}`phirreps_corep_table`,
and the second sum differs. The second sum is the
sum of Herring's test, taken over the whole subspace instead of over an
irreducible representation of {math}`\mathcal{G}_{\mathbf{q}}`.

When {math}`\mathcal{A}_{\mathbf{q}}` is empty,
Eq. {eq}`phirreps_irreducibility` has only the first sum, and {math}`n_V` is
{math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert`. The module
does not compute {math}`n_V`. `test_sets_are_irreducible` checks only the last
column of {numref}`phirreps_corep_table`, so it would not detect the two
reducible subspaces above.

(phirreps_d_type)=
## D-type dynamical matrix

Besides the C-type convention of {ref}`phirreps_phase_convention`, another
common convention puts only the lattice vectors in the phase. It is called
D-type:

```{math}
D^{\mathrm{D}}_{\alpha\beta}(jj',\mathbf{q})=\frac{1}{\sqrt{m_jm_{j'}}}
\sum_{l'}\Phi_{\alpha\beta}(j0,j'l')
\exp\bigl(i\mathbf{q}\cdot[\mathbf{r}(l')-\mathbf{r}(0)]\bigr).
```

phonopy uses it internally in `RandomDisplacements`. With {math}`V(\mathbf{q})`
of {ref}`phirreps_phase_convention`, the two types are related by

```{math}
D^{\mathrm{C}}(\mathbf{q})=V^\dagger(\mathbf{q})\,D^{\mathrm{D}}(\mathbf{q})\,V(\mathbf{q}),
\qquad
\mathbf{e}^{\mathrm{D}}_\nu(\mathbf{q})=V(\mathbf{q})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q}).
```

The D-type matrix is periodic in {math}`\mathbf{q}`,
{math}`D^{\mathrm{D}}(\mathbf{q}+\mathbf{G})=D^{\mathrm{D}}(\mathbf{q})`, because
{math}`e^{i\mathbf{G}\cdot\mathbf{r}(l')}=1`. Inserting the relation above on
both sides, with {math}`V(\mathbf{q}+\mathbf{G})=V(\mathbf{q})V(\mathbf{G})`,
gives Eq. {eq}`phirreps_ec_shift` again.

A D-type matrix is in general not left unchanged by the matrices {math}`T` of
{ref}`phirreps_representation_matrix` at a q-point other than {math}`\Gamma`.
`symmetry_adapted_modes.py` gives wrong results with a D-type matrix.

(phirreps_literature)=
## Relation to the literature

When {math}`\mathcal{G}_{\mathbf{q}}` has more operations than the identity, an
antiunitary operation, an element {math}`\mathrm{S}^\star\Theta` of
{math}`\mathcal{A}_{\mathbf{q}}`, acts on the subspaces that are irreducible
under {math}`\mathcal{G}_{\mathbf{q}}` alone in one of the three ways of
{numref}`phirreps_corep_table`. C. Herring, Phys. Rev. **52**, 361 (1937) gave a
test that tells the three apart from the characters of the squares of the
antiunitary operations.

A. A. Maradudin and S. H. Vosko, Rev. Mod. Phys. **40**, 1 (1968) wrote the
test for the dynamical matrix of a crystal, including the phase factors of
nonsymmorphic space groups. Their dynamical matrix, Eq. (2.15), has only the
lattice vectors in the phase, as the D-type matrix of {ref}`phirreps_d_type`
does. Their matrix
{math}`\Gamma(\mathbf{k};\{\mathrm{S}|\mathbf{v}(\mathrm{S})+\mathbf{x}(m)\})`
of Eq. (2.37), which corresponds to
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})` of Eq. {eq}`phirreps_gamma`,
therefore differs in the phase factor, which contains the positions of the
atoms. The multipliers and the squares of the elements of
{math}`\mathcal{A}_{\mathbf{q}}` used below
do not depend on this difference. Their symbols correspond to those of this
page as follows.

| Maradudin and Vosko                                          | This page                                                              |
| ------------------------------------------------------------ | ---------------------------------------------------------------------- |
| {math}`\mathbf{k}`                                           | {math}`\mathbf{q}`                                                     |
| {math}`K_0`, Eq. (3.33)                                      | {math}`\Theta`, Eq. {eq}`phirreps_theta`                               |
| {math}`K_0D(\mathbf{k})K_0=D(-\mathbf{k})`, Eqs. (3.34), (3.35) | Eq. {eq}`phirreps_dc_tr`                                            |
| {math}`G_{\mathbf{k}}`                                       | {math}`\mathcal{G}_{\mathbf{q}}`                                                 |
| {math}`G_{\mathbf{k};-\mathbf{k}}`                           | {math}`\mathcal{G}_{\mathbf{q}}` together with {math}`\mathcal{A}_{\mathbf{q}}`            |
| {math}`T(\mathbf{k};\mathrm{R})`, Eq. (3.17)                 | {math}`T(\mathrm{S}_{\mathbf{q}})`, {math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`    |
| {math}`T(\mathbf{k};\mathrm{A})`, Eq. (3.40)                 | {math}`T(\mathrm{S}^\star\Theta)\Theta`, {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}` |
| multiplier {math}`\phi`, Eqs. (3.45)–(3.47)                  | {math}`c` in {math}`T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3)` |
| {math}`\tilde{\mathbf{e}}=T(\mathbf{k};\mathrm{A}_0)\mathbf{e}`, Eq. (5.8) | {math}`T\Theta\mathbf{e}=T\mathbf{e}^*` in {ref}`phirreps_antiunitary` |

They divide the representations of {math}`G_{\mathbf{k}}` into three types.
The first, second and third types are cases (a), (b) and (c) of
{numref}`phirreps_corep_table`.
Their test, Eq. (5.60), sums over {math}`G_{\mathbf{k}}`, and its alternative
form, Eq. (5.61), sums over the antiunitary operations, which correspond to
{math}`\mathcal{A}_{\mathbf{q}}`. The sum is
{math}`|G_{\mathbf{k}}|`, {math}`-|G_{\mathbf{k}}|` or 0 for the first, second
or third type.

When {math}`\mathcal{G}_{\mathbf{q}}` has only the identity, their test reduces to Eq.
{eq}`phirreps_tt_star`. {math}`\mathcal{A}_{\mathbf{q}}` has one element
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
{ref}`phirreps_antiunitary`, so
{math}`\mathbf{G}\cdot\tau=-2\pi\,\tilde G\cdot t`. On the other hand,
{math}`\tilde q\cdot h=\tilde q\cdot(\tilde Rt+t)=\bigl[(\tilde R^{\mathsf{T}}+I_3)\tilde q\bigr]\cdot t=-\tilde G\cdot t`.
Therefore

```{math}
\phi(\mathbf{q};\mathrm{A},\mathrm{A})=\exp\bigl(2\pi i\,\tilde G\cdot t\bigr)
=\exp\bigl(-2\pi i\,\tilde q\cdot h\bigr),
```

the factor of Eq. {eq}`phirreps_tt_star`. Besides the change between the D-type
and C-type conventions, the operator {math}`T(\mathbf{q};\mathrm{A})` and the
operator {math}`T(\mathrm{S}^\star\Theta)\Theta` of this page can differ by an
overall phase {math}`\lambda`. The square does not depend on it, because
{math}`\lambda` and its complex conjugate multiply to 1. With only the identity
in {math}`G_{\mathbf{k}}`, the sum of Eq. (5.61) has one term, and it is this
factor. The value {math}`+1` is the first type, and every irreducible subspace
is one-dimensional. The value {math}`-1` is the second type, and the bands form
pairs. The third type does not occur, because the only representation of a group
with only the identity is equivalent to its complex conjugate.

Maradudin and Vosko first build the group of all these matrices, with the
multipliers of all products, and then derive the test for any
{math}`G_{\mathbf{k}}`. This page derives only the case in which
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity.
{ref}`symmetry_adapted_modes` treats the other cases without the test, with the
eigenspaces of a random matrix averaged over the little group. Their Sec. 5 starts from the question of
{ref}`phirreps_antiunitary`, whether {math}`\tilde{\mathbf{e}}` is linearly
independent of {math}`\mathbf{e}`.

Representations of groups with antiunitary operations are called
corepresentations. They are treated in Chap. 7 of C. J. Bradley and A. P.
Cracknell, *The Mathematical Theory of Symmetry in Solids* (Oxford, 1972).
