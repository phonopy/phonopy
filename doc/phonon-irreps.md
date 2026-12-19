(phonon_irreps)=
# Irreducible representations of phonons

Some phonon bands at a q-point have the same frequency because the symmetry of
the crystal requires it. A comparison of the calculated frequencies does not
tell these bands from bands whose frequencies are equal or close by accident.
This page derives, from the space-group operations and time reversal, which
bands at one q-point must have the same frequency.
{ref}`symmetry_adapted_modes` is based on this derivation, and it finds these
bands without a frequency tolerance.

The page treats these topics in order.

- Which phonon bands of ZnO are degenerate, shown as an example before the
  derivation.
- The phase convention of the dynamical matrix that phonopy uses.
- How a space-group operation and time reversal act on the eigenvectors.
- The representative operations, one space-group operation for each rotation.
- The little group of q, which includes time reversal.
- The matrices that represent the operations of the little group.
- Subspaces closed under the unitary operations of the little group.
- Representations with time reversal, which fall into three cases, and
  Herring's test, which tells the cases apart.

Appendices describe another phase convention of the dynamical matrix, called
D-type, which {ref}`symmetry_adapted_modes` does not use, the relation of this
page to the literature, and a derivation in block form for the section on
subspaces closed under the unitary operations.

This explanation is based on the group theory of lattice vibrations and of time
reversal developed by C. Herring, A. A. Maradudin and S. H. Vosko, C. J.
Bradley and A. P. Cracknell, and others. The appendix on
{ref}`the literature <phirreps_literature>` summarizes how this page relates to
their work.

(phirreps_zno)=
## Degeneracy in the phonon bands of ZnO

As an example, this section first shows which phonon bands of ZnO are
degenerate, before the derivation in the following sections. Wurtzite-type ZnO
has four atoms in the primitive cell, so it has 12 phonon bands at each q-point.
The phonon band structure is calculated from the data in `example/ZnO` and drawn
in {numref}`fig_phirreps_zno_bands` along K–{math}`\Gamma`–A–L–H. Depending on
the symmetry of the q-point, some of the bands are degenerate. On the line
{math}`\Gamma`–A, eight bands form four degenerate pairs because of the
point-group symmetry 6mm of these q-points, and the other four bands are not
degenerate. On the lines A–L and L–H, where
{math}`\tilde q=(\tilde q_1,\tilde q_2,1/2)`, the 12 bands form six degenerate
pairs, and every pair comes only with time reversal combined with the two-fold
screw rotation about the c axis. On the line K–{math}`\Gamma`, where
{math}`\tilde q=(\tilde q_1,\tilde q_2,0)`, the same combination is a symmetry
too, but no two bands form a pair. When time reversal combined with a
space-group operation keeps the q-point, the irreducible subspaces fall into
three cases, and C. Herring gave a test that tells them apart. This page calls
them cases (a), (b) and (c), as defined in {numref}`phirreps_corep_table`.

The triangles in {numref}`fig_phirreps_zno_bands` are at
{math}`\tilde q=(1/4,0,1/2)` on the line A–L and {math}`\tilde q=(1/6,1/6,0)`
on the line K–{math}`\Gamma`. At both q-points, the space-group operations that
keep the q-point do not pair any bands without time reversal. With time
reversal, the 12 bands form six pairs at the first q-point. At the second
q-point, they do not form pairs.

```{figure} ZnO-band-groups.png
:name: fig_phirreps_zno_bands

Phonon bands of ZnO in `example/ZnO`, drawn by the irreducible subspaces that
`SymmetryAdaptedModes` gives. Cases (a), (b) and (c) are those defined in
{numref}`phirreps_corep_table`. The dots at K show irreducible subspaces of two
bands of case (a), and those at A show irreducible subspaces of four bands of
case (c). The triangles show the two q-points of the text. The frequencies at
{math}`\Gamma` are the limits {math}`\mathbf{q}\to 0` along each line with the
non-analytical term correction, not those at exactly {math}`\Gamma`.
```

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
- {math}`\mathrm{E}` is the identity rotation, and
  {math}`\{\mathrm{E}|\mathbf{r}(l)\}` is the lattice translation by
  {math}`\mathbf{r}(l)`.
- The crystallographic coordinates of the rotated q-point
  {math}`\mathrm{R}\mathbf{q}` are not {math}`\tilde R\tilde q` but
  {math}`(\tilde R^{-1})^{\mathsf{T}}\tilde q`. The two are equal when
  {math}`\tilde R` is orthogonal, but {math}`\tilde R` is not orthogonal in
  general. For the six-fold rotation of ZnO,

  ```{math}
  \tilde R=\begin{pmatrix}1&-1&0\\1&0&0\\0&0&1\end{pmatrix}.
  ```

  It sends the M point {math}`\tilde q=(1/2,0,0)` to
  {math}`(\tilde R^{-1})^{\mathsf{T}}\tilde q=(0,1/2,0)`, another M point,
  while {math}`\tilde R\tilde q=(1/2,1/2,0)` is {math}`\sqrt3` times as long as
  {math}`\mathbf{q}` and is not a rotated {math}`\mathbf{q}`.
- {math}`I_3` is the {math}`3\times3` identity matrix and {math}`I_{3n_a}` the
  {math}`3n_a\times3n_a` identity matrix.
- {math}`\Delta(\mathbf{r})` is 1 when {math}`\mathbf{r}=\mathbf{r}(l)` for some
  cell {math}`l`, and 0 otherwise.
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
convention, called D-type, is described in the appendix on
{ref}`the D-type dynamical matrix <phirreps_d_type>`. The module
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
:label: phirreps_v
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

A space-group operation {math}`\mathrm{S}` sends a phonon mode at
{math}`\mathbf{q}` to a mode at {math}`\mathrm{R}\mathbf{q}` with the same
frequency. This section derives this in three steps.

1. {math}`\mathrm{S}` applied to the displacement field of a mode at
   {math}`\mathbf{q}` gives a mode at {math}`\mathrm{R}\mathbf{q}`. Its
   eigenvector is {math}`\mathbf{e}^{\mathrm{C}}(\mathbf{q})` multiplied by a
   {math}`3n_a\times3n_a` matrix {math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})`
   (Eq. {eq}`phirreps_gamma`).
2. {math}`\mathrm{S}` does not change the potential energy, so the force
   constants transform with {math}`\mathrm{R}` (Eq. {eq}`phirreps_fc_rotation`).
3. The dynamical matrices at {math}`\mathbf{q}` and {math}`\mathrm{R}\mathbf{q}`
   are therefore related through {math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})`
   (Eq. {eq}`phirreps_dc_rotation`), and the eigenvector of step 1 has the same
   eigenvalue as {math}`\mathbf{e}^{\mathrm{C}}(\mathbf{q})`.

The last subsection compares these eigenvectors with those that a
diagonalization of {math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})` returns.

### Displacement field of a mode

A space-group operation {math}`\mathrm{S}=\{\mathrm{R}|\tau\}` moves the atom at
{math}`\mathbf{r}` to {math}`\mathrm{S}\mathbf{r}` and rotates its displacement
by {math}`\mathrm{R}`. It sends a displacement field {math}`\mathbf{u}` to the
field {math}`\mathbf{u}'` with
{math}`\mathbf{u}'(\mathrm{S}\mathbf{r})=\mathrm{R}\,\mathbf{u}(\mathbf{r})`.
Let {math}`\mathrm{S}` send atom {math}`j'` in cell {math}`l'` to atom
{math}`j=\sigma_{\mathrm{S}}(j')` in cell {math}`l`, so that
{math}`\mathrm{S}\mathbf{r}(j'l')=\mathbf{r}(jl)`. For the mode with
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

### Force constants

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

### Dynamical matrix at {math}`\mathrm{R}\mathbf{q}`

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
=\mathbf{q}\cdot\bigl[\mathbf{r}(k'l_b)-\mathbf{r}(j'l_a)\bigr].
```

The sum over {math}`l''` is a sum over {math}`l_b`, and by the
lattice periodicity of the force constants, {math}`l_a` can be moved to cell 0.
Therefore

```{math}
D^{\mathrm{C}}(jk,\mathrm{R}\mathbf{q})
=\mathrm{R}\,D^{\mathrm{C}}(j'k',\mathbf{q})\,\mathrm{R}^{\mathsf{T}}.
```

By Eq. {eq}`phirreps_gamma`, these equations for all {math}`j` and {math}`k`
are

```{math}
:label: phirreps_dc_rotation
D^{\mathrm{C}}(\mathrm{R}\mathbf{q})
=\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\,D^{\mathrm{C}}(\mathbf{q})\,
\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})^\dagger.
```

### Eigenvectors at {math}`\mathrm{R}\mathbf{q}`

The vector
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
is an eigenvector of {math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})` with the same
eigenvalue {math}`\omega_\nu^2`. A diagonalization of
{math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})` also returns eigenvectors with
this eigenvalue, but they are not always equal to
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`,
because the eigenvalue equation of {math}`D^{\mathrm{C}}(\mathrm{R}\mathbf{q})`
does not determine its eigenvectors uniquely, in the following two ways.

- When no other band has the eigenvalue {math}`\omega_\nu^2`, the eigenvector
  is determined up to a factor {math}`e^{i\phi}` common to all its components.
- When {math}`d` bands have the eigenvalue {math}`\omega_\nu^2`, any
  orthonormal basis of the {math}`d`-dimensional space of their eigenvectors
  can be returned.

In both cases,

```{math}
\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})
=\sum_{\nu'}\mathbf{e}^{\mathrm{C}}_{\nu'}(\mathrm{R}\mathbf{q})\,W_{\nu'\nu},
```

where {math}`\nu'` runs over the {math}`d` bands with the eigenvalue
{math}`\omega_\nu^2` and {math}`W` is a {math}`d\times d` unitary matrix. In the
first case, {math}`d=1` and {math}`W=e^{i\phi}`.

(phirreps_time_reversal)=
## Time reversal

The complex-conjugation operator {math}`\Theta` of {ref}`phirreps_notation`
acts on an eigenvector as

```{math}
:label: phirreps_theta
\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})^*.
```

Taking the complex conjugate of Eq. {eq}`phirreps_dc` gives

```{math}
:label: phirreps_dc_tr
D^{\mathrm{C}}(\mathbf{q})^*=D^{\mathrm{C}}(-\mathbf{q}).
```

Take the complex conjugate of the eigenvalue equation
{math}`D^{\mathrm{C}}(\mathbf{q})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})=\omega_\nu^2\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`.
From Eqs. {eq}`phirreps_theta` and {eq}`phirreps_dc_tr`,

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
:label: phirreps_mode_displacement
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
:label: phirreps_mode_backward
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
\exp\bigl(i[-(-\mathbf{q})\cdot\mathbf{r}(jl)+\omega_\nu t]\bigr)\Bigr]\\
&=m_j^{-1/2}\Bigl[
\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})
\exp\bigl(i[(-\mathbf{q})\cdot\mathbf{r}(jl)-\omega_\nu t]\bigr)
+\bigl[\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(j,\mathbf{q})\bigr]^*
\exp\bigl(i[-(-\mathbf{q})\cdot\mathbf{r}(jl)+\omega_\nu t]\bigr)\Bigr].
\end{aligned}
```

Comparison of Eqs. {eq}`phirreps_mode_displacement` and
{eq}`phirreps_mode_backward` shows that {math}`\mathbf{u}_\nu(jl,-t)` is the
displacement of a normal mode at {math}`-\mathbf{q}` with the frequency
{math}`\omega_\nu` and the eigenvector
{math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` of
{math}`D^{\mathrm{C}}(-\mathbf{q})` in Eq. {eq}`phirreps_theta_eigen`. Running
the motion of mode {math}`\nu` at {math}`\mathbf{q}` backward in time gives the
motion of this mode at {math}`-\mathbf{q}`. For this reason {math}`\Theta` is
called time reversal.

(phirreps_representative_operations)=
## Representative operations

The lattice translations {math}`\{\mathrm{E}|\mathbf{r}(l)\}` form a subgroup
{math}`\mathcal{T}` of the space group {math}`\mathcal{G}`. The space group is
the union of the cosets of {math}`\mathcal{T}`,

```{math}
\mathcal{G}=\bigcup_i\mathcal{T}\,\{\mathrm{R}_i|\tau_i\},
```

where each coset consists of the operations with one rotation
{math}`\mathrm{R}_i`. This page calls the coset representatives
{math}`\{\mathrm{R}_i|\tau_i\}` the representative operations. By Eq.
{eq}`phirreps_gamma`, a lattice translation multiplies an eigenvector by an
overall phase. As a result, the representative operations are enough to
determine the irreducible subspaces.

The product of two representative operations {math}`\{\mathrm{R}_1|\tau_1\}`
and {math}`\{\mathrm{R}_2|\tau_2\}` is

```{math}
:label: phirreps_product
\{\mathrm{R}_1|\tau_1\}\{\mathrm{R}_2|\tau_2\}
=\{\mathrm{R}_1\mathrm{R}_2|\mathrm{R}_1\tau_2+\tau_1\}
=\{\mathrm{E}|\mathbf{r}(l)\}\,\{\mathrm{R}_1\mathrm{R}_2|\tau_3\},
```

where {math}`\{\mathrm{R}_1\mathrm{R}_2|\tau_3\}` is the representative
operation with the rotation {math}`\mathrm{R}_1\mathrm{R}_2`.

(phirreps_little_group_of_q)=
## Little group of {math}`\mathbf{q}`

### Definition with time reversal

A crystal is unchanged by every operation
{math}`\mathrm{S}=\{\mathrm{R}|\tau\}` of its space group. The irreducible
representations on this page act on the eigenvectors of
{math}`D^{\mathrm{C}}(\mathbf{q})`, that is, on the modes at one q-point. These
representations therefore need only the operations that send an eigenvector at
{math}`\mathbf{q}` to an eigenvector at {math}`\mathbf{q}+\mathbf{G}`, where
{math}`\mathbf{G}` is a reciprocal lattice vector. In the usual definition, which does not include
time reversal, the little group of {math}`\mathbf{q}` is the set of these
operations,

```{math}
\{\mathrm{S}=\{\mathrm{R}|\tau\}\mid\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}\}.
```

An element of this set is written {math}`\mathrm{S}_{\mathbf{q}}`. The vector
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S}_{\mathbf{q}})\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
of Eq. {eq}`phirreps_gamma` is an eigenvector of
{math}`D^{\mathrm{C}}(\mathbf{q}+\mathbf{G})` (Eq.
{eq}`phirreps_dc_rotation`). Combined with the phase shift
{math}`V(\mathbf{G})`, the vector

```{math}
V(\mathbf{G})\,\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S}_{\mathbf{q}})\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})
```

is an eigenvector of {math}`D^{\mathrm{C}}(\mathbf{q})` (Eq.
{eq}`phirreps_ec_shift`).

A crystal without magnetic order is also unchanged by the time reversal
{math}`\Theta` ({ref}`phirreps_time_reversal`). The operation that applies
{math}`\Theta` first and {math}`\mathrm{S}` second is written
{math}`\mathrm{S}\Theta` and is called the product of {math}`\mathrm{S}` and
{math}`\Theta`. The crystal is unchanged by {math}`\mathrm{S}\Theta`, because it
is unchanged by {math}`\Theta` and by {math}`\mathrm{S}`. The symmetry group of
the crystal consists of the space-group operations {math}`\mathrm{S}` and the
products {math}`\mathrm{S}\Theta`, and it is called a grey group.

On this page, the little group of {math}`\mathbf{q}` is the set of the elements
of the grey group that send an eigenvector at {math}`\mathbf{q}` to an
eigenvector at {math}`\mathbf{q}+\mathbf{G}`. For a product
{math}`\mathrm{S}^\star\Theta` in the little group, where
{math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}`, the vector
{math}`\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})` is an eigenvector of
{math}`D^{\mathrm{C}}(-\mathbf{q})` (Eq. {eq}`phirreps_theta_eigen`), and
{math}`\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star)\,\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})`
is an eigenvector of {math}`D^{\mathrm{C}}(\mathrm{R}(-\mathbf{q}))` (Eq.
{eq}`phirreps_dc_rotation`). In addition to the operations
{math}`\mathrm{S}_{\mathbf{q}}`, the little group therefore contains a product
{math}`\mathrm{S}^\star\Theta` exactly when {math}`\mathrm{S}^\star` is in the
set

```{math}
\{\mathrm{S}^\star=\{\mathrm{R}|\tau\}\mid\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}\}.
```

{math}`\mathrm{S}^\star` need not be one of the operations
{math}`\mathrm{S}_{\mathbf{q}}`, and the set can be empty. Combined with the
phase shift {math}`V(\mathbf{G})`, the vector

```{math}
V(\mathbf{G})\,\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star)\,\Theta\,\mathbf{e}^{\mathrm{C}}_\nu(\mathbf{q})
```

is an eigenvector of {math}`D^{\mathrm{C}}(\mathbf{q})` (Eq.
{eq}`phirreps_ec_shift`).

On the line K–Γ of ZnO, for example, the two-fold screw rotation about the c
axis has the rotation {math}`\mathrm{R}` with
{math}`\mathrm{R}\mathbf{q}=-\mathbf{q}`. This operation satisfies
the condition on {math}`\mathrm{S}^\star`, but not the condition on
{math}`\mathrm{S}_{\mathbf{q}}`.

(phirreps_gq_aq)=
### Unitary operations {math}`\mathcal{G}_{\mathbf{q}}` and antiunitary operations {math}`\mathcal{A}_{\mathbf{q}}`

The representative operations in the little group form the two sets

```{math}
:label: phirreps_little_group
\mathcal{G}_{\mathbf{q}}
=\{\mathrm{S}_{\mathbf{q}}\mid\mathrm{R}\mathbf{q}=\mathbf{q}+\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}\},
```

```{math}
:label: phirreps_little_group_anti
\mathcal{A}_{\mathbf{q}}
=\{\mathrm{S}^\star\Theta\mid\mathrm{R}(-\mathbf{q})=\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta}\},
```

where {math}`\mathrm{R}` is the rotation of {math}`\mathrm{S}_{\mathbf{q}}` or
{math}`\mathrm{S}^\star`, and {math}`\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}` and
{math}`\mathbf{G}_{\mathrm{S}^\star\Theta}` are reciprocal lattice vectors. On
the rest of this page, {math}`\mathrm{S}_{\mathbf{q}}` is an element of
{math}`\mathcal{G}_{\mathbf{q}}`, {math}`\mathrm{S}^\star\Theta` is an element
of {math}`\mathcal{A}_{\mathbf{q}}`, and {math}`\mathrm{S}` without a subscript
or a star is any space-group operation. Numbered operations follow the same
rule: {math}`\mathrm{S}_1` is an element of {math}`\mathcal{G}_{\mathbf{q}}`,
and {math}`\mathrm{S}_1^\star\Theta` is an element of
{math}`\mathcal{A}_{\mathbf{q}}`. The elements of
{math}`\mathcal{G}_{\mathbf{q}}` are called unitary operations. The elements of
{math}`\mathcal{A}_{\mathbf{q}}` include the complex conjugation {math}`\Theta`
(Eq. {eq}`phirreps_theta`), and they are called antiunitary operations.

For one element {math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, every
element of {math}`\mathcal{A}_{\mathbf{q}}` is, up to a lattice translation, the
product of {math}`\mathrm{S}^\star\Theta` and an element of
{math}`\mathcal{G}_{\mathbf{q}}`,

```{math}
\mathcal{A}_{\mathbf{q}}
=\{\mathrm{S}^\star\mathrm{S}_{\mathbf{q}}\Theta\mid\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}\}.
```

The reason is as follows. For the space-group operation {math}`\mathrm{S}'` of
another element of {math}`\mathcal{A}_{\mathbf{q}}`, the operation
{math}`(\mathrm{S}^\star)^{-1}\mathrm{S}'` sends {math}`\mathbf{q}` to
{math}`\mathbf{q}+\mathbf{G}`, and it is therefore in
{math}`\mathcal{G}_{\mathbf{q}}` up to a lattice translation. The number of
elements {math}`|\mathcal{A}_{\mathbf{q}}|` is therefore
{math}`|\mathcal{G}_{\mathbf{q}}|` when {math}`\mathcal{A}_{\mathbf{q}}` is not
empty, and zero otherwise.

Examples of {math}`\mathrm{S}^\star` are as follows.

- In a crystal with inversion, the inversion satisfies the condition on
  {math}`\mathrm{S}^\star` at every q-point, and
  {math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|`.
- At a q-point with {math}`-\mathbf{q}=\mathbf{q}+\mathbf{G}`, the identity
  satisfies the condition on {math}`\mathrm{S}^\star`, and
  {math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|`. These are the
  q-points at which every component of {math}`\tilde q` is 0 or 1/2 up to an
  integer, such as {math}`\Gamma`.
- ZnO has no inversion, and no operation of its space group reverses the c axis.
  Therefore {math}`\tilde q_3` does not change, and
  {math}`\mathcal{A}_{\mathbf{q}}` is empty unless {math}`\tilde q_3` is 0 or 1/2
  up to an integer. At {math}`\tilde q_3=0` and 1/2, the two-fold screw rotation
  about the c axis satisfies the condition on {math}`\mathrm{S}^\star`, as on the
  lines K–Γ and A–L.

Time reversal can make more bands degenerate than the space-group operations
alone do. The subsection on {ref}`phirreps_antiunitary` shows when this happens
at the q-points where {math}`\mathcal{G}_{\mathbf{q}}` has only the identity.
The section on {ref}`phirreps_corepresentations` treats the other q-points.

(phirreps_representation_matrix)=
## Representation matrices of the little group

This section gives the matrices {math}`T(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)` of the operations of the little group, their
products, and their elements. The following sections use these matrices to find
which bands must have the same frequency.

### Action on the eigenvectors

An operation {math}`\mathrm{S}_{\mathbf{q}}` sends an eigenvector at
{math}`\mathbf{q}` to an eigenvector at
{math}`\mathbf{q}+\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}`, and
{math}`V(\mathbf{G})` turns it into an eigenvector at {math}`\mathbf{q}` (Eq.
{eq}`phirreps_ec_shift`). {math}`\mathrm{S}_{\mathbf{q}}` therefore acts on an
eigenvector as

```{math}
:label: phirreps_t
T(\mathbf{q},\mathrm{S}_{\mathbf{q}})=V(\mathbf{G}_{\mathrm{S}_{\mathbf{q}}})\,\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S}_{\mathbf{q}}).
```

For an operation {math}`\mathrm{S}^\star\Theta`, {math}`\Theta` sends an
eigenvector at {math}`\mathbf{q}` to one at {math}`-\mathbf{q}` (Eq.
{eq}`phirreps_theta_eigen`), {math}`\mathrm{S}^\star` sends it to one at
{math}`\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta}`, and
{math}`V(\mathbf{G})` turns it into an eigenvector at {math}`\mathbf{q}`.
{math}`\mathrm{S}^\star\Theta` therefore acts on an eigenvector as
{math}`T(\mathbf{q},\mathrm{S}^\star\Theta)\Theta`, where

```{math}
:label: phirreps_t_anti
T(\mathbf{q},\mathrm{S}^\star\Theta)=V(\mathbf{G}_{\mathrm{S}^\star\Theta})\,
\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star).
```

The same equations with another wave vector in place of {math}`\mathbf{q}`
define {math}`T` at that wave vector. On the rest of this page,
{math}`\mathbf{q}` is fixed, and {math}`T(\mathrm{S})` is short for
{math}`T(\mathbf{q},\mathrm{S})`.

The {math}`\Theta` in the argument of {math}`T(\mathrm{S}^\star\Theta)` shows
that {math}`\mathrm{S}^\star` sends {math}`-\mathbf{q}`, not {math}`\mathbf{q}`,
to {math}`\mathbf{q}+\mathbf{G}`, so that {math}`T(\mathrm{S}^\star\Theta)` is
built with {math}`\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}^\star)` (Eq.
{eq}`phirreps_t_anti`). {math}`T(\mathrm{S}^\star\Theta)` is a matrix and does not
take the complex conjugate; the action of {math}`\mathrm{S}^\star\Theta` is
{math}`T(\mathrm{S}^\star\Theta)\Theta`, with the operator {math}`\Theta`
outside the argument.

The matrices {math}`T(\mathrm{S}_{\mathbf{q}})` and
{math}`T(\mathrm{S}^\star\Theta)` are unitary. The operations
{math}`\mathrm{S}_{\mathbf{q}}` and {math}`\mathrm{S}^\star\Theta` act on an
eigenvector {math}`\mathbf{e}` and on a {math}`3n_a\times3n_a` matrix
{math}`M` as

```{math}
:label: phirreps_t_action
\begin{aligned}
\mathrm{S}_{\mathbf{q}}&:\quad
\mathbf{e}\mapsto T(\mathrm{S}_{\mathbf{q}})\,\mathbf{e},
&\quad
M&\mapsto T(\mathrm{S}_{\mathbf{q}})\,M\,T(\mathrm{S}_{\mathbf{q}})^\dagger,\\
\mathrm{S}^\star\Theta&:\quad
\mathbf{e}\mapsto T(\mathrm{S}^\star\Theta)\,\mathbf{e}^*,
&\quad
M&\mapsto T(\mathrm{S}^\star\Theta)\,M^*\,T(\mathrm{S}^\star\Theta)^\dagger.
\end{aligned}
```

The dynamical matrix is unchanged by {math}`\mathrm{S}_{\mathbf{q}}` and
{math}`\mathrm{S}^\star\Theta`,

```{math}
:label: phirreps_t_invariance
D^{\mathrm{C}}(\mathbf{q})=T(\mathrm{S}_{\mathbf{q}})\,D^{\mathrm{C}}(\mathbf{q})\,T(\mathrm{S}_{\mathbf{q}})^\dagger,
\qquad
D^{\mathrm{C}}(\mathbf{q})=T(\mathrm{S}^\star\Theta)\,D^{\mathrm{C}}(\mathbf{q})^*\,T(\mathrm{S}^\star\Theta)^\dagger.
```

### Products

This subsection gives the product of two elements of the little group. The
first element is {math}`\mathrm{S}_1\in\mathcal{G}_{\mathbf{q}}` or
{math}`\mathrm{S}_1^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, and the second is
{math}`\mathrm{S}_2\in\mathcal{G}_{\mathbf{q}}` or
{math}`\mathrm{S}_2^\star\Theta\in\mathcal{A}_{\mathbf{q}}`. {math}`\Theta`
commutes with every space-group operation, and {math}`\Theta^2` is the
identity. By Eq. {eq}`phirreps_product`, the products of the two elements are
therefore

```{math}
\begin{aligned}
\mathrm{S}_1\mathrm{S}_2&=\{\mathrm{E}|\mathbf{r}(l)\}\,\mathrm{S}_3,
&\qquad
\mathrm{S}_1(\mathrm{S}_2^\star\Theta)
&=\{\mathrm{E}|\mathbf{r}(l)\}\,\mathrm{S}_3^\star\Theta,\\
(\mathrm{S}_1^\star\Theta)\mathrm{S}_2
&=\{\mathrm{E}|\mathbf{r}(l)\}\,\mathrm{S}_3^\star\Theta,
&\qquad
(\mathrm{S}_1^\star\Theta)(\mathrm{S}_2^\star\Theta)
&=\{\mathrm{E}|\mathbf{r}(l)\}\,\mathrm{S}_3,
\end{aligned}
```

where the rotation of {math}`\mathrm{S}_3` or {math}`\mathrm{S}_3^\star` is
the product of the rotations of the two space-group operations. The product of
two elements of the little group is thus {math}`\{\mathrm{E}|\mathbf{r}(l)\}`
times {math}`\mathrm{S}_3` or {math}`\mathrm{S}_3^\star\Theta`, and
{math}`\mathrm{S}_3` or {math}`\mathrm{S}_3^\star\Theta` is again an element of
the little group. With the rotations {math}`\mathrm{R}_1`, {math}`\mathrm{R}_2`
of {math}`\mathrm{S}_1`, {math}`\mathrm{S}_2` and {math}`\mathrm{R}_1^\star`,
{math}`\mathrm{R}_2^\star` of {math}`\mathrm{S}_1^\star`,
{math}`\mathrm{S}_2^\star`, and the reciprocal lattice vectors
{math}`\mathbf{G}_1` and {math}`\mathbf{G}_2` in the conditions of Eqs.
{eq}`phirreps_little_group` and {eq}`phirreps_little_group_anti`, the four
products above give, in the same order,

```{math}
:label: phirreps_product_rotation
\begin{aligned}
\mathrm{R}_1\mathrm{R}_2\mathbf{q}
&=\mathrm{R}_1(\mathbf{q}+\mathbf{G}_2)
=\mathbf{q}+\mathbf{G}_1+\mathrm{R}_1\mathbf{G}_2,
&\qquad
\mathrm{R}_1\mathrm{R}_2^\star(-\mathbf{q})
&=\mathrm{R}_1(\mathbf{q}+\mathbf{G}_2)
=\mathbf{q}+\mathbf{G}_1+\mathrm{R}_1\mathbf{G}_2,\\
\mathrm{R}_1^\star\mathrm{R}_2(-\mathbf{q})
&=\mathrm{R}_1^\star(-\mathbf{q}-\mathbf{G}_2)
=\mathbf{q}+\mathbf{G}_1-\mathrm{R}_1^\star\mathbf{G}_2,
&\qquad
\mathrm{R}_1^\star\mathrm{R}_2^\star\bigl(-(-\mathbf{q})\bigr)
&=\mathrm{R}_1^\star\bigl(-(\mathbf{q}+\mathbf{G}_2)\bigr)
=\mathbf{q}+\mathbf{G}_1-\mathrm{R}_1^\star\mathbf{G}_2.
\end{aligned}
```

On this page, a product of two elements in the argument of {math}`T` or
{math}`\Gamma` denotes {math}`\mathrm{S}_3` or
{math}`\mathrm{S}_3^\star\Theta`, without
{math}`\{\mathrm{E}|\mathbf{r}(l)\}`. By Eq. {eq}`phirreps_gamma`,
{math}`\{\mathrm{E}|\mathbf{r}(l)\}` multiplies an eigenvector at
{math}`\mathbf{q}` by {math}`c=e^{-i\mathbf{q}\cdot\mathbf{r}(l)}`. When the
first factor is in {math}`\mathcal{G}_{\mathbf{q}}`,

```{math}
:label: phirreps_product_phase
T(\mathrm{S}_1)T(\mathrm{S}_2)=c\,T(\mathrm{S}_3),
```

```{math}
:label: phirreps_product_phase_theta
T(\mathrm{S}_1)T(\mathrm{S}_2^\star\Theta)=c\,T(\mathrm{S}_3^\star\Theta).
```

When the first factor is in {math}`\mathcal{A}_{\mathbf{q}}`, the actions of
Eq. {eq}`phirreps_t_action`, written with {math}`\Theta` of Eq.
{eq}`phirreps_theta`, give

```{math}
:label: phirreps_product_phase_anti
T(\mathrm{S}_1^\star\Theta)\,\Theta\,T(\mathrm{S}_2)
=T(\mathrm{S}_1^\star\Theta)T(\mathrm{S}_2)^*\,\Theta
=c\,T(\mathrm{S}_3^\star\Theta)\,\Theta,
```

```{math}
:label: phirreps_product_phase_anti_theta
T(\mathrm{S}_1^\star\Theta)\,\Theta\,T(\mathrm{S}_2^\star\Theta)\,\Theta
=T(\mathrm{S}_1^\star\Theta)T(\mathrm{S}_2^\star\Theta)^*
=c\,T(\mathrm{S}_3).
```

{math}`\Theta` is antilinear and is not a matrix ({ref}`phirreps_notation`). A
derivation with an operation {math}`\mathrm{S}^\star\Theta` therefore starts
with the matrix and {math}`\Theta` together,
{math}`T(\mathrm{S}^\star\Theta)\Theta`, and moves {math}`\Theta` past a matrix
with {math}`\Theta T=T^*\Theta`. {math}`\Theta` may cancel out of the result,
but it often leaves a complex conjugate behind, such as
{math}`T(\mathrm{S}_2)^*` in Eq. {eq}`phirreps_product_phase_anti` and
{math}`M^*` in Eq. {eq}`phirreps_t_action`.

The complex conjugate of {math}`T` is the matrix at {math}`-\mathbf{q}`.
{math}`\mathrm{R}` and {math}`\Delta` in Eq. {eq}`phirreps_gamma` are real, so
that
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})^*=\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S})`,
and {math}`V(\mathbf{G})^*=V(-\mathbf{G})` by Eq. {eq}`phirreps_v`. For
{math}`\mathrm{S}_2\in\mathcal{G}_{\mathbf{q}}`,
{math}`\mathrm{R}_2(-\mathbf{q})=-\mathbf{q}-\mathbf{G}_{\mathrm{S}_2}`, and
Eq. {eq}`phirreps_t` with {math}`-\mathbf{q}` in place of {math}`\mathbf{q}`
gives

```{math}
T(\mathbf{q},\mathrm{S}_2)^*
=V(-\mathbf{G}_{\mathrm{S}_2})\,\Gamma^{\mathrm{C},-\mathbf{q}}(\mathrm{S}_2)
=T(-\mathbf{q},\mathrm{S}_2).
```

Moving {math}`\Theta` to the right of {math}`T(\mathrm{S}_2)` in Eq.
{eq}`phirreps_product_phase_anti` thus turns an eigenvector at
{math}`\mathbf{q}` into one at {math}`-\mathbf{q}`, and
{math}`T(\mathbf{q},\mathrm{S}_2)` into {math}`T(-\mathbf{q},\mathrm{S}_2)`.

### Matrix elements

This subsection writes the elements of the matrices
{math}`T(\mathrm{S}_{\mathbf{q}})` and {math}`T(\mathrm{S}^\star\Theta)`. With
{math}`\mathrm{S}_{\mathbf{q}}=\{\mathrm{R}|\tau\}` and
{math}`\mathrm{S}^\star=\{\mathrm{R}^\star|\tau^\star\}`, substituting Eqs.
{eq}`phirreps_v` and {eq}`phirreps_gamma` into Eqs. {eq}`phirreps_t` and
{eq}`phirreps_t_anti` gives

```{math}
\begin{aligned}
T(\mathrm{S}_{\mathbf{q}})_{j\alpha,j'\beta}
&=\mathrm{R}_{\alpha\beta}\,
\exp\bigl(i\,[\mathbf{G}_{\mathrm{S}_{\mathbf{q}}}\cdot\mathbf{r}_{j0}
-(\mathbf{q}+\mathbf{G}_{\mathrm{S}_{\mathbf{q}}})\cdot\tau]\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}_{\mathbf{q}}\mathbf{r}_{j'0}),\\
T(\mathrm{S}^\star\Theta)_{j\alpha,j'\beta}
&=\mathrm{R}^\star_{\alpha\beta}\,
\exp\bigl(i\,[\mathbf{G}_{\mathrm{S}^\star\Theta}\cdot\mathbf{r}_{j0}
-(\mathbf{q}+\mathbf{G}_{\mathrm{S}^\star\Theta})\cdot\tau^\star]\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}^\star\mathbf{r}_{j'0}).
\end{aligned}
```

In crystallographic coordinates, the reciprocal lattice vectors are

```{math}
\tilde G_{\mathrm{S}_{\mathbf{q}}}=(\tilde R^{-1})^{\mathsf{T}}\tilde q-\tilde q,
\qquad
\tilde G_{\mathrm{S}^\star\Theta}=-(\tilde R^{\star-1})^{\mathsf{T}}\tilde q-\tilde q,
```

and the phase of the element that sends atom {math}`j'` to atom
{math}`j=\sigma_{\mathrm{S}}(j')`, where {math}`\mathrm{S}` is
{math}`\mathrm{S}_{\mathbf{q}}` or {math}`\mathrm{S}^\star`, is

```{math}
:label: phirreps_phase
\exp\bigl(2\pi i\,[\tilde G\cdot x_j-(\tilde q+\tilde G)\cdot t]\bigr),
```

with {math}`\tilde G` and {math}`t` of {math}`\mathrm{S}_{\mathbf{q}}` or
{math}`\mathrm{S}^\star`. With
{math}`\mathbf{r}_{j0}=\mathrm{S}\mathbf{r}_{j'0}-\mathbf{r}(l)`, the elements
are also written as

```{math}
:label: phirreps_t_elements
\begin{aligned}
T(\mathrm{S}_{\mathbf{q}})_{j\alpha,j'\beta}
&=\mathrm{R}_{\alpha\beta}\,
\exp\bigl(-i\,\mathbf{q}\cdot(\mathrm{S}_{\mathbf{q}}\mathbf{r}_{j'0}-\mathbf{r}_{j'0})\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}_{\mathbf{q}}\mathbf{r}_{j'0}),\\
T(\mathrm{S}^\star\Theta)_{j\alpha,j'\beta}
&=\mathrm{R}^\star_{\alpha\beta}\,
\exp\bigl(-i\,\mathbf{q}\cdot(\mathrm{S}^\star\mathbf{r}_{j'0}+\mathbf{r}_{j'0})\bigr)\,
\Delta(\mathbf{r}_{j0}-\mathrm{S}^\star\mathbf{r}_{j'0}).
\end{aligned}
```

(phirreps_invariant_subspaces)=
## Subspaces closed under {math}`\mathcal{G}_{\mathbf{q}}`

This section considers only the unitary operations, the elements of
{math}`\mathcal{G}_{\mathbf{q}}`, and defines three things: the subspace
spanned by eigenvectors at {math}`\mathbf{q}`, the condition that the subspace
is closed under {math}`\mathcal{G}_{\mathbf{q}}`, and the condition that it is
irreducible. The antiunitary operations of {math}`\mathcal{A}_{\mathbf{q}}` are
set aside here and are added in the next section.

### Result of {math}`\mathrm{S}_{\mathbf{q}}` as a linear combination of eigenvectors

By Eq. {eq}`phirreps_t_action`, an operation {math}`\mathrm{S}_{\mathbf{q}}`
sends an eigenvector {math}`\mathbf{e}` at {math}`\mathbf{q}` to
{math}`T(\mathrm{S}_{\mathbf{q}})\mathbf{e}`. Written in blocks of three
components, one block {math}`\mathbf{e}(j)` for each atom {math}`j`,
{math}`T(\mathrm{S}_{\mathbf{q}})` moves the block of atom {math}`j'` to atom
{math}`j=\sigma_{\mathrm{S}}(j')`, rotates it by {math}`\mathrm{R}`, and
multiplies it by a phase factor {math}`\phi_j`
(Eqs. {eq}`phirreps_gamma` and {eq}`phirreps_t`):

```{math}
\mathbf{e}=
\begin{pmatrix}
\mathbf{e}(1)\\ \mathbf{e}(2)\\ \vdots\\ \mathbf{e}(n_a)
\end{pmatrix}
\;\mapsto\;
T(\mathrm{S}_{\mathbf{q}})\mathbf{e}=
\begin{pmatrix}
\phi_1\,\mathrm{R}\,\mathbf{e}(\sigma_{\mathrm{S}}^{-1}(1))\\
\phi_2\,\mathrm{R}\,\mathbf{e}(\sigma_{\mathrm{S}}^{-1}(2))\\
\vdots\\
\phi_{n_a}\,\mathrm{R}\,\mathbf{e}(\sigma_{\mathrm{S}}^{-1}(n_a))
\end{pmatrix}.
```

The {math}`3n_a` eigenvectors at {math}`\mathbf{q}` are orthonormal, so the
result is always a linear combination of them. It can, however, be a linear
combination of only {math}`d<3n_a` of them.

(phirreps_span)=
### Subspace spanned by eigenvectors

Orthonormal eigenvectors {math}`\mathbf{e}_1,\ldots,\mathbf{e}_d` of
{math}`D^{\mathrm{C}}(\mathbf{q})` are put side by side as the columns of a
{math}`3n_a\times d` matrix,

```{math}
U=[\mathbf{e}_1,\mathbf{e}_2,\ldots,\mathbf{e}_d].
```

All linear combinations of the columns of {math}`U` form a {math}`d`-dimensional
subspace. This subspace is called the span of {math}`U` and is written

```{math}
\operatorname{span}U=\bigl\{\,U\boldsymbol{\alpha}
=\alpha_1\mathbf{e}_1+\alpha_2\mathbf{e}_2+\cdots+\alpha_d\mathbf{e}_d
\bigm|\boldsymbol{\alpha}\in\mathbb{C}^d\,\bigr\},
```

where {math}`\boldsymbol{\alpha}=(\alpha_1,\ldots,\alpha_d)^{\mathsf{T}}` is a
column vector of complex numbers. The columns of {math}`U` are orthonormal,
{math}`U^\dagger U=I_d`, so each vector {math}`\mathbf{v}` of
{math}`\operatorname{span}U` is {math}`U\boldsymbol{\alpha}` with exactly one
{math}`\boldsymbol{\alpha}`, namely {math}`\boldsymbol{\alpha}=U^\dagger\mathbf{v}`.
The vectors {math}`\mathbf{e}_1,\ldots,\mathbf{e}_d` are therefore called an
orthonormal basis of {math}`\operatorname{span}U`. The matrix {math}`U` is also
called an orthonormal basis of {math}`\operatorname{span}U`.

### Closed subspaces and their representation

Suppose that, for every
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}` and every
{math}`k=1,\ldots,d`, the vector
{math}`T(\mathrm{S}_{\mathbf{q}})\,\mathbf{e}_k` is in
{math}`\operatorname{span}U`, that is, a linear combination of
{math}`\mathbf{e}_1,\ldots,\mathbf{e}_d`. Then {math}`\operatorname{span}U` is
said to be closed under {math}`\mathcal{G}_{\mathbf{q}}`. The coefficients of
these linear combinations form a {math}`d\times d` matrix
{math}`\Gamma_U(\mathrm{S}_{\mathbf{q}})`,

```{math}
T(\mathrm{S}_{\mathbf{q}})\,\mathbf{e}_k
=\sum_{l=1}^{d}\mathbf{e}_l\,\Gamma_U(\mathrm{S}_{\mathbf{q}})_{lk},
\qquad k=1,\ldots,d,
```

or, in matrix form,
{math}`T(\mathrm{S}_{\mathbf{q}})U=U\,\Gamma_U(\mathrm{S}_{\mathbf{q}})`. Such a
subspace is also called invariant under {math}`\mathcal{G}_{\mathbf{q}}`.
Multiplying by {math}`U^\dagger` from the left gives

```{math}
:label: phirreps_gamma_u
\Gamma_U(\mathrm{S}_{\mathbf{q}})=U^\dagger T(\mathrm{S}_{\mathbf{q}})U.
```

For {math}`\mathrm{S}_1` and {math}`\mathrm{S}_2` in
{math}`\mathcal{G}_{\mathbf{q}}`,
{math}`T(\mathrm{S}_2)U=U\,\Gamma_U(\mathrm{S}_2)` and Eq.
{eq}`phirreps_product_phase` give

```{math}
\Gamma_U(\mathrm{S}_1)\Gamma_U(\mathrm{S}_2)
=U^\dagger T(\mathrm{S}_1)U\,\Gamma_U(\mathrm{S}_2)
=U^\dagger T(\mathrm{S}_1)T(\mathrm{S}_2)U
=c\,U^\dagger T(\mathrm{S}_3)U
=c\,\Gamma_U(\mathrm{S}_3).
```

These matrices therefore form a representation of
{math}`\mathcal{G}_{\mathbf{q}}` up to the phase factor {math}`c`.

### Irreducible subspaces

The representation is irreducible when no smaller nonzero subspace of
{math}`\operatorname{span}U` is closed under {math}`\mathcal{G}_{\mathbf{q}}`.
When the representation is irreducible, the bands of
{math}`\mathbf{e}_1,\ldots,\mathbf{e}_d` have the same frequency. By Eq.
{eq}`phirreps_t_invariance`, {math}`T(\mathrm{S}_{\mathbf{q}})` commutes with
{math}`D^{\mathrm{C}}(\mathbf{q})`, so it does not change the eigenvalue of an
eigenvector:

```{math}
D^{\mathrm{C}}(\mathbf{q})\,T(\mathrm{S}_{\mathbf{q}})\mathbf{e}_k
=T(\mathrm{S}_{\mathbf{q}})\,D^{\mathrm{C}}(\mathbf{q})\mathbf{e}_k
=\omega_k^2\,T(\mathrm{S}_{\mathbf{q}})\mathbf{e}_k.
```

Let {math}`U_1` consist of the columns of {math}`U` with one eigenvalue
{math}`\omega^2`. {math}`T(\mathrm{S}_{\mathbf{q}})` sends them to eigenvectors
in {math}`\operatorname{span}U` with the same eigenvalue {math}`\omega^2`, that
is, to linear combinations of the columns of {math}`U_1`:

```{math}
T(\mathrm{S}_{\mathbf{q}})\,U_1=U_1\Gamma_{11}.
```

{ref}`phirreps_appendix_one_eigenvalue` derives this relation in block form.
{math}`\operatorname{span}U_1` is therefore closed under
{math}`\mathcal{G}_{\mathbf{q}}`. When the representation is irreducible,
{math}`\operatorname{span}U_1` cannot be smaller than
{math}`\operatorname{span}U`, so {math}`U_1=U`, and all columns of {math}`U`
have the eigenvalue {math}`\omega^2`.

When {math}`\mathcal{A}_{\mathbf{q}}` is not empty, time reversal can give two
such subspaces the same frequency. {ref}`phirreps_corepresentations` treats
this case.

(phirreps_corepresentations)=
## Representations with time reversal

In ZnO at {math}`\tilde q=(1/4,0,1/2)`, a calculation with only the operations
of {math}`\mathcal{G}_{\mathbf{q}}` gives 12 one-dimensional irreducible
subspaces, but the 12 bands form six pairs, as the triangle on the line A–L in
{numref}`fig_phirreps_zno_bands` shows. This section explains how time reversal
gives this degeneracy. The section assumes that {math}`\mathcal{A}_{\mathbf{q}}`
is not empty. Let {math}`U` be an orthonormal basis of an irreducible subspace
{math}`\operatorname{span}U` of {math}`\mathcal{G}_{\mathbf{q}}`
({ref}`phirreps_span`). An operation
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}` sends {math}`U` to

```{math}
:label: phirreps_u_bar
\bar U=T(\mathrm{S}^\star\Theta)\Theta U=T(\mathrm{S}^\star\Theta)U^*,
```

and {math}`\operatorname{span}\bar U` is also an irreducible subspace of
{math}`\mathcal{G}_{\mathbf{q}}`. When
{math}`\operatorname{span}U\cap\operatorname{span}\bar U=\{0\}`, the bands of
{math}`\operatorname{span}U` and of {math}`\operatorname{span}\bar U` are
degenerate.

(phirreps_invariant)=
### Subspaces invariant under {math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}`

The subspaces of the section on
{ref}`subspaces closed under the unitary operations <phirreps_invariant_subspaces>`
are closed under {math}`\mathcal{G}_{\mathbf{q}}` only. This subsection adds
the operations of {math}`\mathcal{A}_{\mathbf{q}}`, and it shows that the bands
of {math}`\operatorname{span}U` and of {math}`\operatorname{span}\bar U` have
the same frequency.

Let {math}`\operatorname{span}U` be closed under
{math}`\mathcal{G}_{\mathbf{q}}`. Suppose that, for every
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`,

```{math}
T(\mathrm{S}^\star\Theta)\Theta U=U\,\Gamma_U(\mathrm{S}^\star\Theta)
```

with a {math}`d\times d` matrix {math}`\Gamma_U(\mathrm{S}^\star\Theta)`. Then
{math}`\operatorname{span}U` is said to be invariant under
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}`. An
invariant subspace is irreducible when no smaller nonzero subspace of it is
invariant. Multiplying by
{math}`U^\dagger` from the left gives

```{math}
:label: phirreps_gamma_u_anti
\Gamma_U(\mathrm{S}^\star\Theta)=U^\dagger T(\mathrm{S}^\star\Theta)U^*.
```

{math}`T(\mathrm{S}^\star\Theta)\Theta` also sends an eigenvector with the
eigenvalue {math}`\omega^2` to an eigenvector with the same eigenvalue. By Eq.
{eq}`phirreps_t_invariance`,
{math}`D^{\mathrm{C}}(\mathbf{q})=T(\mathrm{S}^\star\Theta)D^{\mathrm{C}}(\mathbf{q})^*T(\mathrm{S}^\star\Theta)^\dagger`,
and the complex conjugate of
{math}`D^{\mathrm{C}}(\mathbf{q})\mathbf{e}=\omega^2\mathbf{e}` is
{math}`D^{\mathrm{C}}(\mathbf{q})^*\mathbf{e}^*=\omega^2\mathbf{e}^*`, because
{math}`\omega^2` is real. Therefore

```{math}
D^{\mathrm{C}}(\mathbf{q})\,T(\mathrm{S}^\star\Theta)\mathbf{e}^*
=T(\mathrm{S}^\star\Theta)D^{\mathrm{C}}(\mathbf{q})^*\mathbf{e}^*
=\omega^2\,T(\mathrm{S}^\star\Theta)\mathbf{e}^*.
```

The columns of {math}`U` have one eigenvalue {math}`\omega^2` (the section on
{ref}`subspaces closed under the unitary operations <phirreps_invariant_subspaces>`).
By the equation above, the columns of {math}`\bar U` in Eq.
{eq}`phirreps_u_bar` have the same eigenvalue {math}`\omega^2`. The bands of
{math}`\operatorname{span}U` and of {math}`\operatorname{span}\bar U` therefore
have the same frequency.

Time reversal adds bands to {math}`\operatorname{span}U` only when
{math}`\operatorname{span}\bar U` differs from {math}`\operatorname{span}U`. The
next subsection classifies the irreducible invariant subspaces by whether
{math}`\operatorname{span}\bar U` is equal to {math}`\operatorname{span}U`, and
by whether the representation of {math}`\mathcal{G}_{\mathbf{q}}` on
{math}`\operatorname{span}\bar U` is equivalent to {math}`\Gamma_U`.

(phirreps_three_cases)=
### Three kinds of irreducible invariant subspaces

This subsection uses one element
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}`, the matrix {math}`U`
({math}`3n_a\times d`), and the matrix {math}`\bar U` of Eq.
{eq}`phirreps_u_bar`. The first step is to show that
{math}`\operatorname{span}\bar U` is an irreducible subspace of
{math}`\mathcal{G}_{\mathbf{q}}`. For
{math}`\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}`, the operation
{math}`\mathrm{S}'_{\mathbf{q}}=(\mathrm{S}^\star)^{-1}\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star`
is in {math}`\mathcal{G}_{\mathbf{q}}` up to a lattice translation, because
{math}`\mathrm{S}^\star` sends {math}`\mathbf{q}` to {math}`-\mathbf{q}`,
{math}`\mathrm{S}_{\mathbf{q}}` keeps {math}`-\mathbf{q}`, and
{math}`(\mathrm{S}^\star)^{-1}` sends {math}`-\mathbf{q}` back to
{math}`\mathbf{q}`, each up to a reciprocal lattice vector. The product
{math}`T(\mathrm{S}_{\mathbf{q}})T(\mathrm{S}^\star\Theta)\Theta` is

```{math}
T(\mathrm{S}_{\mathbf{q}})T(\mathrm{S}^\star\Theta)\Theta
=c_1\,T(\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star\Theta)\Theta
=c_1\,T(\mathrm{S}^\star\mathrm{S}'_{\mathbf{q}}\Theta)\Theta
=c\,T(\mathrm{S}^\star\Theta)T(\mathrm{S}'_{\mathbf{q}})^*\Theta
=c\,T(\mathrm{S}^\star\Theta)\,\Theta\,T(\mathrm{S}'_{\mathbf{q}}),
```

where the first equality is Eq. {eq}`phirreps_product_phase_theta` with its
phase factor {math}`c_1`, and the last two are Eq.
{eq}`phirreps_product_phase_anti` with its phase factor {math}`c_2`, so that
{math}`c=c_1/c_2`. With
{math}`T(\mathrm{S}'_{\mathbf{q}})U=U\,\Gamma_U(\mathrm{S}'_{\mathbf{q}})` (the
section on
{ref}`subspaces closed under the unitary operations <phirreps_invariant_subspaces>`),

```{math}
T(\mathrm{S}_{\mathbf{q}})\bar U
=T(\mathrm{S}_{\mathbf{q}})T(\mathrm{S}^\star\Theta)\,\Theta\,U
=c\,T(\mathrm{S}^\star\Theta)\,\Theta\,T(\mathrm{S}'_{\mathbf{q}})U
=c\,T(\mathrm{S}^\star\Theta)\,\Theta\,U\,\Gamma_U(\mathrm{S}'_{\mathbf{q}})
=c\,T(\mathrm{S}^\star\Theta)\,U^*\,\Gamma_U(\mathrm{S}'_{\mathbf{q}})^*
=c\,\bar U\,\Gamma_U(\mathrm{S}'_{\mathbf{q}})^*.
```

{math}`\operatorname{span}\bar U` is therefore
closed under {math}`\mathcal{G}_{\mathbf{q}}` with the matrices

```{math}
\Gamma_{\bar U}(\mathrm{S}_{\mathbf{q}})
=c\,\Gamma_U\bigl((\mathrm{S}^\star)^{-1}\mathrm{S}_{\mathbf{q}}\mathrm{S}^\star\bigr)^*.
```

The columns of {math}`\bar U` are orthonormal, because
{math}`T(\mathrm{S}^\star\Theta)` is unitary, so that {math}`\Gamma_{\bar U}`
has dimension {math}`d`. {math}`\Gamma_{\bar U}` is irreducible, because
{math}`\Gamma_U` is irreducible: the inverse of
{math}`T(\mathrm{S}^\star\Theta)\Theta` would send a smaller nonzero subspace of
{math}`\operatorname{span}\bar U` closed under {math}`\mathcal{G}_{\mathbf{q}}`
to a smaller nonzero subspace of {math}`\operatorname{span}U` closed under
{math}`\mathcal{G}_{\mathbf{q}}`. Every element of
{math}`\mathcal{A}_{\mathbf{q}}` is the product of an element of
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathrm{S}^\star\Theta` (the
subsection on
{ref}`the unitary and antiunitary operations of the little group <phirreps_gq_aq>`).

An irreducible invariant subspace {math}`V` contains an irreducible subspace
{math}`\operatorname{span}U` of {math}`\mathcal{G}_{\mathbf{q}}`, because
{math}`V` is closed under {math}`\mathcal{G}_{\mathbf{q}}`. Because {math}`V` is
invariant, {math}`V` also contains the columns of {math}`\bar U`, and therefore
{math}`\operatorname{span}U+\operatorname{span}\bar U`. Below,
{math}`\operatorname{span}U+\operatorname{span}\bar U` is shown to be
invariant. {math}`V` is then equal to
{math}`\operatorname{span}U+\operatorname{span}\bar U`, because no smaller
nonzero subspace of {math}`V` is invariant.

{math}`\operatorname{span}U` and {math}`\operatorname{span}\bar U` are closed
under {math}`\mathcal{G}_{\mathbf{q}}`, and so is
{math}`\operatorname{span}U\cap\operatorname{span}\bar U`. The intersection
is a subspace of {math}`\operatorname{span}U`, and {math}`\Gamma_U` is
irreducible. The intersection is therefore either {math}`\operatorname{span}U`
itself or only the zero vector. In the first case,
{math}`\operatorname{span}\bar U=\operatorname{span}U`, because
{math}`\operatorname{span}\bar U` has the same dimension {math}`d` as
{math}`\operatorname{span}U`.

When {math}`\operatorname{span}\bar U=\operatorname{span}U`, the columns of
{math}`\bar U` are in {math}`\operatorname{span}U`, and {math}`\bar U=UW` with
a {math}`d\times d` unitary matrix {math}`W`. {math}`\mathrm{S}^\star\Theta`
sends a vector {math}`U\boldsymbol{\alpha}` of {math}`\operatorname{span}U` to

```{math}
T(\mathrm{S}^\star\Theta)\,\Theta\,U\boldsymbol{\alpha}
=T(\mathrm{S}^\star\Theta)\,U^*\boldsymbol{\alpha}^*
=\bar U\boldsymbol{\alpha}^*
=UW\boldsymbol{\alpha}^*,
```

which is again in {math}`\operatorname{span}U`. Every element of
{math}`\mathcal{A}_{\mathbf{q}}` is the product of an element of
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathrm{S}^\star\Theta`, so
{math}`\operatorname{span}U` is invariant, and {math}`V=\operatorname{span}U`.
Since
{math}`\bar U=UW`, {math}`\Gamma_{\bar U}=W^\dagger\Gamma_U W`, which is
equivalent to {math}`\Gamma_U`.

When the intersection is only the zero vector, the columns of {math}`U`
followed by those of {math}`\bar U` form the {math}`3n_a\times 2d` matrix
{math}`[\,U\ \ \bar U\,]`, whose columns are a basis of
{math}`\operatorname{span}U\oplus\operatorname{span}\bar U`.
{math}`\operatorname{span}U` and {math}`\operatorname{span}\bar U` are closed
under {math}`\mathcal{G}_{\mathbf{q}}`, so that

```{math}
T(\mathrm{S}_{\mathbf{q}})\,[\,U\ \ \bar U\,]=[\,U\ \ \bar U\,]
\begin{pmatrix}\Gamma_U(\mathrm{S}_{\mathbf{q}}) & 0\\
0 & \Gamma_{\bar U}(\mathrm{S}_{\mathbf{q}})\end{pmatrix}.
```

{math}`\mathrm{S}^\star\Theta` sends the columns of {math}`U` to those of
{math}`\bar U` (Eq. {eq}`phirreps_u_bar`), and it sends the columns of
{math}`\bar U` into {math}`\operatorname{span}U`: by Eq.
{eq}`phirreps_product_phase_anti_theta`,

```{math}
T(\mathrm{S}^\star\Theta)\,\Theta\,\bar U
=T(\mathrm{S}^\star\Theta)\,\Theta\,T(\mathrm{S}^\star\Theta)\,\Theta\,U
=c\,T(\mathrm{S}_3)U
=c\,U\,\Gamma_U(\mathrm{S}_3),
```

where {math}`\mathrm{S}_3` is the representative operation with the rotation
{math}`\mathrm{R}^2`, {math}`\mathrm{R}` is the rotation of
{math}`\mathrm{S}^\star`, and {math}`\mathrm{S}_3` is in
{math}`\mathcal{G}_{\mathbf{q}}` by Eq. {eq}`phirreps_product_rotation`. As in
the first case,
{math}`\operatorname{span}U\oplus\operatorname{span}\bar U` is therefore
invariant, and {math}`V=\operatorname{span}U\oplus\operatorname{span}\bar U`,
with dimension {math}`2d`. {math}`\Gamma_{\bar U}` can be equivalent to
{math}`\Gamma_U` or not.

{numref}`phirreps_corep_table` lists the three cases, named (a), (b) and (c).

~~~{table} Irreducible invariant subspace {math}`V` that contains an irreducible subspace {math}`\operatorname{span}U` of {math}`\mathcal{G}_{\mathbf{q}}`
:name: phirreps_corep_table

| Case | {math}`\operatorname{span}U\cap\operatorname{span}\bar U` | {math}`\Gamma_{\bar U}` | {math}`V` | Dimension | Representation of {math}`\mathcal{G}_{\mathbf{q}}` on {math}`V` | {math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert` |
| --- | --- | --- | --- | --- | --- | --- |
| (a) | {math}`\operatorname{span}U` | equivalent to {math}`\Gamma_U` | {math}`\operatorname{span}U` | {math}`d` | {math}`\Gamma_U` | 1 |
| (b) | {math}`\{0\}` | equivalent to {math}`\Gamma_U` | {math}`\operatorname{span}U\oplus\operatorname{span}\bar U` | {math}`2d` | {math}`\Gamma_U\oplus\Gamma_U` | 4 |
| (c) | {math}`\{0\}` | not equivalent to {math}`\Gamma_U` | {math}`\operatorname{span}U\oplus\operatorname{span}\bar U` | {math}`2d` | {math}`\Gamma_U\oplus\Gamma_{\bar U}` | 2 |
~~~

The values in the last column of {numref}`phirreps_corep_table` follow from the
orthogonality of characters.

The representation of {math}`\mathcal{G}_{\mathbf{q}}` on {math}`V` is a
property of {math}`V`, and it determines the case. In case (a), this
representation is irreducible. In case (b), it is the sum of two equivalent
irreducible representations. In case (c), it is the sum of two irreducible
representations that are not equivalent.

Any irreducible subspace of {math}`\mathcal{G}_{\mathbf{q}}` in {math}`V` can be
taken as {math}`\operatorname{span}U`, because the argument above holds for
each of them. In case (c), {math}`\Gamma_U` is therefore either of the two
irreducible representations in the representation of
{math}`\mathcal{G}_{\mathbf{q}}` on {math}`V`. Two irreducible invariant
subspaces with the same dimension and the same characters for
{math}`\mathcal{G}_{\mathbf{q}}` therefore have the same case and equivalent
{math}`\Gamma_U`. The page {ref}`symmetry_adapted_modes` uses this fact in step
3 of {ref}`symmodes_decomposition`, where irreducible invariant subspaces are
told apart by their dimensions and their characters for
{math}`\mathcal{G}_{\mathbf{q}}`.

In each case, the bands of {math}`V` have the same frequency, because the bands
of {math}`\operatorname{span}U` and of {math}`\operatorname{span}\bar U` have
the same frequency (the subsection on
{ref}`subspaces invariant under the unitary and antiunitary operations <phirreps_invariant>`).

(phirreps_herring_test)=
### Herring's test

The cases of {numref}`phirreps_corep_table` are defined by comparing
{math}`\operatorname{span}U` with {math}`\operatorname{span}\bar U`. C. Herring
gave a test that tells the three cases apart without {math}`\bar U`. This page
states the test without proof. Chap. 7 of Bradley and Cracknell
({ref}`phirreps_literature`) treats it. An operation
{math}`\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}` applied twice acts on
an eigenvector as

```{math}
T(\mathrm{S}^\star\Theta)\Theta\,T(\mathrm{S}^\star\Theta)\Theta
=T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*.
```

By Eq. {eq}`phirreps_product_phase_anti_theta`,
{math}`T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*=c\,T(\mathrm{S}_3)`,
where {math}`\mathrm{S}_3` is the representative operation with the rotation
{math}`\mathrm{R}^2`. {math}`\mathrm{S}_3` is in
{math}`\mathcal{G}_{\mathbf{q}}` by Eq. {eq}`phirreps_product_rotation`, so
{math}`T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*` maps
{math}`\operatorname{span}U` into itself, and its trace on
{math}`\operatorname{span}U` is

```{math}
\chi_U\bigl((\mathrm{S}^\star\Theta)^2\bigr)
=\operatorname{tr}\bigl(U^\dagger\,T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*\,U\bigr)
=c\,\operatorname{tr}\Gamma_U(\mathrm{S}_3).
```

Herring's test is

```{math}
:label: phirreps_herring
\frac{1}{|\mathcal{G}_{\mathbf{q}}|}
\sum_{\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}}
\chi_U\bigl((\mathrm{S}^\star\Theta)^2\bigr)
=\begin{cases}
1 & \text{case (a)},\\
-1 & \text{case (b)},\\
0 & \text{case (c)}.
\end{cases}
```

(phirreps_antiunitary)=
### Evaluating Herring's test

Eq. {eq}`phirreps_herring` is simple to evaluate when the square of
{math}`\mathrm{S}^\star\Theta` is a lattice translation. Let
{math}`\mathrm{S}^\star=\{\mathrm{R}|\tau\}` with {math}`\mathrm{R}^2=I_3`.
{math}`\Theta` commutes with {math}`\mathrm{S}^\star`, and {math}`\Theta^2` is
the identity, so
{math}`(\mathrm{S}^\star\Theta)^2=(\mathrm{S}^\star)^2`. By the first equality
of Eq. {eq}`phirreps_product`,
{math}`(\mathrm{S}^\star)^2=\{\mathrm{E}|\mathrm{R}\tau+\tau\}`, which is a pure
translation. It maps the crystal onto itself, and in a primitive cell, every
such translation is a lattice translation. In crystallographic coordinates, its
vector is

```{math}
h=\tilde Rt+t,
```

and the components of {math}`h` are integers. By Eq. {eq}`phirreps_gamma`, this
lattice translation multiplies every eigenvector at {math}`\mathbf{q}` by
{math}`\exp(-2\pi i\,\tilde q\cdot h)`. Therefore

```{math}
:label: phirreps_tt_star
T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*
=\exp\bigl(-2\pi i\,\tilde q\cdot h\bigr)\,I_{3n_a},
```

and the term of {math}`\mathrm{S}^\star\Theta` in Eq. {eq}`phirreps_herring`
is {math}`d\exp(-2\pi i\,\tilde q\cdot h)`.

In ZnO at {math}`\tilde q=(1/4,0,1/2)`, {math}`\mathcal{G}_{\mathbf{q}}` has two
elements, the identity and a reflection. Its irreducible representations are
one-dimensional, {math}`d=1`. {math}`\mathcal{A}_{\mathbf{q}}` has two
elements. In one of them, {math}`\mathrm{S}^\star` is the two-fold screw
rotation about the c axis, with {math}`\tilde R=\operatorname{diag}(-1,-1,1)`
and {math}`t=(0,0,1/2)`. In the other, {math}`\mathrm{S}^\star` is a glide
reflection with {math}`t=(0,0,1/2)`. For both, {math}`\mathrm{R}^2=I_3` and
{math}`h=(0,0,1)`, so each term is {math}`\exp(-\pi i)=-1`, and the left side
of Eq. {eq}`phirreps_herring` is {math}`(-1-1)/2=-1`. Every irreducible subspace
of {math}`\mathcal{G}_{\mathbf{q}}` is therefore of case (b), and the 12 bands
form six pairs. At {math}`\tilde q=(1/6,1/6,0)`,
{math}`\mathcal{G}_{\mathbf{q}}` has the identity and a glide reflection.
{math}`\mathcal{A}_{\mathbf{q}}` has the same screw rotation, with
{math}`h=(0,0,1)`, and a reflection with {math}`t=0`, for which {math}`h=0`.
Both terms are {math}`+1`, and the left side is {math}`+1`. Every irreducible
subspace is therefore of case (a), and no two bands form a pair.

At the A point, {math}`\tilde q=(0,0,1/2)`, {math}`\tilde q` and
{math}`-\tilde q` differ by a reciprocal lattice vector, and every rotation of
ZnO keeps the c axis. {math}`\mathcal{G}_{\mathbf{q}}` therefore has the 12
representative operations, and {math}`\mathcal{A}_{\mathbf{q}}` has the 12
elements {math}`\mathrm{S}^\star\Theta`, one for each of them. Some of the
squares are not lattice translations. {numref}`phirreps_zno_a_table` lists the
12 operations {math}`\mathrm{S}^\star` by kind. For each kind, it gives the
number of operations, the translation {math}`t` in crystallographic
coordinates, the square {math}`(\mathrm{S}^\star)^2` written as
{math}`\{\mathrm{E}|\mathbf{r}(l)\}\,\mathrm{S}_3` by Eq. {eq}`phirreps_product`,
with factors equal to {math}`\mathrm{E}` left out, and the term of each
{math}`\mathrm{S}^\star\Theta` in Eq. {eq}`phirreps_herring`, which is
{math}`c\operatorname{tr}\Gamma_U(\mathrm{S}_3)` of Eq.
{eq}`phirreps_product_phase_anti_theta`.

~~~{table} Terms of Eq. {eq}`phirreps_herring` for ZnO at the A point
:name: phirreps_zno_a_table

| {math}`\mathrm{S}^\star` | Number of operations | {math}`t` | {math}`(\mathrm{S}^\star)^2` | Term of each {math}`\mathrm{S}^\star\Theta` |
| --- | --- | --- | --- | --- |
| Identity | 1 | {math}`(0,0,0)` | {math}`\mathrm{E}` | {math}`d` |
| Reflection | 3 | {math}`(0,0,0)` | {math}`\mathrm{E}` | {math}`d` |
| Glide reflection | 3 | {math}`(0,0,1/2)` | {math}`\{\mathrm{E}\vert(0,0,1)\}` | {math}`-d` |
| Two-fold screw rotation | 1 | {math}`(0,0,1/2)` | {math}`\{\mathrm{E}\vert(0,0,1)\}` | {math}`-d` |
| Three-fold rotation | 2 | {math}`(0,0,0)` | {math}`\{\mathrm{R}^2\vert0\}` | {math}`\chi_U(\mathrm{S}_3)` |
| Six-fold screw rotation | 2 | {math}`(0,0,1/2)` | {math}`\{\mathrm{E}\vert(0,0,1)\}\{\mathrm{R}^2\vert0\}` | {math}`-\chi_U(\mathrm{S}_3)` |
~~~

In the first four rows, {math}`\mathrm{S}_3=\mathrm{E}`, and
{math}`\operatorname{tr}\Gamma_U(\mathrm{E})=d`. In the last two rows,
{math}`\mathrm{R}` is the rotation of {math}`\mathrm{S}^\star`,
{math}`\mathrm{S}_3=\{\mathrm{R}^2|0\}` is a three-fold rotation, and
{math}`\chi_U(\mathrm{S}_3)=\operatorname{tr}\Gamma_U(\mathrm{S}_3)`. In the
rows with {math}`\mathbf{r}(l)=(0,0,1)`,
{math}`c=\exp(-2\pi i\,\tilde q\cdot h)=-1` with {math}`h=(0,0,1)`.
The rotations {math}`\mathrm{R}^2` of the two three-fold rotations are the two
three-fold rotations, and so are those of the two six-fold screw rotations, so
the terms with {math}`\chi_U` cancel. The terms {math}`d` and {math}`-d` also
cancel, and the left side of Eq. {eq}`phirreps_herring` is 0. Every irreducible
subspace of {math}`\mathcal{G}_{\mathbf{q}}` at A is therefore of case (c). For
`example/ZnO`, {math}`\mathcal{G}_{\mathbf{q}}` alone gives four irreducible
subspaces of dimension one and four of dimension two. With time reversal, the 12
bands form two irreducible invariant subspaces of two bands and two of four
bands. The subspaces of four bands are the dots at A in
{numref}`fig_phirreps_zno_bands`.

When {math}`\mathcal{G}_{\mathbf{q}}` has only the identity,
{math}`\mathcal{A}_{\mathbf{q}}` has one element
{math}`\mathrm{S}^\star\Theta` (the subsection on
{ref}`the unitary and antiunitary operations of the little group <phirreps_gq_aq>`).
Applying the condition in Eq. {eq}`phirreps_little_group_anti` twice shows that
{math}`\mathrm{R}^2` satisfies the condition in Eq.
{eq}`phirreps_little_group`, so {math}`\mathrm{R}^2=I_3`.
Eq. {eq}`phirreps_herring` then has the single term
{math}`\exp(-2\pi i\,\tilde q\cdot h)`, with {math}`d=1`. This number is real:
{math}`T(\mathrm{S}^\star\Theta)\Theta` commutes with its square
{math}`\exp(-2\pi i\,\tilde q\cdot h)\,I_{3n_a}`, and moving
{math}`T(\mathrm{S}^\star\Theta)\Theta` past a number turns the number into its
complex conjugate. The factor is therefore {math}`+1` when
{math}`\tilde q\cdot h` is an integer, and {math}`-1` when
{math}`\tilde q\cdot h` is a half-integer. For {math}`+1`, case (a), every
irreducible subspace is one-dimensional. For {math}`-1`, case (b), the bands
form pairs. Case (c) does not occur. `diagonalize_dynamical_matrices_by_symmetry`
uses this test ({ref}`symmetry_adapted_modes`).

In a crystal with inversion, the inversion satisfies the condition for
{math}`\mathcal{A}_{\mathbf{q}}` at every q-point. At a q-point where
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity, the inversion is
therefore {math}`\mathrm{S}^\star`, and {math}`h=-t+t=0`. The factor is
{math}`+1`, and every irreducible subspace is one-dimensional.

(phirreps_irreducibility_test)=
### Test of irreducibility

Every irreducible subspace invariant under {math}`\mathcal{G}_{\mathbf{q}}` and
{math}`\mathcal{A}_{\mathbf{q}}` has a value of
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
({math}`3n_a\times d_V`), two sums over the operations are written

```{math}
:label: phirreps_irreducibility_sums
n^{\mathcal{G}}_V=\frac{1}{|\mathcal{G}_{\mathbf{q}}|}
\sum_{\mathrm{S}_{\mathbf{q}}\in\mathcal{G}_{\mathbf{q}}}
\bigl|\operatorname{tr}\Gamma_V(\mathrm{S}_{\mathbf{q}})\bigr|^2,
\qquad
n^{\mathcal{A}}_V=\frac{1}{|\mathcal{G}_{\mathbf{q}}|}
\sum_{\mathrm{S}^\star\Theta\in\mathcal{A}_{\mathbf{q}}}
\operatorname{tr}\bigl(\Gamma_V(\mathrm{S}^\star\Theta)\,
\Gamma_V(\mathrm{S}^\star\Theta)^*\bigr)
```

with {math}`\Gamma_V` of Eqs. {eq}`phirreps_gamma_u` and
{eq}`phirreps_gamma_u_anti`. When {math}`\mathcal{A}_{\mathbf{q}}` is not
empty, {math}`|\mathcal{A}_{\mathbf{q}}|=|\mathcal{G}_{\mathbf{q}}|`, and the
number {math}`n_V` is defined by

```{math}
:label: phirreps_irreducibility
n_V=\frac{1}{2}\bigl(n^{\mathcal{G}}_V+n^{\mathcal{A}}_V\bigr).
```

When {math}`\mathcal{A}_{\mathbf{q}}` is empty, {math}`n_V=n^{\mathcal{G}}_V`.
The subspace is irreducible if and only if {math}`n_V=1`.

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

The traces in Eq. {eq}`phirreps_irreducibility_sums` come from a projection. The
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
The average of these traces over all the operations of
{math}`\mathcal{G}_{\mathbf{q}}` and {math}`\mathcal{A}_{\mathbf{q}}` is
{math}`n_V`.

The values of {math}`n^{\mathcal{G}}_V`, {math}`n^{\mathcal{A}}_V` and
{math}`n_V` for the three cases of {numref}`phirreps_corep_table` are listed in
{numref}`phirreps_irreducibility_table`.

~~~{table} {math}`n^{\mathcal{G}}_V`, {math}`n^{\mathcal{A}}_V` and {math}`n_V` of the irreducible subspaces of the three cases of {numref}`phirreps_corep_table`, when {math}`\mathcal{A}_{\mathbf{q}}` is not empty
:name: phirreps_irreducibility_table

| Subspace | {math}`n^{\mathcal{G}}_V` | {math}`n^{\mathcal{A}}_V` | {math}`n_V=(n^{\mathcal{G}}_V+n^{\mathcal{A}}_V)/2` |
| --- | --- | --- | --- |
| Case (a) of {numref}`phirreps_corep_table` | 1 | 1 | 1 |
| Case (b) of {numref}`phirreps_corep_table` | 4 | −2 | 1 |
| Case (c) of {numref}`phirreps_corep_table` | 2 | 0 | 1 |
~~~

{math}`n^{\mathcal{G}}_V` is
{math}`\sum\lvert\chi\rvert^2/\lvert\mathcal{G}_{\mathbf{q}}\rvert` of the last
column of {numref}`phirreps_corep_table`. The two reducible subspaces at the
beginning of this section have the same {math}`n^{\mathcal{G}}_V` as cases (c)
and (b), and they differ in {math}`n^{\mathcal{A}}_V`. Each of the two
subspaces of case (a) that span them has {math}`n^{\mathcal{A}}_V=1`.
{math}`\Gamma_V(\mathrm{S}^\star\Theta)` is block diagonal with one block for
each of the two, so {math}`n^{\mathcal{A}}_V` of the subspace that they span is
the sum of the two, 2. The subspace spanned by two of different types therefore
has {math}`n^{\mathcal{G}}_V=2`, {math}`n^{\mathcal{A}}_V=2` and
{math}`n_V=2`. The subspace spanned by two of the same type has
{math}`n^{\mathcal{G}}_V=4`, {math}`n^{\mathcal{A}}_V=2` and {math}`n_V=3`.

{math}`n^{\mathcal{A}}_V` is the left side of Herring's test,
Eq. {eq}`phirreps_herring`, taken over the whole subspace instead of over an
irreducible representation of {math}`\mathcal{G}_{\mathbf{q}}`. The subspace is
invariant, so {math}`T(\mathrm{S}^\star\Theta)V^*=V\,\Gamma_V(\mathrm{S}^\star\Theta)`
by the definition of {math}`\Gamma_V(\mathrm{S}^\star\Theta)` above
Eq. {eq}`phirreps_gamma_u_anti`. Its complex conjugate gives
{math}`T(\mathrm{S}^\star\Theta)^*V=V^*\,\Gamma_V(\mathrm{S}^\star\Theta)^*`,
and therefore

```{math}
T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*\,V
=T(\mathrm{S}^\star\Theta)\,V^*\,\Gamma_V(\mathrm{S}^\star\Theta)^*
=V\,\Gamma_V(\mathrm{S}^\star\Theta)\,\Gamma_V(\mathrm{S}^\star\Theta)^*.
```

Multiplying by {math}`V^\dagger` from the left shows that the trace in
{math}`n^{\mathcal{A}}_V` is
{math}`\operatorname{tr}\bigl(V^\dagger T(\mathrm{S}^\star\Theta)\,T(\mathrm{S}^\star\Theta)^*V\bigr)=\chi_V\bigl((\mathrm{S}^\star\Theta)^2\bigr)`,
the trace that Eq. {eq}`phirreps_herring` sums.

The module computes {math}`n_V` for every subspace that it finds in step 2 of
{ref}`symmodes_decomposition`. When {math}`n_V\ne1` for one of them, the module
runs steps 1 to 3 again with another random matrix.
`test_sets_are_irreducible` checks only the last column of
{numref}`phirreps_corep_table`, so the test alone would not detect the two
reducible subspaces above.

(phirreps_d_type)=
## Appendix: D-type dynamical matrix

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
## Appendix: relation to the literature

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
lattice vectors in the phase, as the D-type matrix does (the appendix on
{ref}`the D-type dynamical matrix <phirreps_d_type>`). Their matrix
{math}`\Gamma(\mathbf{k};\{\mathrm{S}|\mathbf{v}(\mathrm{S})+\mathbf{x}(m)\})`
of Eq. (2.37), which corresponds to
{math}`\Gamma^{\mathrm{C},\mathbf{q}}(\mathrm{S})` of Eq. {eq}`phirreps_gamma`,
therefore differs in the phase factor, which contains the positions of the
atoms. The multipliers and the squares of the elements of
{math}`\mathcal{A}_{\mathbf{q}}` do not depend on this difference. Their symbols correspond to those of this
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
| {math}`\tilde{\mathbf{e}}=T(\mathbf{k};\mathrm{A}_0)\mathbf{e}`, Eq. (5.8) | {math}`T(\mathrm{S}^\star\Theta)\Theta\mathbf{e}` |

They divide the representations of {math}`G_{\mathbf{k}}` into three types.
The first, second and third types are cases (a), (b) and (c) of
{numref}`phirreps_corep_table`.
Their test, Eq. (5.60), sums over {math}`G_{\mathbf{k}}`, and its alternative
form, Eq. (5.61), sums over the antiunitary operations, which correspond to
{math}`\mathcal{A}_{\mathbf{q}}`. The sum is
{math}`|G_{\mathbf{k}}|`, {math}`-|G_{\mathbf{k}}|` or 0 for the first, second
or third type.

Their Eq. (5.61) is Eq. {eq}`phirreps_herring`.

Maradudin and Vosko first build the group of all these matrices, with the
multipliers of all products, and then derive the test for any
{math}`G_{\mathbf{k}}`. This page states the test without proof and evaluates
it by hand for three q-points of ZnO and for the q-points where
{math}`\mathcal{G}_{\mathbf{q}}` has only the identity
({ref}`evaluating Herring's test <phirreps_antiunitary>`). On the page
{ref}`symmetry_adapted_modes`, `diagonalize_dynamical_matrices_by_symmetry` uses
the test only at the q-points where {math}`\mathcal{G}_{\mathbf{q}}` has only the
identity, and only to skip the calculation when every band is a set of its own.
Otherwise, the irreducible invariant subspaces are found without the test, with
the eigenspaces of a random matrix averaged over the little group. Their Sec. 5 starts from the question whether
{math}`\tilde{\mathbf{e}}` is linearly independent of {math}`\mathbf{e}`,
which for {math}`d=1` is the question whether
{math}`\operatorname{span}\bar U=\operatorname{span}U`.

Representations of groups with antiunitary operations are called
corepresentations. They are treated in Chap. 7 of C. J. Bradley and A. P.
Cracknell, *The Mathematical Theory of Symmetry in Solids* (Oxford, 1972).

(phirreps_appendix_one_eigenvalue)=
## Appendix: one eigenvalue in an irreducible subspace

This appendix derives the relation
{math}`T(\mathrm{S}_{\mathbf{q}})U_1=U_1\Gamma_{11}` of the section on
{ref}`subspaces closed under the unitary operations <phirreps_invariant_subspaces>`
in block form. The columns of {math}`U` are
ordered as {math}`U=[U_1,U_2]`, where the columns of {math}`U_1` have the
eigenvalue {math}`\omega^2` and the columns of {math}`U_2` have eigenvalues
different from {math}`\omega^2`:

```{math}
D^{\mathrm{C}}(\mathbf{q})\,U_1=\omega^2 U_1,
\qquad
D^{\mathrm{C}}(\mathbf{q})\,U_2=U_2\Lambda_2,
```

with a diagonal matrix {math}`\Lambda_2` that has no element equal to
{math}`\omega^2`. In blocks,
{math}`T(\mathrm{S}_{\mathbf{q}})U=U\,\Gamma_U(\mathrm{S}_{\mathbf{q}})` is

```{math}
T(\mathrm{S}_{\mathbf{q}})\,[U_1,U_2]=[U_1,U_2]
\begin{pmatrix}\Gamma_{11}&\Gamma_{12}\\ \Gamma_{21}&\Gamma_{22}\end{pmatrix},
\qquad
\Gamma_{21}=U_2^\dagger\,T(\mathrm{S}_{\mathbf{q}})\,U_1.
```

By Eq. {eq}`phirreps_t_invariance`, {math}`T(\mathrm{S}_{\mathbf{q}})` commutes
with {math}`D^{\mathrm{C}}(\mathbf{q})`. With
{math}`U_2^\dagger D^{\mathrm{C}}(\mathbf{q})=\Lambda_2U_2^\dagger`, which holds
because {math}`D^{\mathrm{C}}(\mathbf{q})` is Hermitian,

```{math}
\Lambda_2\Gamma_{21}
=U_2^\dagger D^{\mathrm{C}}(\mathbf{q})\,T(\mathrm{S}_{\mathbf{q}})\,U_1
=U_2^\dagger\,T(\mathrm{S}_{\mathbf{q}})\,D^{\mathrm{C}}(\mathbf{q})\,U_1
=\omega^2\,\Gamma_{21}.
```

No diagonal element of {math}`\Lambda_2-\omega^2I` is zero, so
{math}`\Gamma_{21}=0`, and

```{math}
T(\mathrm{S}_{\mathbf{q}})\,U_1=U_1\Gamma_{11}.
```

The columns of {math}`U_2` may have several different eigenvalues. The
derivation uses only that none of them equals {math}`\omega^2`.
