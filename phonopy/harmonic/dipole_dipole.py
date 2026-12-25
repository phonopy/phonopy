# SPDX-License-Identifier: BSD-3-Clause
"""Python reference of the dipole-dipole part in the Gonze-Lee NAC.

The production code is ``src/dipole_dipole.rs`` of phonors, and the definition
here follows it.  The functions in this module are used to test phonors, and
they help to read its code.

Notation
--------
The atoms j of the primitive cell are at r_j and have the Born effective charges
Z_j, where Z_j[b, a] is the dipole moment along b by the displacement along a.
q and the reciprocal lattice vectors G do not include the factor 2 pi.  eps is
the symmetric part of the dielectric constant, and Omega is the volume of the
primitive cell.  Lambda is the parameter that divides the interaction into the
two sums, and L = 2 pi Lambda.

Definition
----------
The dipole-dipole part of the atoms (j, j') is

    dd[j, a, j', a'](q) = factor * (S(q) - delta_jj' * dd_q0[j, a, a']),
    S(q) = sum_G sum_bb' Z_j[b, a] F_bb'(q + G) Z_j'[b', a']
                 * exp(2 pi i G.(r_j - r_j'))
           + sum_l M_aa'(r) exp(2 pi i q.r),    r = r_j' + l - r_j,

where factor is 4 pi / Omega times the unit conversion factor.  It is not
divided by the masses.  In the reciprocal-space sum,

    F_bb'(Q) = Q_b Q_b' / B * exp(-B / (4 Lambda^2)),    B = Q.eps.Q.

In the real-space sum over the lattice vectors l,

    M_aa'(r) = -Omega / (4 pi) * L^3 / sqrt(det eps)
               * sum_bb' Z_j[b, a] H_bb'(r) Z_j'[b', a'],
    H_bb'(r) = x_b x_b' / y^2 * (3 erfc(y) / y^3
                                 + 2 / sqrt(pi) * exp(-y^2) * (3 / y^2 + 2))
               - (eps^-1)_bb' * (erfc(y) / y^3
                                 + 2 / sqrt(pi) * exp(-y^2) / y^2),
    y = L sqrt(r.eps^-1.r),    x = L eps^-1.r.

The terms whose exponential function, exp(-B / (4 Lambda^2)) or exp(-y^2), is
larger than EXP_CUTOFF are included.  The terms with q + G = 0 and r = 0 are
omitted.  When the direction n of the limit q -> 0 is given, n_b n_b' /
(n.eps.n) is used for the term with q + G = 0.

Order of the calculation in the reciprocal-space sum
----------------------------------------------------
The phase factor of a pair of atoms is the product of the factors of the two
atoms, and the Born effective charges do not depend on G.  The sum is therefore
calculated as

    sum_bb' Z_j[b, a] * (sum_G F_bb'(q + G) p_j conj(p_j')) * Z_j'[b', a'],
    p_j = exp(2 pi i G.r_j),

where the exponential functions are calculated for each atom, not for each pair,
and the Born effective charges are multiplied only once after the sum over G.

For dd_q0, only the sum over j' at q = 0 is necessary.  It is

    sum_G w_j[a] conj(sum_j' w_j'[a']),
    w_j[a] = sqrt(exp(-B / (4 Lambda^2)) / B) * sum_b G_b Z_j[b, a] p_j,

with B = G.eps.G.  The sum over j' is taken before the product, and the number
of operations is proportional to the number of atoms.

phonors calculates in the same order.  In addition, it calculates the sum over G
only for the pairs j <= j' and for the six elements b <= b' of F, which is
symmetric.  This is not done here.

Correspondence to phonors
-------------------------
get_lattice_vectors_in_ellipsoid : LatticeEllipsoid::lattice_vectors
get_reciprocal_sum : ReciprocalSum::add_to
get_d_reciprocal_sum : ReciprocalSum::add_derivative_to
get_reciprocal_sum_over_atoms_at_gamma :
    ReciprocalSum::add_sum_over_atoms_at_gamma_to
get_real_space_sum : RealSpaceSum::add_to
get_d_real_space_sum : RealSpaceSum::add_derivative_to
get_dipole_dipole_q0 : get_recip_dipole_dipole_q0 (src/dynmat.rs)
get_dipole_dipole : get_recip_dipole_dipole (src/dynmat.rs)
get_d_dipole_dipole : get_derivative_recip_dipole_dipole (src/dynmat.rs)

Parameters common to the functions
----------------------------------
q_cart : ndarray
    q-point in Cartesian coordinates.
    shape=(3,), dtype='double'
born : ndarray
    Born effective charges Z_j.
    shape=(num_patom, 3, 3), dtype='double'
dielectric : ndarray
    Dielectric constant.  Its symmetric part is used.
    shape=(3, 3), dtype='double'
rec_lat : ndarray
    Reciprocal basis vectors in columns, i.e., the inverse of the primitive cell
    with the basis vectors in rows.
    shape=(3, 3), dtype='double'
positions : ndarray
    Atomic positions r_j in Cartesian coordinates.
    shape=(num_patom, 3), dtype='double'
Lambda : float
    Parameter that divides the interaction into the two sums.
q_direction_cart : ndarray or None
    Direction n in Cartesian coordinates.
    shape=(3,), dtype='double'

"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import erfc

EXP_CUTOFF = 1e-16
"""Smallest exponential function of the terms that are included in the sums.

phonors has the same value.

"""

Q_ZERO_TOLERANCE = 1e-5
"""Norm of q + G below which it is taken as zero."""


def get_symmetric_part(tensor: NDArray[np.double]) -> NDArray[np.double]:
    """Return the symmetric part of a 3x3 tensor."""
    return (tensor + tensor.T) / 2


def get_lattice_vectors_in_ellipsoid(
    basis: NDArray[np.double],
    matrix: NDArray[np.double],
    center: NDArray[np.double],
    cutoff: float,
) -> NDArray[np.double]:
    """Return the lattice vectors of the terms included in one of the two sums.

    In the reciprocal-space sum, they are the vectors G that satisfy

        (q + G).eps.(q + G) < cutoff,    cutoff = -4 Lambda^2 ln(EXP_CUTOFF),

    and in the real-space sum, they are the vectors l that satisfy

        (d + l).eps^-1.(d + l) < cutoff,    cutoff = -ln(EXP_CUTOFF) / L^2,

    where d = r_j' - r_j.

    The vectors G are found as follows.  With the reciprocal basis vectors b_k,

        G = n_1 b_1 + n_2 b_2 + n_3 b_3,    q = x_1 b_1 + x_2 b_2 + x_3 b_3.

    The points q + G that satisfy the condition are inside an ellipsoid, and the
    integers n_k are in the range

        |x_k + n_k| < sqrt(cutoff * a_k.eps^-1.a_k),

    where a_k are the basis vectors of the primitive cell.  All G in this range
    are generated, and those outside the ellipsoid are removed.  The vectors l
    are found in the same way with a_k and b_k exchanged and with eps^-1 in place
    of eps.

    Parameters
    ----------
    basis : ndarray
        b_k for G, and a_k for l, in columns.
        shape=(3, 3), dtype='double'
    matrix : ndarray
        eps for G, and eps^-1 for l.
        shape=(3, 3), dtype='double'
    center : ndarray
        q for G, and d for l, in Cartesian coordinates.
        shape=(3,), dtype='double'
    cutoff : float
        Upper bound given above.

    Returns
    -------
    ndarray
        G or l in Cartesian coordinates.
        shape=(num_vectors, 3), dtype='double'

    """
    inv_basis = np.linalg.inv(basis)
    half_widths = np.sqrt(
        cutoff * np.diag(inv_basis @ np.linalg.inv(matrix) @ inv_basis.T)
    )
    x = inv_basis @ center
    ranges = [
        np.arange(np.ceil(-w - x_k), np.floor(w - x_k) + 1)
        for w, x_k in zip(half_widths, x, strict=True)
    ]
    integers = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    lattice_vecs = integers @ basis.T
    v = center + lattice_vecs
    return lattice_vecs[np.einsum("ni,ij,nj->n", v, matrix, v) < cutoff]


def get_reciprocal_sum(
    q_cart: NDArray[np.double],
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
    q_direction_cart: NDArray[np.double] | None = None,
) -> NDArray[np.cdouble]:
    """Return the reciprocal-space sum of S(q).

    See "Definition", "Order of the calculation in the reciprocal-space sum",
    and "Parameters common to the functions" in the docstring of this module.

    Returns
    -------
    ndarray
        shape=(num_patom, 3, num_patom, 3), dtype='cdouble'

    """
    eps = get_symmetric_part(dielectric)
    num_patom = len(positions)
    tensor_sum = np.zeros((num_patom, 3, num_patom, 3), dtype="cdouble")
    for G in _get_G_vectors(q_cart, eps, rec_lat, Lambda):
        Q = q_cart + G
        if np.linalg.norm(Q) >= Q_ZERO_TOLERANCE:
            B = Q @ eps @ Q
            F = np.outer(Q, Q) / B * np.exp(-B / (4 * Lambda**2))
        elif q_direction_cart is not None:
            n = q_direction_cart
            F = np.outer(n, n) / (n @ eps @ n)
        else:
            continue
        p = _get_atom_phases(G, positions)
        tensor_sum += np.einsum("bc,j,k->jbkc", F, p, p.conj())
    return np.einsum("jba,jbkc,kcd->jakd", born, tensor_sum, born)


def get_d_reciprocal_sum(
    q_cart: NDArray[np.double],
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
    q_direction_cart: NDArray[np.double] | None = None,
) -> NDArray[np.cdouble]:
    """Return the derivative of the reciprocal-space sum with respect to q.

    F_bb'(q + G) in ``get_reciprocal_sum`` is replaced by its derivative with
    respect to the Cartesian component mu of q,

        dF_bb'/dQ_mu = exp(-B / (4 Lambda^2))
            * ((delta_mu,b Q_b' + Q_b delta_mu,b') / B
               - Q_b Q_b' (eps.Q)_mu (2 / B^2 + 1 / (2 Lambda^2 B))).

    The phase factor depends on G only and is not differentiated.  The derivative
    of the term with q + G = 0 has no limit for q -> 0.  When the direction n is
    given, the value at Q = n is used for this term, and it depends on the length
    of n.

    Returns
    -------
    ndarray
        The first axis is mu.
        shape=(3, num_patom, 3, num_patom, 3), dtype='cdouble'

    """
    eps = get_symmetric_part(dielectric)
    num_patom = len(positions)
    delta = np.eye(3)
    d_tensor_sum = np.zeros((3, num_patom, 3, num_patom, 3), dtype="cdouble")
    for G in _get_G_vectors(q_cart, eps, rec_lat, Lambda):
        Q = q_cart + G
        if np.linalg.norm(Q) < Q_ZERO_TOLERANCE:
            if q_direction_cart is None:
                continue
            Q = q_direction_cart
        B = Q @ eps @ Q
        d_F = np.einsum("mb,c->mbc", delta, Q) + np.einsum("b,mc->mbc", Q, delta)
        d_F /= B
        d_F -= np.einsum("b,c,m->mbc", Q, Q, eps @ Q) * (
            2 / B**2 + 1 / (2 * Lambda**2 * B)
        )
        d_F *= np.exp(-B / (4 * Lambda**2))
        p = _get_atom_phases(G, positions)
        d_tensor_sum += np.einsum("mbc,j,k->mjbkc", d_F, p, p.conj())
    return np.einsum("jba,mjbkc,kcd->mjakd", born, d_tensor_sum, born)


def get_reciprocal_sum_over_atoms_at_gamma(
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
) -> NDArray[np.cdouble]:
    """Return the reciprocal-space sum of S(q = 0) summed over the atoms j'.

    The vectors w_j in the docstring of this module are used.  The result is equal
    to ``get_reciprocal_sum`` at q = 0 without the direction, summed over the
    second atom.

    Returns
    -------
    ndarray
        shape=(num_patom, 3, 3), dtype='cdouble'

    """
    eps = get_symmetric_part(dielectric)
    atom_sum = np.zeros((len(positions), 3, 3), dtype="cdouble")
    for G in _get_G_vectors(np.zeros(3), eps, rec_lat, Lambda):
        if np.linalg.norm(G) < Q_ZERO_TOLERANCE:
            continue
        B = G @ eps @ G
        p = _get_atom_phases(G, positions)
        w = np.sqrt(np.exp(-B / (4 * Lambda**2)) / B) * np.einsum(
            "b,jba,j->ja", G, born, p
        )
        atom_sum += np.einsum("ja,d->jad", w, w.sum(axis=0).conj())
    return atom_sum


def get_real_space_sum(
    q_cart: NDArray[np.double],
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
) -> NDArray[np.cdouble]:
    """Return the real-space sum of S(q).

    See "Definition" and "Parameters common to the functions" in the docstring
    of this module.

    Returns
    -------
    ndarray
        shape=(num_patom, 3, num_patom, 3), dtype='cdouble'

    """
    num_patom = len(positions)
    real_sum = np.zeros((num_patom, 3, num_patom, 3), dtype="cdouble")
    for j, jp in np.ndindex(num_patom, num_patom):
        r, M = _get_real_space_terms(
            j, jp, born, dielectric, rec_lat, positions, Lambda
        )
        phase = np.exp(2j * np.pi * (r @ q_cart))
        real_sum[j, :, jp, :] = np.einsum("n,nad->ad", phase, M)
    return real_sum


def get_d_real_space_sum(
    q_cart: NDArray[np.double],
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
) -> NDArray[np.cdouble]:
    """Return the derivative of the real-space sum with respect to q.

    M(r) does not depend on q, and the derivative with respect to the Cartesian
    component mu of q is

        sum_l 2 pi i r_mu M_aa'(r) exp(2 pi i q.r).

    Returns
    -------
    ndarray
        The first axis is mu.
        shape=(3, num_patom, 3, num_patom, 3), dtype='cdouble'

    """
    num_patom = len(positions)
    d_real_sum = np.zeros((3, num_patom, 3, num_patom, 3), dtype="cdouble")
    for j, jp in np.ndindex(num_patom, num_patom):
        r, M = _get_real_space_terms(
            j, jp, born, dielectric, rec_lat, positions, Lambda
        )
        phase = np.exp(2j * np.pi * (r @ q_cart))
        d_real_sum[:, j, :, jp, :] = np.einsum(
            "nm,n,nad->mad", 2j * np.pi * r, phase, M
        )
    return d_real_sum


def get_dipole_dipole_q0(
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
) -> NDArray[np.cdouble]:
    """Return the correction dd_q0 of the dipole-dipole part at q = 0.

    dd_q0[j] is the Hermitian part of the sum of S(q = 0) over j'.  When the sum
    is Hermitian, the uniform displacement of all atoms gives no force with this
    correction.

    Returns
    -------
    ndarray
        shape=(num_patom, 3, 3), dtype='cdouble'

    """
    args = (born, dielectric, rec_lat, positions, Lambda)
    dd_q0 = get_reciprocal_sum_over_atoms_at_gamma(*args)
    dd_q0 += get_real_space_sum(np.zeros(3), *args).sum(axis=2)
    return (dd_q0 + dd_q0.conj().transpose(0, 2, 1)) / 2


def get_dipole_dipole(
    dd_q0: NDArray[np.cdouble],
    q_cart: NDArray[np.double],
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    factor: float,
    Lambda: float,
    q_direction_cart: NDArray[np.double] | None = None,
) -> NDArray[np.cdouble]:
    """Return the dipole-dipole part dd(q).

    See "Definition" and "Parameters common to the functions" in the docstring
    of this module.
    ``dd_q0`` is given by ``get_dipole_dipole_q0`` with the same Lambda.

    Returns
    -------
    ndarray
        shape=(num_patom, 3, num_patom, 3), dtype='cdouble'

    """
    args = (q_cart, born, dielectric, rec_lat, positions, Lambda)
    dd = get_reciprocal_sum(*args, q_direction_cart=q_direction_cart)
    dd += get_real_space_sum(*args)
    for j in range(len(positions)):
        dd[j, :, j, :] -= dd_q0[j]
    return dd * factor


def get_d_dipole_dipole(
    q_cart: NDArray[np.double],
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    factor: float,
    Lambda: float,
    q_direction_cart: NDArray[np.double] | None = None,
) -> NDArray[np.cdouble]:
    """Return the derivative of the dipole-dipole part with respect to q.

    dd_q0 does not depend on q and does not contribute.  See
    ``get_d_reciprocal_sum`` for ``q_direction_cart``.

    Returns
    -------
    ndarray
        The first axis is the Cartesian component of q.
        shape=(3, num_patom, 3, num_patom, 3), dtype='cdouble'

    """
    args = (q_cart, born, dielectric, rec_lat, positions, Lambda)
    d_dd = get_d_reciprocal_sum(*args, q_direction_cart=q_direction_cart)
    d_dd += get_d_real_space_sum(*args)
    return d_dd * factor


def _get_G_vectors(
    q_cart: NDArray[np.double],
    eps: NDArray[np.double],
    rec_lat: NDArray[np.double],
    Lambda: float,
) -> NDArray[np.double]:
    """Return the vectors G with exp(-B(q + G) / (4 Lambda^2)) > EXP_CUTOFF."""
    cutoff = -4 * Lambda**2 * np.log(EXP_CUTOFF)
    return get_lattice_vectors_in_ellipsoid(rec_lat, eps, q_cart, cutoff)


def _get_atom_phases(
    G: NDArray[np.double], positions: NDArray[np.double]
) -> NDArray[np.cdouble]:
    """Return p_j = exp(2 pi i G.r_j) of the atoms.

    phonors takes the origin at the first atom, which does not change
    p_j conj(p_j').

    See "Parameters common to the functions" in the docstring of this module.

    """
    return np.exp(2j * np.pi * (positions @ G))


def _get_real_space_terms(
    j: int,
    jp: int,
    born: NDArray[np.double],
    dielectric: NDArray[np.double],
    rec_lat: NDArray[np.double],
    positions: NDArray[np.double],
    Lambda: float,
) -> tuple[NDArray[np.double], NDArray[np.double]]:
    """Return the terms of the real-space sum for the pair of atoms (j, j').

    The real-space sum is

        sum_l M_aa'(r) exp(2 pi i q.r),    r = r_j' + l - r_j,

    where M_aa'(r) is defined in the docstring of this module.  This function
    returns r and M_aa'(r) of all l that are included.  They do not depend on q
    and are used for both the sum and its derivative.

    Returns
    -------
    r : ndarray
        Vectors r = r_j' + l - r_j with exp(-y^2) > EXP_CUTOFF except for r = 0.
        shape=(num_vectors, 3), dtype='double'
    M : ndarray
        M_aa'(r).
        shape=(num_vectors, 3, 3), dtype='double'

    """
    eps = get_symmetric_part(dielectric)
    eps_inv = np.linalg.inv(eps)
    lattice = np.linalg.inv(rec_lat).T
    volume = abs(np.linalg.det(lattice))
    L = 2 * np.pi * abs(Lambda)

    diff = positions[jp] - positions[j]
    lattice_vecs = get_lattice_vectors_in_ellipsoid(
        lattice, eps_inv, diff, -np.log(EXP_CUTOFF) / L**2
    )
    if j == jp:
        lattice_vecs = lattice_vecs[np.any(lattice_vecs != 0, axis=1)]
    r = diff + lattice_vecs

    x = L * r @ eps_inv
    y = L * np.sqrt(np.einsum("ni,ij,nj->n", r, eps_inv, r))
    gauss = 2 / np.sqrt(np.pi) * np.exp(-(y**2))
    xx_coef = (3 * erfc(y) / y**3 + gauss * (3 / y**2 + 2)) / y**2
    eps_coef = erfc(y) / y**3 + gauss / y**2
    H = np.einsum("n,nb,nc->nbc", xx_coef, x, x)
    H -= np.einsum("n,bc->nbc", eps_coef, eps_inv)

    prefactor = -volume / (4 * np.pi) * L**3 / np.sqrt(np.linalg.det(eps))
    M = prefactor * np.einsum("ba,nbc,cd->nad", born[j], H, born[jp])
    return r, M
