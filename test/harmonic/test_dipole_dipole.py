# SPDX-License-Identifier: BSD-3-Clause
"""Tests of phonors against the Python reference of the dipole-dipole part."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from phonopy import Phonopy
from phonopy.harmonic.dipole_dipole import (
    EXP_CUTOFF,
    get_d_dipole_dipole,
    get_d_reciprocal_sum,
    get_dipole_dipole,
    get_dipole_dipole_q0,
    get_lattice_vectors_in_ellipsoid,
    get_real_space_sum,
    get_reciprocal_sum,
    get_reciprocal_sum_over_atoms_at_gamma,
)
from phonopy.harmonic.dynamical_matrix import DynamicalMatrixGL

phonors = pytest.importorskip("phonors")

# (q, q_direction) in reduced coordinates.  Some q-points are outside the first
# Brillouin zone, and one of them is a reciprocal lattice vector.
QPOINTS = [
    ([0, 0, 0], None),
    ([0, 0, 0], [1, 0.5, 0.2]),
    ([0.1, 0.2, 0.3], None),
    ([0.5, 0, 0], None),
    ([-3.1, 2, 5.2], None),
    ([1, 1, 0], [1, 0.5, 0.2]),
]


def _get_dynmat(
    ph: Phonopy, Lambda_ratio: float = 1, dielectric: NDArray[np.double] | None = None
) -> DynamicalMatrixGL:
    """Return dynamical matrix instance with Lambda multiplied by Lambda_ratio."""
    assert ph.force_constants is not None
    assert ph.nac_params is not None
    nac_params = dict(ph.nac_params)
    if dielectric is not None:
        nac_params["dielectric"] = dielectric
    args = (ph.supercell, ph.primitive, ph.force_constants)
    Lambda = DynamicalMatrixGL(*args, nac_params=nac_params)._Lambda
    return DynamicalMatrixGL(
        *args, nac_params={**nac_params, "Lambda": Lambda * Lambda_ratio}
    )


@pytest.fixture(
    params=[
        ("ph_nacl", None),
        ("ph_tio2", None),
        ("ph_tio2", np.array([[6.0, 1.0, 0.0], [0.4, 5.0, 0.0], [0.0, 0.0, 1.2]])),
    ],
    ids=["NaCl", "TiO2", "TiO2-anisotropic"],
)
def ph_and_dielectric(
    request: pytest.FixtureRequest,
) -> tuple[Phonopy, NDArray[np.double] | None]:
    """Return Phonopy instance and dielectric constant used instead of its own.

    The dielectric constant of the last case is not that of TiO2.  It is strongly
    anisotropic and has an antisymmetric part, which has no effect.

    """
    name, dielectric = request.param
    return request.getfixturevalue(name), dielectric


@pytest.mark.parametrize("Lambda_ratio", [0.5, 1, 2])
def test_dipole_dipole_matches_phonors(
    ph_and_dielectric: tuple[Phonopy, NDArray[np.double] | None], Lambda_ratio: float
):
    """Test dd(q), dd_q0, and the derivative of dd(q) against phonors.

    With the small Lambda, most of dd(q) comes from the real-space sum.  The
    derivative at the Gamma point vanishes in NaCl by the inversion symmetry.

    """
    ph, dielectric = ph_and_dielectric
    dm = _get_dynmat(ph, Lambda_ratio, dielectric)
    num_patom = len(dm.primitive)
    rec_lat = np.array(np.linalg.inv(dm.primitive.cell), dtype="double", order="C")
    crystal = (dm.born, dm.dielectric_constant, rec_lat, dm.primitive.positions)

    dd_q0 = np.zeros((num_patom, 3, 3), dtype="cdouble")
    phonors.recip_dipole_dipole_q0(dd_q0, *crystal, dm._Lambda)
    assert np.abs(dd_q0).max() > 1e-2
    dd_q0_py = get_dipole_dipole_q0(*crystal, dm._Lambda)
    np.testing.assert_allclose(dd_q0_py, dd_q0, rtol=0, atol=1e-12)

    d_dd_max = 0.0
    for q, q_direction in QPOINTS:
        q_cart = rec_lat @ q
        n_cart = None if q_direction is None else rec_lat @ q_direction
        args = (q_cart, *crystal, dm.nac_factor, dm._Lambda, n_cart)

        dd = np.zeros((num_patom, 3, num_patom, 3), dtype="cdouble")
        phonors.recip_dipole_dipole(dd, dd_q0, *args)
        np.testing.assert_allclose(
            get_dipole_dipole(dd_q0_py, *args), dd, rtol=0, atol=1e-11
        )

        d_dd = np.zeros((3, num_patom, 3, num_patom, 3), dtype="cdouble")
        phonors.derivative_recip_dipole_dipole(d_dd, *args)
        d_dd_max = max(d_dd_max, np.abs(d_dd).max())
        np.testing.assert_allclose(get_d_dipole_dipole(*args), d_dd, rtol=0, atol=1e-10)
    assert d_dd_max > 1e-2


def test_dipole_dipole_independent_of_Lambda(ph_tio2: Phonopy):
    """Test that dd(q) of the Python reference does not depend on Lambda.

    Each of the two sums depends on Lambda.

    """

    def run(Lambda_ratio: float) -> tuple[NDArray, NDArray, NDArray]:
        dm = _get_dynmat(ph_tio2, Lambda_ratio)
        rec_lat = np.linalg.inv(dm.primitive.cell)
        crystal = (dm.born, dm.dielectric_constant, rec_lat, dm.primitive.positions)
        q_cart = rec_lat @ [0.1, 0.2, 0.3]
        dd_q0 = get_dipole_dipole_q0(*crystal, dm._Lambda)
        return (
            get_dipole_dipole(dd_q0, q_cart, *crystal, 1.0, dm._Lambda),
            get_reciprocal_sum(q_cart, *crystal, dm._Lambda),
            get_real_space_sum(q_cart, *crystal, dm._Lambda),
        )

    dd, recip_sum, real_sum = run(1)
    dd_half, recip_sum_half, real_sum_half = run(0.5)
    assert np.abs(recip_sum - recip_sum_half).max() > 1e-2
    assert np.abs(real_sum - real_sum_half).max() > 1e-2
    np.testing.assert_allclose(dd, dd_half, rtol=0, atol=1e-12)


def test_dynamical_matrix_matches_phonors(
    ph_and_dielectric: tuple[Phonopy, NDArray[np.double] | None],
):
    """Test the dynamical matrices of the Python reference against phonors."""
    ph, dielectric = ph_and_dielectric
    dm = _get_dynmat(ph, dielectric=dielectric)
    for q, q_direction in QPOINTS:
        _q = np.array(q, dtype="double")
        _q_direction = None if q_direction is None else np.array(q_direction)
        dm._compute_dynamical_matrix(_q, _q_direction)
        assert dm.dynamical_matrix is not None
        dynmat = dm.dynamical_matrix.copy()
        dm._run_py_compute_dynamical_matrix(_q, _q_direction)
        np.testing.assert_allclose(dm.dynamical_matrix, dynmat, rtol=0, atol=1e-12)


def test_reciprocal_sum_matches_definition():
    """Test the order of the calculation in the reciprocal-space sum.

    The sum is compared with that of the terms calculated one by one for each G
    and each pair of atoms as in the definition.  Its derivative is compared with
    the central finite difference, and the sum over the second atom at q = 0 with
    that of the blocks.  The crystal is oblique, and the Born effective charges
    are neither symmetric nor neutral in total.

    """
    rng = np.random.default_rng(0)
    cell = np.array([[4.0, 0.3, 0.0], [1.5, 5.0, 0.2], [-0.8, 1.1, 6.0]])
    rec_lat = np.linalg.inv(cell)
    positions = rng.uniform(0, 1, (3, 3)) @ cell
    born = rng.uniform(-2, 2, (3, 3, 3))
    eps = np.array([[3.0, 0.4, 0.1], [0.4, 2.0, -0.2], [0.1, -0.2, 5.0]])
    Lambda = 0.15
    crystal = (born, eps, rec_lat, positions, Lambda)

    q_cart = rec_lat @ [0.1, 0.2, 0.3]
    recip_sum_ref = np.zeros((3, 3, 3, 3), dtype="cdouble")
    G_vectors = get_lattice_vectors_in_ellipsoid(
        rec_lat, eps, q_cart, -4 * Lambda**2 * np.log(EXP_CUTOFF)
    )
    assert len(G_vectors) > 50
    for G in G_vectors:
        Q = q_cart + G
        B = Q @ eps @ Q
        for j, jp in np.ndindex(3, 3):
            phase = np.exp(2j * np.pi * G @ (positions[j] - positions[jp]))
            QZ_QZ = np.outer(Q @ born[j], Q @ born[jp])
            recip_sum_ref[j, :, jp, :] += (
                QZ_QZ / B * np.exp(-B / (4 * Lambda**2)) * phase
            )
    recip_sum = get_reciprocal_sum(q_cart, *crystal)
    np.testing.assert_allclose(recip_sum, recip_sum_ref, rtol=0, atol=1e-12)

    step = 1e-5
    d_recip_sum_ref = [
        (
            get_reciprocal_sum(q_cart + dq, *crystal)
            - get_reciprocal_sum(q_cart - dq, *crystal)
        )
        / (2 * step)
        for dq in np.eye(3) * step
    ]
    d_recip_sum = get_d_reciprocal_sum(q_cart, *crystal)
    assert np.abs(d_recip_sum).max() > 1
    np.testing.assert_allclose(d_recip_sum, d_recip_sum_ref, rtol=0, atol=1e-6)

    atom_sum = get_reciprocal_sum_over_atoms_at_gamma(*crystal)
    assert np.abs(atom_sum).max() > 1e-2
    np.testing.assert_allclose(
        atom_sum,
        get_reciprocal_sum(np.zeros(3), *crystal).sum(axis=2),
        rtol=0,
        atol=1e-12,
    )
