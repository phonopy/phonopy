# SPDX-License-Identifier: BSD-3-Clause
"""Tests for dynamical matrix classes."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
from numpy.typing import NDArray

import phonopy
from phonopy import Phonopy
from phonopy.harmonic.dynamical_matrix import (
    DynamicalMatrix,
    DynamicalMatrixGL,
    DynamicalMatrixNAC,
    DynamicalMatrixWang,
    diagonalize_dynamical_matrices,
    get_dynamical_matrices_at_qpoints,
    get_dynamical_matrix,
    get_phonons_at_qpoints,
)

cwd = pathlib.Path(__file__).parent.parent

dynmat_ref_000 = [
    0.052897,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.042597,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.052897,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.042597,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.052897,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.042597,
    0.000000,
    -0.042597,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.034302,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.042597,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.034302,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    -0.042597,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.034302,
    0.000000,
]


dynmat_ref_252525 = [
    0.075295,
    0.000000,
    0.016777,
    0.000000,
    0.016777,
    0.000000,
    -0.040182,
    0.000000,
    -0.004226,
    0.000000,
    -0.004226,
    0.000000,
    0.016777,
    0.000000,
    0.075295,
    0.000000,
    0.016777,
    0.000000,
    -0.004226,
    0.000000,
    -0.040182,
    0.000000,
    -0.004226,
    0.000000,
    0.016777,
    0.000000,
    0.016777,
    0.000000,
    0.075295,
    0.000000,
    -0.004226,
    0.000000,
    -0.004226,
    0.000000,
    -0.040182,
    0.000000,
    -0.040182,
    0.000000,
    -0.004226,
    0.000000,
    -0.004226,
    0.000000,
    0.055704,
    0.000000,
    0.011621,
    0.000000,
    0.011621,
    0.000000,
    -0.004226,
    0.000000,
    -0.040182,
    0.000000,
    -0.004226,
    0.000000,
    0.011621,
    0.000000,
    0.055704,
    0.000000,
    0.011621,
    0.000000,
    -0.004226,
    0.000000,
    -0.004226,
    0.000000,
    -0.040182,
    0.000000,
    0.011621,
    0.000000,
    0.011621,
    0.000000,
    0.055704,
    0.000000,
]

dynmat_gonze_lee_ref_252525 = [
    0.081339,
    0.000000,
    0.029509,
    0.000000,
    0.029509,
    0.000000,
    -0.045098,
    0.000000,
    -0.015204,
    0.000000,
    -0.015204,
    0.000000,
    0.029509,
    0.000000,
    0.081339,
    0.000000,
    0.029509,
    0.000000,
    -0.015204,
    0.000000,
    -0.045098,
    0.000000,
    -0.015204,
    0.000000,
    0.029509,
    0.000000,
    0.029509,
    0.000000,
    0.081339,
    0.000000,
    -0.015204,
    0.000000,
    -0.015204,
    0.000000,
    -0.045098,
    0.000000,
    -0.045098,
    0.000000,
    -0.015204,
    0.000000,
    -0.015204,
    0.000000,
    0.059623,
    0.000000,
    0.019878,
    0.000000,
    0.019878,
    0.000000,
    -0.015204,
    0.000000,
    -0.045098,
    0.000000,
    -0.015204,
    0.000000,
    0.019878,
    0.000000,
    0.059623,
    0.000000,
    0.019878,
    0.000000,
    -0.015204,
    0.000000,
    -0.015204,
    0.000000,
    -0.045098,
    0.000000,
    0.019878,
    0.000000,
    0.019878,
    0.000000,
    0.059623,
    0.000000,
]


dynmat_wang_ref_252525 = [
    0.081339,
    -0.000000,
    0.022821,
    0.000000,
    0.022821,
    0.000000,
    -0.045098,
    -0.000000,
    -0.009142,
    -0.000000,
    -0.009142,
    0.000000,
    0.022821,
    0.000000,
    0.081339,
    0.000000,
    0.022821,
    0.000000,
    -0.009142,
    0.000000,
    -0.045098,
    0.000000,
    -0.009142,
    0.000000,
    0.022821,
    0.000000,
    0.022821,
    0.000000,
    0.081339,
    0.000000,
    -0.009142,
    0.000000,
    -0.009142,
    0.000000,
    -0.045098,
    0.000000,
    -0.045098,
    0.000000,
    -0.009142,
    0.000000,
    -0.009142,
    0.000000,
    0.059623,
    0.000000,
    0.015541,
    0.000000,
    0.015541,
    0.000000,
    -0.009142,
    0.000000,
    -0.045098,
    0.000000,
    -0.009142,
    0.000000,
    0.015541,
    0.000000,
    0.059623,
    0.000000,
    0.015541,
    0.000000,
    -0.009142,
    0.000000,
    -0.009142,
    0.000000,
    -0.045098,
    0.000000,
    0.015541,
    0.000000,
    0.015541,
    -0.000000,
    0.059623,
    0.000000,
]

dynmat_ref_555 = [
    0.091690,
    0.000000,
    0.033857,
    0.000000,
    0.033857,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.033857,
    0.000000,
    0.091690,
    0.000000,
    0.033857,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.033857,
    0.000000,
    0.033857,
    0.000000,
    0.091690,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.064909,
    0.000000,
    0.021086,
    0.000000,
    0.021086,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.021086,
    0.000000,
    0.064909,
    0.000000,
    0.021086,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.000000,
    0.021086,
    0.000000,
    0.021086,
    0.000000,
    0.064909,
    0.000000,
]


@pytest.mark.parametrize(
    "is_compact_fc,use_python",
    [(True, False), (False, False), (True, True), (False, True)],
)
def test_dynmat(
    ph_nacl_nonac: Phonopy,
    ph_nacl_nonac_compact_fc: Phonopy,
    is_compact_fc: bool,
    use_python: bool,
):
    """Test dynamical matrix of NaCl in compiled and Python implementations.

    1. Without NAC.
    2. Without NAC with compact fc2.

    """
    if is_compact_fc:
        ph = ph_nacl_nonac_compact_fc
    else:
        ph = ph_nacl_nonac
    dynmat = ph.dynamical_matrix
    _test_dynmat(dynmat, use_python=use_python)
    _test_dynmat_252525(dynmat, dynmat_ref_252525, use_python=use_python)


def test_dynmat_without_hermitianize(ph_tipn3: Phonopy):
    """Test dynamical matrix of TiPN3 without hermitianization.

    Born effective charges and dielectric constant symmetrized by Phonopy
    are taken from its dynamical matrix.

    """
    ph = ph_tipn3
    assert ph.force_constants is not None
    assert ph.nac_params is not None
    dm = ph.dynamical_matrix
    assert isinstance(dm, DynamicalMatrixNAC)
    nac_params = {
        "born": dm.born,
        "dielectric": dm.dielectric_constant,
        "factor": ph.nac_params["factor"],
    }
    dynmats = []
    for _nac_params in (None, nac_params):
        dm_no_H = get_dynamical_matrix(
            ph.force_constants,
            ph.supercell,
            ph.primitive,
            nac_params=_nac_params,
            hermitianize=False,
        )
        dm_no_H.run([0.1, 0.2, 0.3])
        dynmats.append(dm_no_H.dynamical_matrix.copy().view("double").ravel())
    dynmat, dynmat_nac = dynmats

    # for v, v_nac in zip(
    #     dynmat, dynmat_nac
    # ):
    #     print(f"[{v:.6f}, {v_nac:.6f}],")

    dynmat_ref = [
        [0.246182, 0.307272],
        [0.000000, 0.000000],
        [-0.000000, -0.029119],
        [-0.000000, 0.000000],
        [-0.000000, 0.064382],
        [-0.009648, -0.009648],
        [-0.001231, 0.040164],
        [0.026915, 0.023644],
        [-0.047527, -0.092873],
        [0.024870, 0.022167],
        [0.078951, 0.162235],
        [0.077734, 0.077139],
        [-0.084303, -0.157220],
        [-0.001023, 0.014145],
        [0.009297, 0.097007],
        [-0.080021, -0.082182],
        [-0.023184, -0.098696],
        [-0.018592, -0.017667],
        [-0.107065, -0.141224],
        [-0.005219, -0.006211],
        [0.009112, 0.029925],
        [-0.010045, -0.008524],
        [-0.080001, -0.212950],
        [-0.001242, 0.002261],
        [-0.083587, -0.160020],
        [-0.007829, 0.002031],
        [0.015321, 0.021316],
        [0.080391, 0.076889],
        [-0.007518, -0.046121],
        [-0.019975, -0.020476],
        [-0.000000, -0.029119],
        [-0.000000, -0.000000],
        [0.515422, 0.518938],
        [-0.000000, 0.000000],
        [-0.000000, -0.019545],
        [-0.000000, -0.000000],
        [-0.018988, -0.033320],
        [0.009936, 0.009082],
        [-0.259304, -0.248647],
        [0.154188, 0.149243],
        [-0.015551, -0.042299],
        [-0.029717, -0.026716],
        [-0.002328, 0.022343],
        [-0.001161, -0.002281],
        [-0.235996, -0.273439],
        [0.131157, 0.113701],
        [0.032138, 0.058107],
        [-0.022431, -0.016702],
        [0.011156, 0.026933],
        [-0.012299, -0.011145],
        [0.022446, 0.018680],
        [-0.102197, -0.100718],
        [0.024527, 0.063315],
        [0.022247, 0.013741],
        [0.005636, 0.031334],
        [0.007996, 0.005632],
        [-0.293945, -0.279276],
        [-0.063835, -0.041604],
        [-0.050716, -0.033398],
        [-0.017157, -0.007532],
        [0.000000, 0.064382],
        [0.009648, 0.009648],
        [-0.000000, -0.019545],
        [0.000000, 0.000000],
        [0.482365, 0.501298],
        [-0.000000, -0.000000],
        [0.069733, 0.104311],
        [-0.012492, -0.012739],
        [-0.016992, -0.052129],
        [-0.032472, -0.028529],
        [-0.124116, -0.071818],
        [-0.104352, -0.073263],
        [-0.011267, -0.076237],
        [0.024675, 0.024813],
        [0.149603, 0.200770],
        [-0.080175, -0.057649],
        [-0.153260, -0.190855],
        [0.115963, 0.082074],
        [-0.029131, -0.067311],
        [0.020081, 0.021087],
        [0.005702, 0.020397],
        [0.005172, 0.001949],
        [-0.228644, -0.310719],
        [-0.294325, -0.287881],
        [-0.023853, -0.087870],
        [0.026147, 0.027485],
        [-0.120559, -0.103224],
        [0.054516, 0.027517],
        [-0.131398, -0.140758],
        [0.063685, 0.023709],
        [-0.001231, 0.040164],
        [-0.026915, -0.023644],
        [-0.018988, -0.033320],
        [-0.009936, -0.009082],
        [0.069733, 0.104311],
        [0.012492, 0.012739],
        [0.820024, 0.844377],
        [-0.000000, 0.000000],
        [0.000000, -0.036730],
        [0.000000, -0.000000],
        [-0.000000, 0.061821],
        [-0.066257, -0.066257],
        [-0.108498, -0.144853],
        [-0.017181, -0.025685],
        [0.045681, 0.104346],
        [-0.057560, -0.059583],
        [-0.040677, -0.089840],
        [0.053806, 0.055827],
        [-0.789005, -0.815957],
        [0.276959, 0.280367],
        [0.001859, 0.016101],
        [0.005062, 0.003218],
        [0.022220, -0.054501],
        [0.071625, 0.071497],
        [-0.120159, -0.160136],
        [0.005222, -0.000279],
        [-0.019361, -0.015161],
        [0.049779, 0.054722],
        [-0.024440, -0.048506],
        [0.052289, 0.055048],
        [-0.047527, -0.092873],
        [-0.024870, -0.022167],
        [-0.259304, -0.248647],
        [-0.154188, -0.149243],
        [-0.016992, -0.052129],
        [0.032472, 0.028529],
        [0.000000, -0.036730],
        [0.000000, 0.000000],
        [1.395941, 1.409971],
        [-0.000000, 0.000000],
        [-0.000000, -0.059381],
        [0.000000, 0.000000],
        [0.028257, 0.082800],
        [0.010674, 0.009359],
        [-0.505309, -0.583570],
        [-0.390639, -0.364103],
        [0.344338, 0.396667],
        [0.217636, 0.208176],
        [0.003265, 0.037423],
        [0.008889, 0.004467],
        [-0.198528, -0.204786],
        [0.096268, 0.093733],
        [0.062267, 0.135676],
        [-0.022870, -0.007908],
        [0.041317, 0.093110],
        [0.008775, 0.015770],
        [-0.693907, -0.660952],
        [0.003080, -0.030473],
        [-0.445378, -0.410492],
        [-0.040824, -0.054973],
        [0.078951, 0.162235],
        [-0.077734, -0.077139],
        [-0.015551, -0.042299],
        [0.029717, 0.026716],
        [-0.124116, -0.071818],
        [0.104352, 0.073263],
        [0.000000, 0.061821],
        [0.066257, 0.066257],
        [-0.000000, -0.059381],
        [-0.000000, -0.000000],
        [1.400913, 1.444700],
        [-0.000000, 0.000000],
        [-0.026670, -0.126276],
        [0.050024, 0.054687],
        [0.498375, 0.580447],
        [0.291571, 0.264758],
        [-0.487754, -0.552715],
        [-0.326309, -0.287700],
        [0.014924, -0.038146],
        [0.034324, 0.034235],
        [-0.010796, 0.010376],
        [0.003965, 0.008280],
        [-0.599843, -0.703997],
        [0.393903, 0.301895],
        [-0.048399, -0.145202],
        [0.032525, 0.035706],
        [-0.495586, -0.478477],
        [-0.163608, -0.131813],
        [-0.520624, -0.545131],
        [-0.171737, -0.125565],
        [-0.084303, -0.157220],
        [0.001023, -0.014145],
        [-0.002328, 0.022343],
        [0.001161, 0.002281],
        [-0.011267, -0.076237],
        [-0.024675, -0.024813],
        [-0.108498, -0.144853],
        [0.017181, 0.025685],
        [0.028257, 0.082800],
        [-0.010674, -0.009359],
        [-0.026670, -0.126276],
        [-0.050024, -0.054687],
        [0.567230, 0.638442],
        [-0.000000, 0.000000],
        [0.000000, -0.111381],
        [0.039170, 0.039170],
        [-0.000000, 0.091125],
        [0.030613, 0.030613],
        [-0.029852, 0.012217],
        [0.062189, 0.060366],
        [-0.046011, -0.066080],
        [-0.018681, -0.018502],
        [0.140941, 0.270872],
        [0.040334, 0.040953],
        [-0.052209, 0.017643],
        [-0.060516, -0.060378],
        [-0.042993, -0.047500],
        [0.074714, 0.075016],
        [-0.025216, 0.022677],
        [0.056896, 0.056984],
        [0.009297, 0.097007],
        [0.080021, 0.082182],
        [-0.235996, -0.273439],
        [-0.131157, -0.113701],
        [0.149603, 0.200770],
        [0.080175, 0.057649],
        [0.045681, 0.104346],
        [0.057560, 0.059583],
        [-0.505309, -0.583570],
        [0.390639, 0.364103],
        [0.498375, 0.580447],
        [-0.291571, -0.264758],
        [0.000000, -0.111381],
        [-0.039170, -0.039170],
        [2.510098, 2.587956],
        [0.000000, 0.000000],
        [-1.197668, -1.263892],
        [0.000000, -0.000000],
        [-0.068923, -0.121225],
        [-0.042748, -0.042612],
        [-0.144722, -0.109085],
        [0.109160, 0.112031],
        [0.166564, 0.040349],
        [-0.053277, -0.063747],
        [-0.042993, -0.148164],
        [0.074714, 0.075075],
        [-0.786906, -0.769344],
        [-0.022206, -0.023915],
        [-0.134648, -0.159735],
        [-0.025824, -0.026799],
        [-0.023184, -0.098696],
        [0.018592, 0.017667],
        [0.032138, 0.058107],
        [0.022431, 0.016702],
        [-0.153260, -0.190855],
        [-0.115963, -0.082074],
        [-0.040677, -0.089840],
        [-0.053806, -0.055827],
        [0.344338, 0.396667],
        [-0.217636, -0.208176],
        [-0.487754, -0.552715],
        [0.326309, 0.287700],
        [-0.000000, 0.091125],
        [-0.030613, -0.030613],
        [-1.197668, -1.263892],
        [0.000000, 0.000000],
        [1.112969, 1.161613],
        [0.000000, 0.000000],
        [0.104091, 0.148207],
        [0.067052, 0.067113],
        [0.209195, 0.186341],
        [-0.135690, -0.136797],
        [-0.158517, -0.053247],
        [0.046285, 0.060707],
        [0.025216, 0.115595],
        [-0.056896, -0.057066],
        [0.134648, 0.113586],
        [0.025824, 0.026275],
        [0.164443, 0.177332],
        [0.006806, 0.007153],
        [-0.107065, -0.141224],
        [0.005219, 0.006211],
        [0.011156, 0.026933],
        [0.012299, 0.011145],
        [-0.029131, -0.067311],
        [-0.020081, -0.021087],
        [-0.789005, -0.815957],
        [-0.276959, -0.280367],
        [0.003265, 0.037423],
        [-0.008889, -0.004467],
        [0.014924, -0.038146],
        [-0.034324, -0.034235],
        [-0.029852, 0.012217],
        [-0.062189, -0.060366],
        [-0.068923, -0.121225],
        [0.042748, 0.042612],
        [0.104091, 0.148207],
        [-0.067052, -0.067113],
        [1.729199, 1.753307],
        [0.000000, 0.000000],
        [0.000000, -0.015160],
        [0.000000, -0.000000],
        [-0.000000, 0.088472],
        [-0.055503, -0.055503],
        [-0.053697, -0.007943],
        [-0.033430, -0.032245],
        [0.022943, 0.018396],
        [-0.064929, -0.065496],
        [0.065763, 0.086691],
        [-0.083249, -0.083431],
        [0.009112, 0.029925],
        [0.010045, 0.008524],
        [0.022446, 0.018680],
        [0.102197, 0.100718],
        [0.005702, 0.020397],
        [-0.005172, -0.001949],
        [0.001859, 0.016101],
        [-0.005062, -0.003218],
        [-0.198528, -0.204786],
        [-0.096268, -0.093733],
        [-0.010796, 0.010376],
        [-0.003965, -0.008280],
        [-0.046011, -0.066080],
        [0.018681, 0.018502],
        [-0.144722, -0.109085],
        [-0.109160, -0.112031],
        [0.209195, 0.186341],
        [0.135690, 0.136797],
        [0.000000, -0.015160],
        [-0.000000, 0.000000],
        [0.581692, 0.584106],
        [0.000000, -0.000000],
        [0.000000, -0.035432],
        [0.000000, 0.000000],
        [0.012461, -0.007208],
        [-0.040541, -0.040974],
        [-0.108391, -0.125808],
        [-0.104691, -0.101061],
        [-0.242565, -0.258059],
        [-0.091879, -0.090393],
        [-0.080001, -0.212950],
        [0.001242, -0.002261],
        [0.024527, 0.063315],
        [-0.022247, -0.013741],
        [-0.228644, -0.310719],
        [0.294325, 0.287881],
        [0.022220, -0.054501],
        [-0.071625, -0.071497],
        [0.062267, 0.135676],
        [0.022870, 0.007908],
        [-0.599843, -0.703997],
        [-0.393903, -0.301895],
        [0.140941, 0.270872],
        [-0.040334, -0.040953],
        [0.166564, 0.040349],
        [0.053277, 0.063747],
        [-0.158517, -0.053247],
        [-0.046285, -0.060707],
        [0.000000, 0.088472],
        [0.055503, 0.055503],
        [0.000000, -0.035432],
        [-0.000000, -0.000000],
        [2.199008, 2.289599],
        [-0.000000, 0.000000],
        [0.127628, 0.251213],
        [-0.023512, -0.023308],
        [-0.301551, -0.311548],
        [-0.012477, -0.024988],
        [-0.233111, -0.181016],
        [0.003216, -0.014562],
        [-0.083587, -0.160020],
        [0.007829, -0.002031],
        [0.005636, 0.031334],
        [-0.007996, -0.005632],
        [-0.023853, -0.087870],
        [-0.026147, -0.027485],
        [-0.120159, -0.160136],
        [-0.005222, 0.000279],
        [0.041317, 0.093110],
        [-0.008775, -0.015770],
        [-0.048399, -0.145202],
        [-0.032525, -0.035706],
        [-0.052209, 0.017643],
        [0.060516, 0.060378],
        [-0.042993, -0.148164],
        [-0.074714, -0.075075],
        [0.025216, 0.115595],
        [0.056896, 0.057066],
        [-0.053697, -0.007943],
        [0.033430, 0.032245],
        [0.012461, -0.007208],
        [0.040541, 0.040974],
        [0.127628, 0.251213],
        [0.023512, 0.023308],
        [0.567230, 0.638442],
        [-0.000000, -0.000000],
        [-0.000000, -0.014082],
        [-0.039170, -0.039170],
        [0.000000, 0.042523],
        [0.030613, 0.030613],
        [0.015321, 0.021316],
        [-0.080391, -0.076889],
        [-0.293945, -0.279276],
        [0.063835, 0.041604],
        [-0.120559, -0.103224],
        [-0.054516, -0.027517],
        [-0.019361, -0.015161],
        [-0.049779, -0.054722],
        [-0.693907, -0.660952],
        [-0.003080, 0.030473],
        [-0.495586, -0.478477],
        [0.163608, 0.131813],
        [-0.042993, -0.047500],
        [-0.074714, -0.075016],
        [-0.786906, -0.769344],
        [0.022206, 0.023915],
        [0.134648, 0.113586],
        [-0.025824, -0.026275],
        [0.022943, 0.018396],
        [0.064929, 0.065496],
        [-0.108391, -0.125808],
        [0.104691, 0.101061],
        [-0.301551, -0.311548],
        [0.012477, 0.024988],
        [-0.000000, -0.014082],
        [0.039170, 0.039170],
        [2.510098, 2.478779],
        [-0.000000, -0.000000],
        [1.197668, 1.167764],
        [-0.000000, 0.000000],
        [-0.007518, -0.046121],
        [0.019975, 0.020476],
        [-0.050716, -0.033398],
        [0.017157, 0.007532],
        [-0.131398, -0.140758],
        [-0.063685, -0.023709],
        [-0.024440, -0.048506],
        [-0.052289, -0.055048],
        [-0.445378, -0.410492],
        [0.040824, 0.054973],
        [-0.520624, -0.545131],
        [0.171737, 0.125565],
        [-0.025216, 0.022677],
        [-0.056896, -0.056984],
        [-0.134648, -0.159735],
        [0.025824, 0.026799],
        [0.164443, 0.177332],
        [-0.006806, -0.007153],
        [0.065763, 0.086691],
        [0.083249, 0.083431],
        [-0.242565, -0.258059],
        [0.091879, 0.090393],
        [-0.233111, -0.181016],
        [-0.003216, 0.014562],
        [0.000000, 0.042523],
        [-0.030613, -0.030613],
        [1.197668, 1.167764],
        [-0.000000, -0.000000],
        [1.112969, 1.103520],
        [0.000000, -0.000000],
    ]

    np.testing.assert_allclose(np.vstack((dynmat, dynmat_nac)).T, dynmat_ref, atol=1e-5)


@pytest.mark.parametrize("use_python", [False, True])
def test_dynmat_dense_svecs(ph_nacl_nonac_dense_svecs: Phonopy, use_python: bool):
    """Test with dense svecs."""
    ph = ph_nacl_nonac_dense_svecs
    dynmat = ph.dynamical_matrix
    _test_dynmat(dynmat, use_python=use_python)
    _test_dynmat_252525(dynmat, dynmat_ref_252525, use_python=use_python)


def test_dynmat_gonze_lee(ph_nacl: Phonopy):
    """Test with NAC by Gonze and Lee."""
    dynmat = ph_nacl.dynamical_matrix
    _test_dynmat_252525(dynmat, dynmat_gonze_lee_ref_252525)


def test_dynmat_gonze_lee_short_range_fc(ph_nacl: Phonopy):
    """Test force constants in dynamical matrix with NAC by Gonze and Lee."""
    # Test getter
    ph_nacl.dynamical_matrix.make_Gonze_nac_dataset()

    assert ph_nacl.dynamical_matrix._G_cutoff == pytest.approx(1.1584988384375283)
    assert ph_nacl.dynamical_matrix._Lambda == pytest.approx(0.14892840658607)
    np.testing.assert_allclose(
        ph_nacl.dynamical_matrix._dd_q0.view("double").ravel(),
        [
            0.2883582,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.2883582,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.2883582,
            0.0,
            0.2883582,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.2883582,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.2883582,
            0.0,
        ],
        atol=1e-5,
    )
    fc = ph_nacl.dynamical_matrix.force_constants
    sr_fc = ph_nacl.dynamical_matrix.short_range_force_constants
    np.testing.assert_allclose(
        np.diag(fc[0, 1]), [-0.3017767, 0.0049673, 0.0049673], atol=1e-5
    )
    np.testing.assert_allclose(
        np.diag(sr_fc[0, 1]), [-0.13937495, -0.04645899, -0.04645899], atol=1e-5
    )

    # Test setter.
    ph_nacl.dynamical_matrix.short_range_force_constants = fc
    sr_fc = ph_nacl.dynamical_matrix.short_range_force_constants
    np.testing.assert_allclose(
        np.diag(sr_fc[0, 1]), [-0.3017767, 0.0049673, 0.0049673], atol=1e-5
    )
    ph_nacl.dynamical_matrix.make_Gonze_nac_dataset()
    sr_fc = ph_nacl.dynamical_matrix.short_range_force_constants
    np.testing.assert_allclose(
        np.diag(sr_fc[0, 1]), [-0.13937495, -0.04645899, -0.04645899], atol=1e-5
    )


def test_dynmat_gonze_lee_with_full_terms(ph_nacl: Phonopy):
    """Test that with_full_terms is deprecated and ignored."""
    # REMOVE-AT-V5
    dynmat = ph_nacl.dynamical_matrix
    for with_full_terms in (True, False):
        with pytest.warns(DeprecationWarning, match="with_full_terms"):
            _dynmat = DynamicalMatrixGL(
                dynmat.supercell,
                dynmat.primitive,
                dynmat.force_constants,
                nac_params=ph_nacl.nac_params,
                with_full_terms=with_full_terms,
            )
        _test_dynmat_252525(_dynmat, dynmat_gonze_lee_ref_252525)


def test_dynmat_wang(ph_nacl_wang: Phonopy):
    """Test with NAC by Wang et al."""
    dynmat = ph_nacl_wang.dynamical_matrix
    _test_dynmat_252525(dynmat, dynmat_wang_ref_252525)


def test_wang_q_direction_only_at_gamma(ph_nacl_wang: Phonopy):
    """Test that q_direction of Wang's NAC is used only at the Gamma point.

    The dynamical matrices agree with those of the Python reference.

    """
    dm = ph_nacl_wang.dynamical_matrix
    assert isinstance(dm, DynamicalMatrixWang)
    q_direction = np.array([1.0, 0, 0])
    for q in ([0.0, 0, 0], [0.1, 0.2, 0.3], [0.5, 0.25, 0.1]):
        _q = np.array(q)
        dynmat = get_dynamical_matrices_at_qpoints(dm, _q)
        dynmat_dir = get_dynamical_matrices_at_qpoints(dm, _q, q_direction)
        if q == [0, 0, 0]:
            assert np.abs(dynmat_dir - dynmat).max() > 1e-2
        else:
            np.testing.assert_allclose(dynmat_dir, dynmat, rtol=0, atol=1e-14)
        dm._run_py_compute_dynamical_matrix(_q, q_direction)
        np.testing.assert_allclose(dm.dynamical_matrix, dynmat_dir, rtol=0, atol=1e-13)


def _run_dynmat(dynmat: DynamicalMatrix, q: list, use_python: bool) -> None:
    if use_python:
        dynmat._dynamical_matrix = dynmat._run_py_dynamical_matrix(
            np.array(q, dtype="double")
        )
    else:
        dynmat.run(q)


def _test_dynmat(dynmat: DynamicalMatrix, use_python: bool = False):
    dtype_complex = "c%d" % (np.dtype("double").itemsize * 2)
    _run_dynmat(dynmat, [0, 0, 0], use_python)
    dynmat_ref = (
        np.array(dynmat_ref_000, dtype="double").view(dtype=dtype_complex).reshape(6, 6)
    )
    np.testing.assert_allclose(dynmat.dynamical_matrix, dynmat_ref, atol=1e-5)

    _run_dynmat(dynmat, [0.5, 0.5, 0.5], use_python)
    dynmat_ref = (
        np.array(dynmat_ref_555, dtype="double").view(dtype=dtype_complex).reshape(6, 6)
    )
    np.testing.assert_allclose(dynmat.dynamical_matrix, dynmat_ref, atol=1e-5)


def _test_dynmat_252525(
    dynmat: DynamicalMatrix, dynmat_ref: list, use_python: bool = False
):
    dtype_complex = "c%d" % (np.dtype("double").itemsize * 2)
    _run_dynmat(dynmat, [0.25, 0.25, 0.25], use_python)
    # for row in dynmat.dynamical_matrix:
    #     print("".join(["%f, %f, " % (c.real, c.imag) for c in row]))

    np.testing.assert_allclose(
        dynmat.dynamical_matrix,
        np.array(dynmat_ref, dtype="double").view(dtype=dtype_complex).reshape(6, 6),
        atol=1e-5,
    )


def _max_subspace_projection_error(
    w_ref: NDArray, v_ref: NDArray, v_new: NDArray, tol_deg: float = 1e-6
) -> float:
    """Compare eigenvectors allowing phase and degenerate-subspace gauge.

    Bands are grouped by (near-)equal eigenvalue; for each group the
    projectors P = V V^H built from the reference and new bases are
    compared.  This is invariant to a per-band phase and to the choice of
    basis within a degenerate subspace, both of which are solver-dependent.

    """
    n = len(w_ref)
    max_err = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(w_ref[j] - w_ref[i]) < tol_deg:
            j += 1
        Vr = v_ref[:, i:j]
        Vn = v_new[:, i:j]
        Pr = Vr @ Vr.conj().T
        Pn = Vn @ Vn.conj().T
        max_err = max(max_err, float(np.max(np.abs(Pr - Pn))))
        i = j
    return max_err


_PARITY_QPOINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.5],
        [0.1, 0.2, 0.3],
        [0.25, 0.25, 0.0],
    ],
    dtype="double",
)


@pytest.mark.parametrize("ph_fixture", ["ph_nacl", "ph_si"])
def test_diagonalize_dynamical_matrices_phonors_vs_numpy(
    ph_fixture: str, request: pytest.FixtureRequest
):
    """Check that the phonors and NumPy diagonalization paths agree.

    Eigenvalues match to numerical precision; eigenvectors match up to a
    per-band phase and degenerate-subspace basis (subspace projection).

    """
    ph: Phonopy = request.getfixturevalue(ph_fixture)
    dynmat = get_dynamical_matrices_at_qpoints(ph.dynamical_matrix, _PARITY_QPOINTS)

    w_np, v_np = diagonalize_dynamical_matrices(
        dynmat, with_eigenvectors=True, lang="Python"
    )
    w_rs, v_rs = diagonalize_dynamical_matrices(
        dynmat, with_eigenvectors=True, lang="Rust"
    )
    assert v_np is not None and v_rs is not None

    np.testing.assert_allclose(w_np, w_rs, atol=1e-8)
    for q in range(len(_PARITY_QPOINTS)):
        err = _max_subspace_projection_error(w_np[q], v_np[q], v_rs[q])
        assert err < 1e-7, f"q-index {q}: subspace projection error {err:.3e}"

    # Values-only path must return the same eigenvalues and no eigenvectors.
    w_rs_vals, v_none = diagonalize_dynamical_matrices(
        dynmat, with_eigenvectors=False, lang="Rust"
    )
    assert v_none is None
    np.testing.assert_allclose(w_np, w_rs_vals, atol=1e-8)


def test_diagonalize_dynamical_matrices_non_destructive(ph_nacl: Phonopy):
    """The phonors path must not modify its input dynamical matrices."""
    dynmat = get_dynamical_matrices_at_qpoints(
        ph_nacl.dynamical_matrix, _PARITY_QPOINTS
    )
    dynmat_ref = dynmat.copy()
    diagonalize_dynamical_matrices(dynmat, with_eigenvectors=True, lang="Rust")
    np.testing.assert_array_equal(dynmat, dynmat_ref)
    # The values-only kernel must also leave the input untouched.
    diagonalize_dynamical_matrices(dynmat, with_eigenvectors=False, lang="Rust")
    np.testing.assert_array_equal(dynmat, dynmat_ref)


def test_get_phonons_at_qpoints(ph_nacl: Phonopy):
    """Test get_phonons_at_qpoints by NaCl with NAC.

    The frequencies agree with those of Phonopy.run_qpoints, and the
    eigenvectors diagonalize the dynamical matrices.

    """
    dm = ph_nacl.dynamical_matrix
    assert dm is not None
    factor = ph_nacl.unit_conversion_factor
    freqs, eigvecs = get_phonons_at_qpoints(dm, _PARITY_QPOINTS, factor)
    assert eigvecs is not None
    ph_nacl.run_qpoints(_PARITY_QPOINTS)
    assert ph_nacl.qpoints is not None
    np.testing.assert_allclose(freqs, ph_nacl.qpoints.frequencies, atol=1e-8)

    dynmats = get_dynamical_matrices_at_qpoints(dm, _PARITY_QPOINTS)
    eigvals = np.sign(freqs) * (freqs / factor) ** 2
    np.testing.assert_allclose(
        dynmats @ eigvecs, eigvecs * eigvals[:, None, :], atol=1e-8
    )

    freqs_only, none = get_phonons_at_qpoints(
        dm, _PARITY_QPOINTS, factor, with_eigenvectors=False
    )
    assert none is None
    np.testing.assert_allclose(freqs_only, freqs, atol=1e-8)


# REMOVE-AT-V5
def test_gonze_lee_lang_c(ph_nacl: Phonopy):
    """Test that Gonze-Lee NAC is calculated by Rust also with lang="C".

    The C extension does not have the real-space sum.  This test does not need
    the C extension.

    """
    dm = ph_nacl.dynamical_matrix
    dm_c = DynamicalMatrixGL(
        dm.supercell,
        dm.primitive,
        dm.force_constants,
        nac_params=ph_nacl.nac_params,
        lang="C",
    )
    assert dm_c.lang == "Rust"
    dynmats = get_dynamical_matrices_at_qpoints(dm, _PARITY_QPOINTS)
    np.testing.assert_allclose(
        get_dynamical_matrices_at_qpoints(dm_c, _PARITY_QPOINTS),
        dynmats,
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_array_equal(
        get_dynamical_matrices_at_qpoints(dm, _PARITY_QPOINTS, lang="C"), dynmats
    )


@pytest.mark.parametrize("dielectric", [None, np.diag([6.0, 6.0, 1.2])])
def test_gonze_lee_independent_of_Lambda(
    ph_tio2: Phonopy, dielectric: NDArray[np.double] | None
):
    """Test that the dynamical matrices do not depend on Lambda.

    Lambda moves a part of the dipole-dipole interaction between the
    reciprocal-space sum and the real-space sum.  With only one of the sums, the
    dynamical matrices depend on Lambda.  The short-range force constants do not
    depend on Lambda, either.

    """
    ph = ph_tio2
    assert ph.force_constants is not None
    assert ph.nac_params is not None
    nac_params = dict(ph.nac_params)
    if dielectric is not None:
        nac_params["dielectric"] = dielectric

    def run(**kwargs: float) -> tuple[DynamicalMatrixGL, NDArray, NDArray]:
        dm = DynamicalMatrixGL(
            ph.supercell,
            ph.primitive,
            ph.force_constants,
            nac_params={**nac_params, **kwargs},
        )
        dynmats = get_dynamical_matrices_at_qpoints(dm, qpoints)
        dynmat_at_gamma = get_dynamical_matrices_at_qpoints(
            dm, [[0, 0, 0]], nac_q_direction=[1, 0.5, 0.2]
        )
        return dm, dynmats, dynmat_at_gamma

    qpoints = np.random.default_rng(0).uniform(-1, 1, (10, 3))
    dm_ref, dynmats_ref, dynmat_at_gamma_ref = run()
    fc_ref = dm_ref.short_range_force_constants
    assert np.abs(fc_ref - ph.force_constants).max() > 1e-2
    for ratio in (0.6, 1.5, 2.5):
        dm, dynmats, dynmat_at_gamma = run(Lambda=dm_ref._Lambda * ratio)
        np.testing.assert_allclose(dynmats, dynmats_ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            dynmat_at_gamma, dynmat_at_gamma_ref, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            dm.short_range_force_constants, fc_ref, rtol=0, atol=1e-11
        )


def test_gonze_lee_G_cutoff_and_Lambda(ph_tio2: Phonopy):
    """Test the default Lambda of the Gonze-Lee method and its relation to G_cutoff.

    The number of the wave vectors in the sum, for which the exponential function
    is larger than 1e-16, is about 300 also for an anisotropic dielectric
    constant.  They are inside an ellipsoid, and G_cutoff is the radius of the
    sphere that has the same volume.  When Lambda is given, G_cutoff in
    nac_params is ignored.

    """
    eps_diagonal = np.array([6.0, 6.0, 1.2])
    ph = ph_tio2
    assert ph.force_constants is not None
    assert ph.nac_params is not None

    def get_dynmat(**kwargs: float) -> DynamicalMatrixGL:
        return DynamicalMatrixGL(
            ph.supercell,
            ph.primitive,
            ph.force_constants,
            nac_params={
                **ph.nac_params,
                "dielectric": np.diag(eps_diagonal),
                **kwargs,
            },
        )

    dm = get_dynmat()
    npts = 41
    indices = np.array(list(np.ndindex((npts, npts, npts)))) - npts // 2
    Q = (indices + [0.1, 0.2, 0.3]) @ np.linalg.inv(ph.primitive.cell).T
    num_terms = (np.exp(-(Q**2 @ eps_diagonal) / (4 * dm._Lambda**2)) > 1e-16).sum()
    assert num_terms == pytest.approx(300, rel=0.05)
    volume = 4 * np.pi / 3 * dm._G_cutoff**3
    assert volume * ph.primitive.volume == pytest.approx(300)

    dm_G_cutoff = get_dynmat(G_cutoff=2 * dm._G_cutoff)
    assert dm_G_cutoff._G_cutoff == pytest.approx(2 * dm._G_cutoff)
    assert dm_G_cutoff._Lambda == pytest.approx(2 * dm._Lambda)

    for kwargs in ({}, {"G_cutoff": 1.0}):
        dm_Lambda = get_dynmat(Lambda=3 * dm._Lambda, **kwargs)
        assert dm_Lambda._Lambda == pytest.approx(3 * dm._Lambda)
        assert dm_Lambda._G_cutoff == pytest.approx(3 * dm._G_cutoff)


@pytest.mark.parametrize("dielectric", [None, np.diag([6.0, 6.0, 1.2])])
def test_gonze_lee_phonons_at_equivalent_qpoints(
    dielectric: NDArray[np.double] | None,
):
    """Test phonons at symmetrically equivalent q-points with Gonze-Lee NAC.

    The frequencies at q, at the q-points rotated by the point group, and at q+G
    are equal.  The group velocities at q and q+G are equal.  The q-points q+G are
    outside the first Brillouin zone.  The dielectric constant given as the
    parameter is not that of TiO2, and it is strongly anisotropic.

    """
    ph = phonopy.load(
        cwd / "phonopy_disp_TiO2.yaml",
        force_sets_filename=cwd / "FORCE_SETS_TiO2",
        born_filename=cwd / "BORN_TiO2",
        log_level=0,
    )
    assert ph.nac_params is not None
    if dielectric is not None:
        ph.nac_params = {**ph.nac_params, "dielectric": dielectric}

    def run(qpoints: NDArray[np.double]) -> tuple[NDArray, NDArray]:
        ph.run_qpoints(qpoints, with_group_velocities=True)
        assert ph.qpoints is not None
        assert ph.qpoints.group_velocities is not None
        return ph.qpoints.frequencies, ph.qpoints.group_velocities

    qpoints = np.random.default_rng(0).uniform(-0.5, 0.5, (10, 3))
    freqs, group_velocities = run(qpoints)
    for r in ph.primitive_symmetry.pointgroup_operations:
        np.testing.assert_allclose(run(qpoints @ r)[0], freqs, rtol=0, atol=1e-10)
    for G in ([1, 0, 0], [1, 1, 1], [-3, 2, 5]):
        freqs_G, group_velocities_G = run(qpoints + G)
        np.testing.assert_allclose(freqs_G, freqs, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            group_velocities_G, group_velocities, rtol=0, atol=1e-7
        )
