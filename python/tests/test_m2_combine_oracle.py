# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 oracle parity: combined template filter (generate_tm_filters) in the FFT layout.

Oracle: cd parity && ./oracle_console.sh rungs/combine.sgcmds dumps/combine
Exercises wedge (shift=True) x bandpass x exposure composed into tmpl_filt, all
ifftshifted. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.filters import wedge, bandpass, exposure, combine

MAT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "combine" / "combine_oracle.mat"
)
TILTS = [-60, -30, 0, 30, 60]
EXPOSURE = [3.5, 7, 10.5, 14, 17.5]


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_shifted_wedge_bit_identical():
    m = _load()
    w = wedge.generate_wedge_slices(16, TILTS, shift=True)
    np.testing.assert_array_equal(backend.to_numpy(w["bin_wedge"]), m["bin_wedge"])


def test_combined_template_filter_matches():
    m = _load()
    w = wedge.generate_wedge_slices(16, TILTS, shift=True)
    bpf = bandpass.bandpass_3d(16, 6, 2, 1, 1)
    ef = exposure.generate_exposure_filter(
        16, w["slice_idx"], w["wedge_weight"], m["freq_array"], EXPOSURE)
    tf = combine.template_filter(w["bin_wedge"], bpf, exp_filt=ef)
    np.testing.assert_allclose(backend.to_numpy(tf), m["tmpl_filt"], atol=1e-5)
