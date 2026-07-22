# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 oracle parity: exposure (dose) filter vs MATLAB (generate_exposure_filter_slices).

Oracle: cd parity && ./oracle_console.sh rungs/exposure.sgcmds dumps/exposure
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.filters import wedge, exposure

MAT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "exposure" / "exposure_oracle.mat"
)
TILTS = [-60, -30, 0, 30, 60]
EXPOSURE = [3.5, 7, 10.5, 14, 17.5]


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_exposure_filter_matches_oracle():
    m = _load()
    w = wedge.generate_wedge_slices(16, TILTS)
    # use the oracle's freq_array so only the deposit maths is under test
    freq = m["freq_array"].astype(np.float32)
    got = backend.to_numpy(
        exposure.generate_exposure_filter(16, w["slice_idx"], w["wedge_weight"], freq, EXPOSURE)
    )
    np.testing.assert_allclose(got, m["exp_filt"], atol=1e-5)


def test_exposure_dc_and_range():
    m = _load()
    ref = m["exp_filt"]
    # attenuator in (0,1]; DC (f=0 -> f^b=inf -> exp(0)=1) is present
    assert ref.max() <= 1.0 + 1e-6
    assert ref.min() >= 0.0
