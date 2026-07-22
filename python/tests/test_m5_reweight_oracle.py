# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: Wiener reweighting vs MATLAB (fourier_reweight_averages).

Oracle: cd parity && ./oracle_console.sh rungs/reweight.sgcmds dumps/reweight
Exercises the dynamic-range clamp branch. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.subtomo import average

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "reweight" / "reweight_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_reweight_matches_oracle():
    m = _load()
    out = average.fourier_reweight(
        m["ref"].astype(np.float32), m["wfilt"].astype(np.float32),
        m["cube_mask"].astype(np.float32), m["lpf"].astype(np.float32), 5)
    np.testing.assert_allclose(backend.to_numpy(out), m["out"], atol=1e-4)
