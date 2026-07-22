# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: per-particle averaging contribution vs MATLAB (parallel_average).

Oracle: cd parity && ./oracle_console.sh rungs/accumulate.sgcmds dumps/accumulate
Validates the subtomo->reference-frame alignment (shift then inverse-rotate) and the
rotated weight filter. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.subtomo import average

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "accumulate" / "accumulate_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _run(m):
    return average.accumulate_particle(
        m["subtomo"].astype(np.float32), (1.5, -2.25, 0.75), (30, 45, 60),
        m["pfilt"].astype(np.float32), m["lpf"].astype(np.float32), m["rfilt"].astype(np.float32))


def test_aligned_subtomo_matches():
    m = _load()
    sub, _ = _run(m)
    np.testing.assert_allclose(backend.to_numpy(sub), m["sub"], atol=1e-4)


def test_rotated_wfilt_matches():
    m = _load()
    _, wf = _run(m)
    np.testing.assert_allclose(backend.to_numpy(wf), m["rot_wfilt"], atol=1e-4)
