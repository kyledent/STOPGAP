# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 oracle parity: 1D cubic interp vs MATLAB griddedInterpolant(...,'cubic').

Oracle: cd parity && ./oracle_console.sh rungs/griddedinterp.sgcmds dumps/gi
This kernel (Keys a=-1/2 + linear-extrapolation ghost boundary) underlies the 3D CTF
deposit. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.filters.interp import griddedinterp_cubic_1d

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "gi" / "gi_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_cubic_interp_matches_griddedinterpolant():
    m = _load()
    got = backend.to_numpy(
        griddedinterp_cubic_1d(m["x"].ravel(), m["y"].ravel(), m["q"].ravel())
    ).astype(np.float64)
    np.testing.assert_allclose(got, m["yi"].ravel(), atol=5e-6, equal_nan=True)


def test_extrap_none_is_nan_outside():
    m = _load()
    x, y = m["x"].ravel(), m["y"].ravel()
    q = np.array([-0.1, 0.5, 1.1], dtype=np.float32)
    got = backend.to_numpy(griddedinterp_cubic_1d(x, y, q))
    assert np.isnan(got[0]) and np.isnan(got[2]) and not np.isnan(got[1])
