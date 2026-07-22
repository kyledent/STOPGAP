# SPDX-License-Identifier: GPL-3.0-or-later
"""M6 oracle parity: Cartesian->polar resampling vs MATLAB (tom_cart2polar).

Oracle: cd parity && ./oracle_console.sh rungs/polar.sgcmds dumps/polar
The polar unwrap is the primitive under the tube power-spectrum subprogram. Skips when
the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom.polar import cart2polar

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "polar" / "polar_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_cart2polar_matches_oracle():
    m = _load()
    got = backend.to_numpy(cart2polar(m["img"].astype(np.float32)))
    assert got.shape == m["pol"].shape       # (nradius, nphi) = (16, 64) for a 32x32 image
    np.testing.assert_allclose(got, m["pol"], atol=1e-5)
