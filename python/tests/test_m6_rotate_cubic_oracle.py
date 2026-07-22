# SPDX-License-Identifier: GPL-3.0-or-later
"""Cubic (tricubic) rotation parity vs MATLAB (sg_rotate_cubic).

Oracle: cd parity && ./oracle_console.sh rungs/rotate_cubic.sgcmds dumps/rotate_cubic
Separable Keys cubic convolution with linear-extrapolation ghost boundary (matching
griddedInterpolant('cubic')). Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import rotate

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "rotate_cubic" / "rotate_cubic_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


@pytest.mark.parametrize("key,eul", [("rc_id", (0, 0, 0)),
                                     ("rc_gen", (37, 12, 84)),
                                     ("rc_card", (30, 45, 90))])
def test_rotate_cubic_matches(key, eul):
    m = _load()
    got = backend.to_numpy(rotate.rotate_cubic(m["vol"].astype(np.float32), eul))
    np.testing.assert_allclose(got, m[key], atol=5e-6)


def test_cubic_identity_bit_exact():
    m = _load()
    got = backend.to_numpy(rotate.rotate_cubic(m["vol"].astype(np.float32), (0, 0, 0)))
    np.testing.assert_array_equal(got, m["vol"].astype(np.float32))
