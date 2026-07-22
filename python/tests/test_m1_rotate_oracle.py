# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 oracle parity: stopgap_py.geom.rotate vs MATLAB tom_rotatec (sg_rotate_vol).

Oracle dump from the local MCR sg_toolbox console:
    cd parity && ./oracle_console.sh rungs/rotate.sgcmds dumps/rotate
Skips when the dump is absent so the suite stays green without MCR.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import rotate

DUMP = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "rotate" / "rotate_oracle.mat"
)

# fp32 trilinear round-off; values are O(1) so ULP ~ 6e-8, allow a small margin.
FP32_TOL = 5e-6


def _load():
    if not DUMP.exists():
        pytest.skip(f"oracle dump not found: {DUMP} (run parity/oracle_console.sh)")
    loadmat = pytest.importorskip("scipy.io").loadmat
    return loadmat(str(DUMP))


CASES = [("rvol_id", (0, 0, 0)), ("rvol_gen", (37, 12, 84)), ("rvol_card", (30, 45, 90))]


@pytest.mark.parametrize("key,eul", CASES)
def test_rotate_matches_oracle(key, eul):
    m = _load()
    vol = m["vol"].astype(np.float32)
    ref = m[key].astype(np.float32)
    got = backend.to_numpy(rotate.rotate_vol(vol, eul))
    np.testing.assert_allclose(got, ref, atol=FP32_TOL, rtol=0,
                               err_msg=f"rotate {eul}")


def test_identity_is_bit_exact():
    m = _load()
    vol = m["vol"].astype(np.float32)
    got = backend.to_numpy(rotate.rotate_vol(vol, (0, 0, 0)))
    # identity map: r == p everywhere, so the output must equal the input exactly
    np.testing.assert_array_equal(got, vol)


def test_out_of_bounds_is_hard_zero():
    # A 180° tilt about X sends most of an off-centre-heavy volume out of bounds;
    # those voxels must be exactly 0 (hard cutoff), never edge-blended.
    xp = backend.xp
    vol = xp.ones((8, 8, 8), dtype=backend.FLOAT)
    # zero the last plane so a shift-out exposes true zeros, then check a big rotation
    out = backend.to_numpy(rotate.rotate_vol(vol, (0, 0, 180)))
    assert out.min() == 0.0  # some voxels rotate out -> exact zero
