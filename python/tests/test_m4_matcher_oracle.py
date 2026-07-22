# SPDX-License-Identifier: GPL-3.0-or-later
"""M4 oracle parity: the template-matching core (prepare_tiles_tm + the per-orientation
matching loop + running argmax) vs MATLAB, on a single tile.

Oracle: cd parity && ./oracle_console.sh rungs/matcher.sgcmds dumps/matcher
The loop is inlined from bundled primitives (sg_rotate_vol, sg_pad_volume,
normalize_under_mask, calculate_flcf). Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.tm import matcher

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "matcher" / "matcher_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _run(m):
    angles = m["angles"].astype(np.float64)                     # (3, n_ang)
    ang_list = [angles[:, a] for a in range(angles.shape[1])]
    ct, ct2 = matcher.prepare_tile(m["tile"].astype(np.float32),
                                   m["tile_filt"].astype(np.float32))
    return matcher.match_tile(
        ct, ct2, m["tmpl"].astype(np.float32), m["mask"].astype(np.float32),
        m["tmpl_filt"].astype(np.float32), ang_list, [24, 24, 24],
        ([5, 5, 5], [20, 20, 20]))


def test_score_map_matches():
    m = _load()
    s_map, _ = _run(m)
    np.testing.assert_allclose(backend.to_numpy(s_map), m["s_map"], atol=1e-4)


def test_orientation_map_exact():
    # the per-voxel argmax orientation index must match exactly
    m = _load()
    _, o_map = _run(m)
    np.testing.assert_array_equal(backend.to_numpy(o_map), m["o_map"])


def test_pad_volume_centering():
    # sg_pad_volume: 16 -> 24 places the volume at 0-based start ceil((24-16)/2)=4
    v = np.arange(16 * 16 * 16, dtype=np.float32).reshape(16, 16, 16)
    p = backend.to_numpy(matcher.pad_volume(v, [24, 24, 24]))
    np.testing.assert_array_equal(p[4:20, 4:20, 4:20], v)
    assert p.sum() == v.sum()  # only zeros added
