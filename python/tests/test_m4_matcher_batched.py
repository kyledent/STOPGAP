# SPDX-License-Identifier: GPL-3.0-or-later
"""D-16 performance path: the GPU-batched matcher must give the SAME result as the serial
(oracle-validated) match_tile. This asserts equivalence, not speed (see PERFORMANCE.md P-3
for the measured-throughput finding: FLCF batching alone is rotation-bound and not yet a
win). Skips when the matcher oracle dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.tm import matcher, matcher_batched

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "matcher" / "matcher_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _inputs(m):
    angles = m["angles"].astype(np.float64)
    ang = [angles[:, a] for a in range(angles.shape[1])]
    ct, ct2 = matcher.prepare_tile(m["tile"].astype(np.float32), m["tile_filt"].astype(np.float32))
    args = (ct, ct2, m["tmpl"].astype(np.float32), m["mask"].astype(np.float32),
            m["tmpl_filt"].astype(np.float32), ang, [24, 24, 24], ([5, 5, 5], [20, 20, 20]))
    return args


@pytest.mark.parametrize("batch", [1, 3, 8, 32])
def test_batched_orientation_map_exact(batch):
    m = _load()
    args = _inputs(m)
    _, o_ser = matcher.match_tile(*args)
    _, o_bat = matcher_batched.match_tile_batched(*args, batch=batch)
    np.testing.assert_array_equal(backend.to_numpy(o_bat), backend.to_numpy(o_ser))
    np.testing.assert_array_equal(backend.to_numpy(o_bat), m["o_map"])   # == oracle too


def test_batched_score_map_round_off():
    m = _load()
    args = _inputs(m)
    s_ser, _ = matcher.match_tile(*args)
    s_bat, _ = matcher_batched.match_tile_batched(*args, batch=16)
    np.testing.assert_allclose(backend.to_numpy(s_bat), backend.to_numpy(s_ser), atol=1e-5)
