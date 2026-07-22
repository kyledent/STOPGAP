# SPDX-License-Identifier: GPL-3.0-or-later
"""M4 oracle parity: whole-tomogram template matching vs MATLAB.

Oracle: cd parity && ./oracle_console.sh rungs/tomogram.sgcmds dumps/tomogram
The full driver (tiling -> extract-with-apron -> per-orientation match -> splice) is
inlined over a 3x3x3 tile grid (edge tiles exercise the apron/clamping). The oracle's
filters are reused so this isolates the matching orchestration. Skips without the dump.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.tm import matcher

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "tomogram" / "tomogram_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _run(m):
    angles = m["angles"].astype(np.float64)
    ang_list = [angles[:, a] for a in range(angles.shape[1])]
    return matcher.match_tomogram(
        m["tomo"].astype(np.float32), m["tmpl"].astype(np.float32),
        m["mask"].astype(np.float32), m["tmpl_filt"].astype(np.float32),
        m["tile_bpf"].astype(np.float32), ang_list, 16, 32)


def test_score_map_matches():
    m = _load()
    s_full, _ = _run(m)
    np.testing.assert_allclose(backend.to_numpy(s_full), m["s_full"], atol=1e-4)


def test_orientation_map_exact():
    m = _load()
    _, o_full = _run(m)
    np.testing.assert_array_equal(backend.to_numpy(o_full), m["o_full"])


def test_finds_planted_template():
    # sanity: the planted template (13:28, centre ~20) is the global score peak
    m = _load()
    s_full = backend.to_numpy(_run(m)[0])
    pk = np.unravel_index(np.argmax(s_full), s_full.shape)
    assert all(abs(pk[i] - 20) <= 1 for i in range(3))
