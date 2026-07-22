# SPDX-License-Identifier: GPL-3.0-or-later
"""M6 oracle parity: tube power-spectrum per-particle contribution vs MATLAB (tps_parallel_ps).

Oracle: cd parity && ./oracle_console.sh rungs/tube_ps.sgcmds dumps/tube_ps
Amplitudes are O(1e2), so tolerance is relative (fp32 round-off through cubic rotation +
polar unwrap + fft2). Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.tube_ps import tube_ps as T

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "tube_ps" / "tube_ps_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _run(m):
    return T.accumulate_tps_particle(
        m["subtomo"].astype(np.float32), (1.5, -2.25, 0.75), (30, 45, 60),
        m["bpf"].astype(np.float32), m["mask"].astype(np.float32), 8, 24)


def test_tube_geometry():
    # tube_edge = 2*8+24 = 40 ; r = 20 ; a = 80
    te, r, a, s1, e1, s2, e2 = T.tube_geometry(8, 24)
    assert (te, r, a) == (40, 20, 80)
    assert (s1, e1, s2, e2) == (17, 40, 9, 32)


@pytest.mark.parametrize("key", ["amp_unfilt", "amp_filt"])
def test_tps_amplitude_matches(key):
    m = _load()
    au, af = _run(m)
    got = backend.to_numpy(au if key == "amp_unfilt" else af).astype(np.float64)
    ref = m[key].astype(np.float64)
    assert got.shape == ref.shape == (24, 80, 20)
    rel = np.abs(got - ref).max() / (ref.max() - ref.min())
    assert rel < 1e-4       # fp32 round-off relative to the O(1e2) amplitudes
