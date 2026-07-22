# SPDX-License-Identifier: GPL-3.0-or-later
"""M6 oracle parity: variance-map per-particle contribution vs MATLAB (parallel_vmap).

Oracle: cd parity && ./oracle_console.sh rungs/vmap.sgcmds dumps/vmap
The geometry (cubic rotation) and filtering are faithful to round-off; the final phase-
variance term carries a documented fp32 phase sensitivity (DIVERGENCE D-15). Skips when
the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom.rotate import rotate_cubic
from stopgap_py.vmap import vmap as V

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "vmap" / "vmap_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _run(m):
    ref_ft = np.fft.fftn(m["refvol"].astype(np.float32))
    return V.accumulate_vmap_particle(
        m["subtomo"].astype(np.float32), ref_ft, (1.5, -2.25, 0.75), (30, 45, 60),
        m["pfilt"].astype(np.float32), m["rfilt"].astype(np.float32),
        m["bpf"].astype(np.float32), m["mask"].astype(np.float32))


def test_rotated_rfilt_exact():
    # the cubic-rotated reference filter (the weight accumulator) is faithful
    m = _load()
    _, wt = _run(m)
    np.testing.assert_allclose(backend.to_numpy(wt), m["r_rfilt"], atol=1e-5)


def test_geometry_and_filter_faithful():
    # shift+cubic on the subtomo, then the filter, match to round-off (isolates D-15)
    from stopgap_py.geom.shift import shift_vol
    m = _load()
    sub_pre = backend.to_numpy(rotate_cubic(
        shift_vol(m["subtomo"].astype(np.float32), [-1.5, 2.25, -0.75]), [-45, -30, -60]))
    np.testing.assert_allclose(sub_pre, m["sub_pre"], atol=1e-5)
    r_pfilt = backend.to_numpy(rotate_cubic(m["pfilt"].astype(np.float32), [-45, -30, -60]))
    filt = np.real(np.fft.ifftn(np.fft.fftn(m["sub_pre"].astype(np.float32))
                                * np.fft.ifftshift(r_pfilt) * m["bpf"].astype(np.float32)))
    np.testing.assert_allclose(filt, m["sub_filt"], atol=1e-5)


def test_vmap_term_within_fp32_phase_sensitivity():
    # DIVERGENCE D-15: the variance term matches only to ~1% (rel) due to phase sensitivity
    m = _load()
    vt, _ = _run(m)
    ref = m["vmap_term"].astype(np.float64)
    rel = np.abs(backend.to_numpy(vt).astype(np.float64) - ref).max() / (ref.max() - ref.min())
    assert rel < 1e-2       # characterized; see STOPGAP/DIVERGENCES.md D-15
