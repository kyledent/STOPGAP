# SPDX-License-Identifier: GPL-3.0-or-later
"""M3 oracle parity: FLCF scorer vs MATLAB (normalize_under_mask, calculate_flcf,
find_subpixel_peak — all bundled). Skips when the dump is absent.

Oracle: cd parity && ./oracle_console.sh rungs/flcf.sgcmds dumps/flcf
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.score import flcf, peak

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "flcf" / "flcf_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_normalize_under_mask():
    m = _load()
    mref, _ = flcf.normalize_under_mask(m["tmpl"].astype(np.float32), m["mask"].astype(np.float32))
    np.testing.assert_allclose(backend.to_numpy(mref), m["mref"], atol=1e-5)


def test_sg_normalize_under_mask():
    m = _load()
    mref, _ = flcf.sg_normalize_under_mask(m["tmpl"].astype(np.float32), m["mask"].astype(np.float32))
    np.testing.assert_allclose(backend.to_numpy(mref), m["sgmref"], atol=1e-5)


def test_calculate_flcf_matches():
    m = _load()
    tile = m["tile"].astype(np.float32)
    ct = np.conj(np.fft.fftn(tile))
    ct2 = np.conj(np.fft.fftn(tile ** 2))
    cc = backend.to_numpy(flcf.calculate_flcf(m["mref"].astype(np.float32),
                                              m["mask"].astype(np.float32), ct, ct2))
    ref = m["cc"].astype(np.float64)
    fin = np.isfinite(cc) & np.isfinite(ref)
    # nan/inf occur identically (outside mask overlap); finite values agree at fp32
    np.testing.assert_array_equal(np.isfinite(cc), np.isfinite(ref))
    np.testing.assert_allclose(cc[fin], ref[fin], atol=1e-4)


def test_subpixel_peak_matches():
    m = _load()
    coord, intensity = peak.find_subpixel_peak(m["cc"].astype(np.float32))
    ref_coord = m["coord"].ravel() - 1          # MATLAB 1-based -> 0-based
    np.testing.assert_allclose(coord, ref_coord, atol=1e-4)
    assert intensity == pytest.approx(float(m["I"].ravel()[0]), abs=1e-4)
