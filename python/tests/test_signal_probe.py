# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolution/binning probe: phase-randomised null, Fourier binning, signal-above-noise detection."""
import numpy as np

from stopgap_py import backend
from stopgap_py.subtomo.signal_probe import fourier_bin, phase_randomize, probe_resolution


def _blobs(box=32, sigma=2.5):
    ax = np.arange(box)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    v = np.zeros((box, box, box), np.float64)
    for c in [(16, 16, 16), (22, 16, 16), (16, 21, 13), (12, 13, 20)]:
        v += np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * sigma ** 2))
    return v.astype(np.float32)


def _cc(a, b):
    a = backend.to_numpy(a).ravel() - backend.to_numpy(a).mean()
    b = backend.to_numpy(b).ravel() - backend.to_numpy(b).mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_fourier_bin_halves_the_box():
    v = _blobs(48)
    b = fourier_bin(v, 2)
    assert b.shape == (24, 24, 24)
    assert fourier_bin(v, 1).shape == (48, 48, 48)


def test_phase_randomize_keeps_power_destroys_structure():
    v = _blobs(32)
    r = phase_randomize(v, seed=1)
    # radial power (|F|) preserved; real-space correlation to the original destroyed
    pv = np.abs(np.fft.fftn(backend.to_numpy(v)))
    pr = np.abs(np.fft.fftn(backend.to_numpy(r)))
    assert np.corrcoef(pv.ravel(), pr.ravel())[0, 1] > 0.98
    assert abs(_cc(v, r)) < 0.2


def test_probe_detects_signal_above_noise():
    base = _blobs(32)
    rng = np.random.default_rng(0)
    subs = {i: (base + rng.normal(0, 0.15, base.shape)).astype(np.float32) for i in range(1, 11)}
    out = probe_resolution(subs, pixsize_A=10.0, bins=(1,),
                           lp_fracs=(0.25, 0.5, 0.8), n_pairs=6, n_noise=4, seed=0)
    rows = out["rows"]
    assert len(rows) == 3
    # at least one band-pass shows real signal clearly above the phase-randomised floor
    assert any(r["gap"] > 0.05 for r in rows)
    assert any(r["signal"] > r["noise"] for r in rows)
    # the recommendation names a resolution (structured synthetic data has orientation signal)
    assert "resolution" in out["recommendation"] or "A" in out["recommendation"]
