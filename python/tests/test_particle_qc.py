# SPDX-License-Identifier: GPL-3.0-or-later
"""Seed-selection QC metrics: a clean, centred, high-contrast particle must win."""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.subtomo.particle_qc import particle_metrics, radial_profile, rank_particles


def _ball(box, sigma, amp, center=None, noise=0.0, seed=0):
    c = center or (box // 2, box // 2, box // 2)
    ax = np.arange(box) - 0.0
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r2 = (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2
    v = amp * np.exp(-r2 / (2 * sigma ** 2))
    if noise:
        v = v + np.random.default_rng(seed).normal(0, noise, v.shape)
    return v.astype(np.float32)


def test_radial_profile_is_rotation_invariant():
    box = 32
    v = _ball(box, 5.0, 1.0)
    _r, g0 = radial_profile(v)
    # rotate by swapping axes (a 90 deg rotation) -> identical radial profile
    _r, g1 = radial_profile(np.transpose(v, (1, 2, 0)))
    assert np.allclose(backend.to_numpy(g0), backend.to_numpy(g1), atol=1e-5)


def test_profile_peaks_at_centre():
    v = _ball(40, 6.0, 2.0)
    _r, g = radial_profile(v)
    g = backend.to_numpy(g)
    assert g[0] == pytest.approx(g.max(), rel=1e-6)   # densest shell is the centre


def test_size_tracks_particle_radius():
    # two clean, centred balls with plenty of background -> bigger sigma reads as bigger size
    box = 48
    small = particle_metrics(_ball(box, 4.0, 1.0, noise=0.03, seed=11))
    big = particle_metrics(_ball(box, 8.0, 1.0, noise=0.03, seed=12))
    assert big["size"] > small["size"] + 1.0
    assert big["volume"] > small["volume"]


def test_clean_centred_particle_ranks_first():
    box = 48   # particle (sigma 6) << box -> a genuine background shell exists
    subs = {
        1: _ball(box, 6.0, 1.0, noise=0.05, seed=1),                       # clean, centred, strong
        2: _ball(box, 6.0, 0.15, noise=0.30, seed=2),                      # low contrast, noisy
        3: _ball(box, 6.0, 1.0, center=(34, 14, 26), noise=0.05, seed=3),  # strong but OFF-CENTRE
        4: _ball(box, 10.0, 1.0, noise=0.05, seed=4),                      # oversized (aggregate-like)
    }
    ranked = rank_particles(subs)
    by_id = {r["id"]: r for r in ranked}
    assert ranked[0]["id"] == 1                        # the clean centred representative wins
    # the off-centre particle is flagged by a large 'centered'
    assert by_id[3]["centered"] > by_id[1]["centered"] + 3.0
    # the noisy low-amplitude particle has lower contrast than the clean one
    assert by_id[2]["contrast"] < by_id[1]["contrast"]
    # the two defective particles (noisy, off-centre) never beat the clean seed
    assert by_id[1]["seed_score"] > by_id[2]["seed_score"]
    assert by_id[1]["seed_score"] > by_id[3]["seed_score"]


def test_metrics_sign_independent():
    box = 32
    v = _ball(box, 5.0, 1.0, noise=0.05, seed=7)
    m_pos = particle_metrics(v)
    m_neg = particle_metrics(-v)                      # invert contrast (dark<->light)
    for k in ("contrast", "size", "volume", "compact"):
        assert m_pos[k] == pytest.approx(m_neg[k], rel=1e-4, abs=1e-4)
