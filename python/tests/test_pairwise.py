# SPDX-License-Identifier: GPL-3.0-or-later
"""Wedge-aware pairwise correlation: like-oriented particles correlate + cluster; others don't."""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.subtomo.pairwise import (cc_matrix, cluster_seed, constrained_cc,
                                         star_cluster)

BOX = 48


def _blobs(box=BOX, sigma=3.0):
    # an ASYMMETRIC arrangement of blobs -> orientation is well-defined
    ax = np.arange(box)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    v = np.zeros((box, box, box), np.float64)
    for c in [(24, 24, 24), (33, 24, 24), (24, 31, 20), (20, 20, 30)]:
        v += np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * sigma ** 2))
    return v.astype(np.float32)


def _noisy(v, sigma, seed):
    return (v + np.random.default_rng(seed).normal(0, sigma, v.shape)).astype(np.float32)


def test_self_cc_is_one():
    v = _noisy(_blobs(), 0.05, 1)
    cc, shift = constrained_cc(v, v)
    assert cc == pytest.approx(1.0, abs=1e-4)
    assert shift == (0, 0, 0)


def test_like_orientation_beats_cross_orientation():
    base = _blobs()
    bpf = bandpass_3d(BOX, 16, 3, 1, 2)
    same_a = _noisy(base, 0.10, 1)
    same_b = _noisy(base, 0.10, 2)
    rot = backend.to_numpy(rotate_vol(base, (70.0, 40.0, 55.0)))   # a different orientation
    diff = _noisy(rot, 0.10, 3)
    cc_same, _ = constrained_cc(same_a, same_b, fmask=bpf)
    cc_cross, _ = constrained_cc(same_a, diff, fmask=bpf)
    assert cc_same > cc_cross + 0.15          # same-orientation pair clearly higher
    assert cc_same > 0.3


def test_star_cluster_recovers_like_oriented_group():
    base = _blobs()
    bpf = bandpass_3d(BOX, 16, 3, 1, 2)
    subs = {}
    # ids 1..8 = same orientation; ids 9..14 = assorted other orientations
    for i in range(1, 9):
        subs[i] = _noisy(base, 0.10, i)
    rng = np.random.default_rng(99)
    for i in range(9, 15):
        e = tuple(float(x) for x in rng.uniform(20, 160, 3))
        subs[i] = _noisy(backend.to_numpy(rotate_vol(base, e)), 0.10, i)
    ids, M = cc_matrix(subs, fmask=bpf)
    hub, members, mean_cc = star_cluster(ids, M, threshold=None, min_size=4)  # auto threshold
    # the coherent group should be dominated by the 8 like-oriented particles
    like = sum(1 for m in members if m <= 8)
    assert like >= 6
    assert like >= len(members) - 1           # at most one intruder
    assert mean_cc > 0.2


def test_cluster_seed_builds_structured_average():
    base = _blobs()
    bpf = bandpass_3d(BOX, 16, 3, 1, 2)
    subs = {i: _noisy(base, 0.12, i) for i in range(1, 11)}         # 10 like-oriented, noisy
    rng = np.random.default_rng(7)
    for i in range(11, 17):
        subs[i] = _noisy(backend.to_numpy(rotate_vol(base, tuple(rng.uniform(20, 160, 3)))), 0.12, i)
    res = cluster_seed(subs, ids_subset=list(subs), fmask=bpf, threshold=None, min_size=4)
    assert res is not None and res["n"] >= 6
    # the seed (average of like-oriented, noise-cancelled) matches the clean base far better
    # than any single noisy particle does
    def cc(a, b):
        a = backend.to_numpy(a).ravel() - backend.to_numpy(a).mean()
        b = backend.to_numpy(b).ravel() - backend.to_numpy(b).mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    seed_cc = cc(res["seed"], base)
    single_cc = cc(subs[1], base)
    assert seed_cc > single_cc + 0.1
