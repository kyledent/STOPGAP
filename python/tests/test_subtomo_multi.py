# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-reference / multi-class driver: particles classify by alignment; per-class averaging."""
import numpy as np

from stopgap_py import backend
from stopgap_py.constants import MOTL_FIELDS
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo.driver import align_iteration_multi, average_iteration_multi


def _struct(box, centers, sigma=2.5):
    ax = np.arange(box)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    v = np.zeros((box, box, box), np.float64)
    for c in centers:
        v += np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * sigma ** 2))
    return v.astype(np.float32)


def _cc(a, b):
    a = backend.to_numpy(a).ravel() - backend.to_numpy(a).mean()
    b = backend.to_numpy(b).ravel() - backend.to_numpy(b).mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _filters(box):
    xp = backend.xp
    ax = xp.arange(box, dtype=backend.FLOAT) - box // 2
    X, Y, Z = xp.meshgrid(ax, ax, ax, indexing="ij")
    d = xp.sqrt(X * X + Y * Y + Z * Z)
    mask = (d < 0.42 * box).astype(backend.FLOAT)
    ccmask = (d < 0.28 * box).astype(backend.FLOAT)
    ones = xp.ones((box,) * 3, dtype=backend.FLOAT)
    cube = (0.5 * (1 + xp.cos(np.pi * xp.clip(d / (box // 2), 0, 1)))).astype(backend.FLOAT)
    return mask, ccmask, ones, cube


def test_multiref_classifies_then_multiclass_averages():
    box = 24
    ref1 = _struct(box, [(12, 12, 12)])          # single blob
    ref2 = _struct(box, [(8, 12, 12), (16, 12, 12)])
    mask, ccmask, ones, cube = _filters(box)

    # 12 particles: 1..6 from ref1, 7..12 from ref2 — but ALL initialised to class 1 (wrong)
    subs, motl = {}, empty_motl(12)
    truth = [1] * 6 + [2] * 6
    for i in range(12):
        base = ref1 if truth[i] == 1 else ref2
        subs[i + 1] = (base + np.random.default_rng(i).normal(0, 0.05, base.shape)).astype(np.float32)
        motl["motl_idx"][i] = i + 1; motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A" if i % 2 == 0 else "B"
        motl["class"][i] = 1                                   # all start in class 1
        motl["score"][i] = 0.0

    class_refs = {1: {"A": ref1, "B": ref1}, 2: {"A": ref2, "B": ref2}}
    new = align_iteration_multi(motl, subs, class_refs, mask, ccmask, ones, ones, ones,
                                30.0, 1, 30.0, 1, box, reassign=True, engine="serial")
    assigned = [int(new["class"][i]) for i in range(12)]
    correct = sum(a == t for a, t in zip(assigned, truth))
    assert correct >= 10                                       # classification by alignment

    # per-class averaging recovers both structures
    avgs = average_iteration_multi(new, subs, mask, ones, ones, ones, cube, ones,
                                   fthresh=1000.0, symmetry="C1")
    assert set(avgs) == {1, 2}
    assert _cc(avgs[1]["fom"], ref1) > _cc(avgs[1]["fom"], ref2)   # class 1 ≈ ref1
    assert _cc(avgs[2]["fom"], ref2) > _cc(avgs[2]["fom"], ref1)   # class 2 ≈ ref2


def test_multiclass_stays_in_class():
    box = 24
    ref1 = _struct(box, [(12, 12, 12)])
    ref2 = _struct(box, [(8, 12, 12), (16, 12, 12)])
    mask, ccmask, ones, _cube = _filters(box)
    subs, motl = {}, empty_motl(4)
    for i in range(4):
        base = ref1 if i < 2 else ref2
        subs[i + 1] = base.copy()
        motl["motl_idx"][i] = i + 1; motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A" if i % 2 == 0 else "B"
        motl["class"][i] = 1 if i < 2 else 2                   # already correctly classed
    class_refs = {1: {"A": ref1, "B": ref1}, 2: {"A": ref2, "B": ref2}}
    new = align_iteration_multi(motl, subs, class_refs, mask, ccmask, ones, ones, ones,
                                30.0, 1, 30.0, 1, box, reassign=False, engine="serial")
    assert [int(new["class"][i]) for i in range(4)] == [1, 1, 2, 2]   # classes unchanged
