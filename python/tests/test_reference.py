# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Reference preparation (load_subtomo_references.m) against known answers."""
import numpy as np

from stopgap_py import backend
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl, read_motl, write_motl
from stopgap_py.io.mrc import read_mrc, write_mrc
from stopgap_py.io.params import write_params
from stopgap_py.pipeline import subtomo_run
from stopgap_py.subtomo.reference import (LaplacianView, corrected_fsc, del2, prepare_references,
                                          reference_weight, split_single_halfset)

N, tn = 32, backend.to_numpy
AX = np.arange(N) - N // 2
R = np.sqrt(AX[:, None, None] ** 2 + AX[None, :, None] ** 2 + AX[None, None, :] ** 2)
MASK = (0.5 * (1 + np.cos(np.pi * np.clip((R - 10) / 4, 0, 1)))).astype(np.float32)


def _volume(seed, noise=0.0):
    x, y, z = np.meshgrid(AX, AX, AX, indexing="ij")
    c = np.random.default_rng(0).uniform(-6, 6, (12, 3))
    v = sum(np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - d) ** 2) / 3) for a, b, d in c)
    return (v + noise * np.random.default_rng(seed).standard_normal(v.shape)).astype(np.float32)


def test_del2_matches_matlab_definition():
    x, y, z = np.meshgrid(*[np.arange(9.0)] * 3, indexing="ij")
    np.testing.assert_allclose(tn(del2(x ** 2 + 2 * y ** 2 - z ** 2)), 4 / 6, atol=1e-4)      # sum of d2 over 2*3
    # a cubic: the second difference 6x is linear, so the extrapolated end planes are exact too
    np.testing.assert_allclose(tn(del2(x ** 3)), x, atol=1e-3)


def test_weight_is_linear_between_shells_and_zero_outside():
    fsc = np.array([1.0, 1.0, 0.5, 0.2] + [0.0] * (N // 2 - 4))
    w = tn(reference_weight(fsc, N))
    c, f = N // 2, lambda v: np.sqrt(2 * v / (1 + v))
    np.testing.assert_allclose(w[c + 1:c + 5, c, c], [1, f(0.5), f(0.2), 0], atol=1e-6)
    np.testing.assert_allclose(w[c + 2, c + 1, c], np.interp(np.sqrt(5), [2, 3], [f(0.5), f(0.2)]), atol=1e-6)
    assert np.all(w[R >= N // 2] == 0)


def test_noise_is_suppressed_and_signal_kept():
    a, b, truth = _volume(1, 0.35), _volume(2, 0.35), _volume(0)
    raw = prepare_references(a, b, MASK, fsc_weight=False)
    got = prepare_references(a, b, MASK)
    cc = lambda v: np.corrcoef(tn(v)[MASK > 0.5], truth[MASK > 0.5])[0, 1]
    np.testing.assert_allclose(tn(raw["A"]), a, atol=1e-6)
    for h in "AB":
        assert cc(got[h]) > cc(raw[h]) + 0.05
    assert not np.allclose(tn(got["A"]), tn(got["B"]))                                # halves stay separate


def test_ignore_halfsets_gives_both_the_mean():
    a, b = _volume(1, 0.3), _volume(2, 0.3)
    two, one = prepare_references(a, b, MASK), prepare_references(a, b, MASK, ignore_halfsets=True)
    np.testing.assert_allclose(tn(one["A"]), tn(one["B"]))
    np.testing.assert_allclose(tn(one["A"]), (tn(two["A"]) + tn(two["B"])) / 2, atol=1e-6)


def test_an_empty_half_does_not_erase_the_other():
    a = _volume(1, 0.1)
    assert np.all(corrected_fsc(a, np.zeros_like(a), MASK) == 1)
    cc = lambda v: np.corrcoef(tn(v).ravel(), _volume(0).ravel())[0, 1]
    assert cc(prepare_references(a, np.zeros_like(a), MASK)["A"]) >= cc(a) > 0.5      # only the box corners are dropped


def test_split_single_halfset_is_even_and_keeps_particles_together():
    m = {"motl_idx": np.repeat(np.arange(1.0, 11.0), 2), "halfset": np.array(["A"] * 20, dtype=object)}
    h = split_single_halfset(m, seed=3)["halfset"]
    assert (h == "A").sum() == 10 and np.all(h[::2] == h[1::2]) and set(m["halfset"]) == {"A"}


POSE = (40.0, 70.0, 50.0)                                          # phi, psi, the of every test particle


def _run(root, halfsets, **row):
    n = len(halfsets)
    truth, rng = tn(rotate_vol(_volume(0), POSE)), np.random.default_rng(5)
    motl = empty_motl(n)
    for i in range(n):
        motl["motl_idx"][i] = motl["subtomo_num"][i] = i + 1
        motl["halfset"][i], motl["score"][i] = halfsets[i], 1.0
        motl["phi"][i], motl["psi"][i], motl["the"][i] = POSE[0], POSE[1], POSE[2] - 5   # one cone step away
        noise = 0.1 if i else 3.0                                                     # particle 1 is nearly pure noise
        write_mrc(str(root / f"s{i + 1}.mrc"), (truth + noise * rng.standard_normal(truth.shape)).astype(np.float32))
    write_motl(str(root / "m1.star"), motl)
    for k, v in {"A": _volume(1, 0.1), "B": _volume(2, 0.1), "mask": MASK, "cc": (R < 4).astype(np.float32)}.items():
        write_mrc(str(root / f"{k}.mrc"), v)
    row = {"iteration": 1, "angincr": 5, "angiter": 1, "phi_angincr": 5, "phi_angiter": 1, **row,
           **{s: 0 for s in subtomo_run.STAGES}}
    write_params(str(root / "p.star"), subtomo_run.SUBTOMO_BLOCK, list(row), [row])
    f = lambda k: str(root / k)
    subtomo_run.run_subtomo(f("p.star"), lambda _: {
        "motl_in": f("m1.star"), "motl_out": f("m2.star"), "ref_a": f("A.mrc"), "ref_b": f("B.mrc"),
        "mask": f("mask.mrc"), "ccmask": f("cc.mrc"), "subtomo": lambda k: f(f"s{k}.mrc"),
        "ref_out_a": f("oA.mrc"), "ref_out_b": f("oB.mrc"), "fom_out": f("fom.mrc")})
    return read_motl(f("m2.star")), [tn(read_mrc(f(k))) for k in ("oA.mrc", "oB.mrc")]


def test_one_halfset_label_still_gives_two_halves(tmp_path):
    motl, (a, b) = _run(tmp_path, ["A"] * 6)
    assert a.std() > 0 and b.std() > 0 and not np.allclose(a, b)
    assert set(motl["halfset"]) == {"A"}                                              # the list itself keeps its label


def test_score_threshold_reaches_the_average(tmp_path):
    cc = {}
    for name, thr in (("all", 0.0), ("cut", 0.3)):
        d = tmp_path / name
        d.mkdir()
        motl, (a, _) = _run(d, ["A", "B"] * 3, score_thresh=thr)
        cc[name] = np.corrcoef(a[MASK > 0.5], _volume(0)[MASK > 0.5])[0, 1]
    assert motl["score"][0] < 0.3 < motl["score"][1:].min()
    assert cc["cut"] > cc["all"] + 0.02


def test_alignment_recovers_a_known_pose(tmp_path):
    for lap in (0, 1):
        d = tmp_path / str(lap)
        d.mkdir()
        motl, _ = _run(d, ["A", "B"] * 2, apply_laplacian=lap)
        got = np.array([[motl[k][i] for k in ("phi", "psi", "the")] for i in range(1, 4)])
        np.testing.assert_allclose(got, np.tile(POSE, (3, 1)), atol=0.05)


def test_laplacian_view_applies_del2():
    np.testing.assert_allclose(tn(LaplacianView({1: _volume(0)})[1]), tn(del2(_volume(0))), atol=1e-6)
