#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Reference normalisation under a soft mask: STOPGAP's against one consistent with the correlation.

normalize_under_mask.m takes the mean and deviation of ref.*mask over every voxel with mask > 0, while
calculate_flcf.m divides by sum(mask). They agree for a binary mask only. Under a soft one the masked
reference keeps a non-zero sum, which multiplies the particle's local mean, and the score is not bounded
by 1. "weighted" uses the mask as the weight in both: m = sum(mask*ref)/sum(mask), and likewise for s.

Known answer: a known volume at known random poses plus noise, aligned with the package's driver from poses
up to 4 degrees off per angle. The binary mask is the control. Usage: mask_normalisation.py [--particles 80] [--noise 4 8] [--no-highpass]
"""
import argparse
import time

import numpy as np

from stopgap_py import backend
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.geom.euler import euler2matrix
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo import align
from stopgap_py.subtomo.driver import align_iteration

ap = argparse.ArgumentParser()
ap.add_argument("--particles", type=int, default=80)
ap.add_argument("--box", type=int, default=48)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--noise", type=float, nargs="+", default=[0.5, 4.0, 8.0])
ap.add_argument("--no-highpass", action="store_true", help="keep the lowest frequencies (hp_rad = 0)")
a = ap.parse_args()
N, tn, xp, n = a.box, backend.to_numpy, backend.xp, a.particles
rng = np.random.default_rng(a.seed)
ax = np.arange(N) - N // 2
x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
r, R0 = np.sqrt(x * x + y * y + z * z), 0.33 * N
c = rng.standard_normal((60, 3)); c *= (R0 * rng.uniform(0, 1, 60) ** (1 / 3) / np.linalg.norm(c, axis=1))[:, None]
truth = sum(np.exp(-((x - p) ** 2 + (y - q) ** 2 + (z - s) ** 2) / (2 * 1.3 ** 2)) for p, q, s in c)
truth = (truth / truth[r < R0].std()).astype(np.float32)              # positive density on an empty background
f32 = lambda v: backend.asarray(np.asarray(v, dtype=np.float32))
soft = lambda edge: 0.5 * (1 + np.cos(np.pi * np.clip((r - R0) / edge, 0, 1)))
FORMS = ("stopgap", "weighted")
masks = {"binary": r < R0 + 2, "edge 4 px": soft(4), "edge 8 px": soft(8)}


def error(e1, e2):
    t = (np.trace(np.asarray(euler2matrix(*e1)).T @ np.asarray(euler2matrix(*e2))) - 1) / 2
    return np.degrees(np.arccos(np.clip(t, -1, 1)))


ones, cc, bpf = f32(np.ones((N,) * 3)), f32(r < 3), bandpass_3d(N, 16, 3, 1, 2)       # STOPGAP's usual high-pass
if a.no_highpass:
    bpf = ones
ref = {"A": f32(truth)}
print(f"box {N}, {n} particles, seed {a.seed}, high-pass {'off' if a.no_highpass else 'on'}; {backend.info()}")
for form in FORMS:             # the reference against itself: 1 at its own pose, if it is a correlation
    align.STOCK_NORMALISATION = form == "stopgap"
    cs = align.prepare_subtomo(f32(truth), ones, bpf)
    s = align.score_candidates(*cs, f32(truth), f32(masks["edge 8 px"]), cc, ones, bpf, [(0., 0., v) for v in (0, 2, 5, 10)], N)
    print(f"self-match, {form}: " + ", ".join(f"{v} deg {q[0]:.4f}" for v, q in zip((0, 2, 5, 10), s)))

print("| particle noise | mask | normalisation | median error, deg | median shift error, px | highest score | "
      "difference from stopgap, deg (± s.e.) |\n|---|---|---|---|---|---|---|")
t0 = time.perf_counter()
for noise in a.noise:
    motl, true, subs = empty_motl(n), [], {}
    for i in range(n):
        e = (rng.uniform(0, 360), rng.uniform(0, 360), np.degrees(np.arccos(rng.uniform(-1, 1))))
        true.append(e)
        subs[i + 1] = rotate_vol(f32(truth), e) + f32(noise * rng.standard_normal((N,) * 3))
        motl["motl_idx"][i] = motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A"
        d = rng.uniform(-4, 4, 2)
        motl["phi"][i], motl["psi"][i], motl["the"][i] = e[0] + d[0], e[1], e[2] + d[1]
    for mname, mask in masks.items():
        err = {}
        for form in FORMS:
            align.STOCK_NORMALISATION = form == "stopgap"
            out = align_iteration(motl, subs, ref, f32(mask), cc, ones, ones, bpf, 2, 3, 2, 3, N)
            err[form] = np.array([error((out["phi"][i], out["psi"][i], out["the"][i]), true[i]) for i in range(n)])
            sh = np.sqrt(out["x_shift"] ** 2 + out["y_shift"] ** 2 + out["z_shift"] ** 2)
            d = err[form] - err["stopgap"]
            print(f"| {noise:g} | {mname} | {form} | {np.median(err[form]):.2f} | {np.median(sh):.2f} | "
                  f"{np.max(out['score']):.3f} | {d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(n):.2f} |", flush=True)
print(f"{time.perf_counter() - t0:.0f} s")
