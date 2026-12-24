#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Local search orientations: compose_search_eulers.m ("stock") against steps without added in-plane turn.

Known answer: a known volume at known poses plus noise. Every particle starts --start degrees from its true
pose about a random axis, in three bands of tilt (the), and gets one local search with the package's driver.
Reported: median error, share of particles that end further away than they started, and the mean paired
difference from stock with its standard error. Usage: search_composition.py [--particles 60] [--noise 4]
"""
import argparse
import time

import numpy as np

from stopgap_py import backend
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.geom.euler import euler2matrix, matrix2euler
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo import driver
from stopgap_py.subtomo.angles import compose_search_eulers

ap = argparse.ArgumentParser()
ap.add_argument("--particles", type=int, default=60)
ap.add_argument("--box", type=int, default=48)
ap.add_argument("--noise", type=float, default=4.0)
ap.add_argument("--start", type=float, default=4.0)
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
N, n, tn, rng = a.box, a.particles, backend.to_numpy, np.random.default_rng(a.seed)
ax = np.arange(N) - N // 2
x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
r, R0 = np.sqrt(x * x + y * y + z * z), 0.33 * N
c = rng.standard_normal((60, 3)); c *= (R0 * rng.uniform(0, 1, 60) ** (1 / 3) / np.linalg.norm(c, axis=1))[:, None]
truth = sum(np.exp(-((x - p) ** 2 + (y - q) ** 2 + (z - s) ** 2) / (2 * 1.3 ** 2)) for p, q, s in c)
truth = truth / truth[r < R0].std()
f32 = lambda v: backend.asarray(np.asarray(v, dtype=np.float32))
mask = f32(0.5 * (1 + np.cos(np.pi * np.clip((r - R0 - 2) / 4, 0, 1))))
ones, cc, bpf, truth = f32(np.ones((N,) * 3)), f32(r < 3), bandpass_3d(N, 16, 3, 1, 2), f32(truth)


def angle(p, q):
    return np.degrees(np.arccos(np.clip((np.trace(p.T @ q) - 1) / 2, -1, 1)))


def small_rotation(deg):
    v = rng.standard_normal(3); v /= np.linalg.norm(v)
    k, t = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]), np.radians(deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


print(f"box {N}, {n} particles per band, noise {a.noise:g}x the signal, start {a.start:g} deg off, search 2 deg x 3 in "
      f"cone and phi, seed {a.seed}; {backend.info()}")
print("| tilt band, deg | search | median error, deg | ended further away | difference from stock, deg (± s.e.) |")
print("|---|---|---|---|---|")
t0 = time.perf_counter()
for lo, hi in ((0, 10), (10, 30), (60, 90)):
    motl, true, subs = empty_motl(n), [], {}
    for i in range(n):
        e = (rng.uniform(0, 360), rng.uniform(0, 360), rng.uniform(lo, hi))
        true.append(np.asarray(euler2matrix(*e)))
        subs[i + 1] = rotate_vol(truth, e) + f32(a.noise * rng.standard_normal((N,) * 3))
        motl["motl_idx"][i] = motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A"
        motl["phi"][i], motl["psi"][i], motl["the"][i] = matrix2euler(small_rotation(a.start) @ true[-1])
    err = {}
    for name, stock in (("stock", True), ("no added turn", False)):
        driver.compose_search_eulers = lambda *q, stock=stock: compose_search_eulers(*q, stock=stock)
        out = driver.align_iteration(motl, subs, {"A": truth}, mask, cc, ones, ones, bpf, 2, 3, 2, 3, N)
        err[name] = np.array([angle(np.asarray(euler2matrix(float(out["phi"][i]), float(out["psi"][i]), float(out["the"][i]))),
                                    true[i]) for i in range(n)])
        d = err[name] - err["stock"]
        print(f"| {lo}-{hi} | {name} | {np.median(err[name]):.2f} | {100 * np.mean(err[name] > a.start):.0f} % | "
              f"{d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(n):.2f} |", flush=True)
print(f"{time.perf_counter() - t0:.0f} s")
