#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Does weighting references by their FSC, as STOPGAP does on load, improve alignment?

Known answer: particles are a known volume at known angles plus noise; half maps are the same volume plus
independent noise. Every particle starts up to --start degrees away and is aligned with the package's own
driver to its half-set's reference, prepared five ways:

  none      as averaged                       lowpass   as averaged, low-passed where the FSC falls to 0.143
  stopgap   prepare_references(), the default clipped   the same with negative FSC values set to zero
  perfect   the noise-free volume (the best any weighting could do)

Reported: median rotation error, and the mean paired difference from "none" with its standard error.
Usage: reference_weighting.py [--particles 80] [--box 48] [--ref-noise 0.5 1 2] [--particle-noise 6]
"""
import argparse
import time

import numpy as np

from stopgap_py import backend
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.geom.euler import euler2matrix
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo.driver import align_iteration
from stopgap_py.subtomo.reference import corrected_fsc, prepare_references, reference_weight

ap = argparse.ArgumentParser()
ap.add_argument("--particles", type=int, default=80)
ap.add_argument("--box", type=int, default=48)
ap.add_argument("--ref-noise", type=float, nargs="+", default=[0.5, 1.0, 2.0])
ap.add_argument("--particle-noise", type=float, default=6.0)
ap.add_argument("--start", type=float, default=8.0)
a = ap.parse_args()
N, tn, xp = a.box, backend.to_numpy, backend.xp
rng = np.random.default_rng(11)
ax = np.arange(N) - N // 2
x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
r = np.sqrt(x * x + y * y + z * z)
R0 = 0.33 * N
c = rng.standard_normal((60, 3)); c *= (R0 * rng.uniform(0, 1, 60) ** (1 / 3) / np.linalg.norm(c, axis=1))[:, None]
truth = sum(np.exp(-((x - p) ** 2 + (y - q) ** 2 + (z - s) ** 2) / (2 * 1.3 ** 2)) for p, q, s in c)
truth = ((truth - truth.mean()) / truth[r < R0].std()).astype(np.float32)
mask = (0.5 * (1 + np.cos(np.pi * np.clip((r - R0 - 2) / 4, 0, 1)))).astype(np.float32)
f32 = lambda v: backend.asarray(np.asarray(v, dtype=np.float32))
ones, ccmask = f32(np.ones((N,) * 3)), f32(r < 3)


def error(e1, e2):
    c = (np.trace(np.asarray(euler2matrix(*e1)).T @ np.asarray(euler2matrix(*e2))) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


n = a.particles
motl, true, subs = empty_motl(n), [], {}
for i in range(n):
    e = (rng.uniform(0, 360), rng.uniform(0, 360), np.degrees(np.arccos(rng.uniform(-1, 1))))
    true.append(e)
    subs[i + 1] = rotate_vol(f32(truth), e) + f32(a.particle_noise * rng.standard_normal((N,) * 3))
    motl["motl_idx"][i] = motl["subtomo_num"][i] = i + 1
    motl["halfset"][i] = "AB"[i % 2]
    d = rng.uniform(-a.start, a.start, 2) / 2
    motl["phi"][i], motl["psi"][i], motl["the"][i] = e[0] + d[0], e[1], e[2] + d[1]
start = np.array([error((motl["phi"][i], motl["psi"][i], motl["the"][i]), true[i]) for i in range(n)])

print(f"box {N}, {n} particles, particle noise {a.particle_noise:g}x the signal, start error median {np.median(start):.2f} deg; "
      f"{backend.info()}")
print("| reference noise | FSC 0.5 / 0.143 at shell | reference | median error, deg | difference from none, deg (± s.e.) |")
print("|---|---|---|---|---|")
t0 = time.perf_counter()
for noise in a.ref_noise:
    h = [truth + noise * rng.standard_normal(truth.shape) for _ in range(2)]
    curve = corrected_fsc(*(f32(v) for v in h), f32(mask))
    at = lambda t: next((k for k in range(1, curve.size) if curve[k] < t), curve.size)
    raw = prepare_references(*h, f32(mask), fsc_weight=False)
    w = xp.fft.ifftshift(reference_weight(np.clip(curve, 0, None), N))
    ways = {"none": (raw, ones), "lowpass": (raw, bandpass_3d(N, at(0.143), 3, 0, 0)),
            "stopgap": (prepare_references(*h, f32(mask)), ones),
            "clipped": ({k: xp.real(xp.fft.ifftn(xp.fft.fftn(v) * w)).astype(backend.FLOAT) for k, v in raw.items()}, ones),
            "perfect": ({"A": f32(truth)}, ones)}
    err = {}
    for name, (refs, bpf) in ways.items():
        out = align_iteration(motl, subs, refs, f32(mask), ccmask, ones, ones, bpf, 2, 3, 2, 3, N)
        err[name] = np.array([error((out["phi"][i], out["psi"][i], out["the"][i]), true[i]) for i in range(n)])
        d = err[name] - err["none"]
        print(f"| {noise:g} | {at(0.5)} / {at(0.143)} | {name} | {np.median(err[name]):.2f} | "
              f"{d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(n):.2f} |", flush=True)
print(f"{time.perf_counter() - t0:.0f} s")
