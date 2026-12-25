#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""What the wedge list adds to alignment and averaging.

Known answer: a known volume at known random poses. Each particle is multiplied by |CTF|, exposure decay and
the missing wedge of a +/-60 degree tilt series (all from the same slice filters, as if phase-flipped), with
white noise inside the measured wedge. Particles start --start degrees off about a random axis and get one
local search and one average with the package's drivers, using

  none      no filters          wedge   the missing wedge          full    wedge, exposure and CTF

Reported: median error; mean paired difference from "none" with its standard error; and, for the average made at
the TRUE poses, its mean FSC with the known volume over shells 2 to 0.75 Nyquist and its correlation with it
inside the mask, as summed and after the FSC weighting STOPGAP applies when it loads a reference. FSC ignores
the amplitude of each shell, which is what the weights restore; the correlation does not. An average at the poses found is no guide: particles aligned to a known volume copy it in their noise.
Usage: wedge_filters.py [--particles 80] [--noise 1.5] [--seed 11]
"""
import argparse
import time

import numpy as np

from stopgap_py import backend
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.filters.edge import cube_mask
from stopgap_py.geom.euler import euler2matrix, matrix2euler
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo.driver import align_iteration, average_iteration
from stopgap_py.subtomo.filters import WedgeFilters, averaging_lowpass
from stopgap_py.subtomo.fsc import fsc
from stopgap_py.subtomo.reference import prepare_references

ap = argparse.ArgumentParser()
ap.add_argument("--particles", type=int, default=80)
ap.add_argument("--box", type=int, default=48)
ap.add_argument("--noise", type=float, default=1.5)
ap.add_argument("--start", type=float, default=4.0)
ap.add_argument("--seed", type=int, default=11)
a = ap.parse_args()
N, n, xp, tn, rng = a.box, a.particles, backend.xp, backend.to_numpy, np.random.default_rng(a.seed)
ax = np.arange(N) - N // 2
x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
r, R0 = np.sqrt(x * x + y * y + z * z), 0.33 * N
c = rng.standard_normal((60, 3)); c *= (R0 * rng.uniform(0, 1, 60) ** (1 / 3) / np.linalg.norm(c, axis=1))[:, None]
truth = sum(np.exp(-((x - p) ** 2 + (y - q) ** 2 + (z - s) ** 2) / (2 * 1.0 ** 2)) for p, q, s in c)
f32 = lambda v: backend.asarray(np.asarray(v, dtype=np.float32))
truth = f32(truth / truth[r < R0].std())
mask = f32(0.5 * (1 + np.cos(np.pi * np.clip((r - R0 - 2) / 4, 0, 1))))
ones, cc, bpf = f32(np.ones((N,) * 3)), f32(r < 3), bandpass_3d(N, 18, 3, 1, 2)
sphere, lpf = averaging_lowpass(N)

tilts = np.arange(-60.0, 61.0, 3.0)
order = np.argsort(np.argsort(np.abs(tilts), kind="stable"))                     # dose-symmetric
entry = {"tomo_num": 1, "pixelsize": 3.0, "tomo_x": 1024, "tomo_y": 1024, "tomo_z": 512, "tilt_angle": tilts,
         "defocus": np.full((tilts.size, 1), 3.0), "exposure": 3.0 * (order + 1.0), "voltage": 300.0,
         "amp_contrast": 0.07, "cs": 2.7}
kinds = {"none": None, "wedge": WedgeFilters([entry], N, calc_exp=False, calc_ctf=False), "full": WedgeFilters([entry], N)}


def angle(p, q):
    return np.degrees(np.arccos(np.clip((np.trace(p.T @ q) - 1) / 2, -1, 1)))


def small_rotation(deg):
    v = rng.standard_normal(3); v /= np.linalg.norm(v)
    k, t = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]), np.radians(deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


motl, exact, true, subs = empty_motl(n), None, [], {}
motl["motl_idx"][:] = motl["subtomo_num"][:] = np.arange(1, n + 1)
motl["tomo_num"][:], motl["score"][:] = 1, 1.0
motl["halfset"][:] = np.resize(np.array(["A", "B"], dtype=object), n)
for k in "xyz":
    motl[f"orig_{k}"][:] = rng.uniform(-300, 300 if k != "z" else 0, n)          # local defocus varies
exact = {k: np.array(v, copy=True) for k, v in motl.items()}
signal = kinds["full"].bind(motl)
for i in range(n):
    e = (rng.uniform(0, 360), rng.uniform(0, 360), np.degrees(np.arccos(rng.uniform(-1, 1))))
    true.append(np.asarray(euler2matrix(*e)))
    clean = xp.fft.fftn(rotate_vol(truth, e)) * signal.reference(motl, i)
    noise = xp.fft.fftn(f32(a.noise * rng.standard_normal((N,) * 3))) * signal.particle(motl, i)
    subs[i + 1] = xp.fft.ifftn(clean + noise).real.astype(backend.FLOAT)
    exact["phi"][i], exact["psi"][i], exact["the"][i] = e
    motl["phi"][i], motl["psi"][i], motl["the"][i] = matrix2euler(small_rotation(a.start) @ true[-1])

print(f"box {N}, 3 Å/px, {n} particles, noise {a.noise:g}x the signal, start {a.start:g} deg off, search 2 deg x 3, seed {a.seed}; "
      f"{backend.info()}")
print("| filters | median error, deg | difference from none, deg (± s.e.) | average: FSC with truth | correlation with truth, as summed | correlation, FSC-weighted |")
print("|---|---|---|---|---|---|")
t0, err = time.perf_counter(), {}
for name, w in kinds.items():
    f = w.bind(motl) if w else None
    out = align_iteration(motl, subs, {"A": truth}, mask, cc, f.reference if w else ones, f.particle if w else ones, bpf,
                          2, 3, 2, 3, N)
    err[name] = np.array([angle(np.asarray(euler2matrix(float(out["phi"][i]), float(out["psi"][i]), float(out["the"][i]))),
                                true[i]) for i in range(n)])
    f = w.bind(exact, centred=True) if w else None
    av = average_iteration(exact, subs, mask, f.particle if w else ones, f.reference if w else ones, sphere, cube_mask(N, 3),
                           lpf, 500.0)
    loaded = prepare_references(av["ref_A"], av["ref_B"], mask, ignore_halfsets=True)["A"]
    av = (av["ref_A"] + av["ref_B"]) / 2
    inside = tn(mask) > 0.5
    limited = tn(xp.fft.ifftn(xp.fft.fftn(truth) * lpf).real)
    q = [fsc(av, truth, mask)[2:18].mean()] + [np.corrcoef(tn(v)[inside], limited[inside])[0, 1] for v in (av, loaded)]
    d = err[name] - err["none"]
    print(f"| {name} | {np.median(err[name]):.2f} | {d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(n):.2f} | {q[0]:.3f} | {q[1]:.3f} | {q[2]:.3f} |", flush=True)
print(f"{time.perf_counter() - t0:.0f} s")
