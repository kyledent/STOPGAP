#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Choosing a duplicate-exclusion radius for particles on a lattice.

Two modes:

**model** (no data needed) — greedy exclusion ("keep the best, delete everything within R,
repeat") applied to an ideal lattice of spacing ``a`` with paracrystalline jitter. The point is
that the removed fraction is a **step function** of ``R/a``: ~0 below the spacing, then a jump
to well over half as soon as R reaches the nearest-neighbour distance. Where your measured
removal sits on that curve says what is actually being deleted.

**measure** (give it particle coordinates) — the nearest-neighbour distance histogram and the
removed-fraction sweep for real picks. Duplicates pile up near zero, the lattice sits at the
spacing, and the exclusion radius belongs in the **valley between them**. If there is no valley,
duplicates and genuine neighbours are not separable and any radius is arbitrary.

Usage:
    python3 dedup_radius_model.py --jitter 0.08
    python3 dedup_radius_model.py --coords picks.txt --pixelsize 7.16 --spacing 33
        # coords: whitespace-separated x y z per line, in pixels
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def greedy_keep(pts, R, score):
    """Greedy non-maximum suppression; returns a boolean keep-mask."""
    order = np.argsort(-score)
    alive = np.ones(len(pts), bool)
    keep = np.zeros(len(pts), bool)
    for i in order:
        if not alive[i]:
            continue
        keep[i] = True
        alive[np.linalg.norm(pts - pts[i], axis=1) < R] = False
    return keep


def hex_sheet(n=40, jitter=0.08, rng=None):
    """Hexagonal (triangular) sheet of unit spacing — a 2-D paracrystalline array."""
    rng = rng or np.random.default_rng(0)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    p = np.stack([(i + 0.5 * j).ravel(), (np.sqrt(3) / 2 * j).ravel(),
                  np.zeros(n * n)], 1).astype(float)
    return p + rng.normal(0, jitter, p.shape)


def cubic(n=18, jitter=0.08, rng=None):
    rng = rng or np.random.default_rng(0)
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
    return g + rng.normal(0, jitter, g.shape)


def model(jitter, radii):
    rng = np.random.default_rng(0)
    out = {}
    for name, pts in (("hex sheet", hex_sheet(jitter=jitter, rng=rng)),
                      ("simple cubic", cubic(jitter=jitter, rng=rng))):
        sc = rng.random(len(pts))
        rows = []
        for R in radii:
            frac = greedy_keep(pts, R, sc).mean()
            rows.append({"R_over_a": R, "retained": round(float(frac), 4),
                         "removed": round(float(1 - frac), 4)})
        out[name] = {"n_points": int(len(pts)), "jitter_in_a": jitter, "sweep": rows}
        print(f"{name}  (N={len(pts)}, jitter {jitter}a)")
        for r in rows:
            print(f"   R/a={r['R_over_a']:4.2f}   retained {100*r['retained']:5.1f} %"
                  f"   removed {100*r['removed']:5.1f} %")
    return out


def measure(coords, pixelsize, spacing, radii_px):
    pts = np.loadtxt(coords)[:, :3].astype(float)
    rng = np.random.default_rng(0)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    print(f"{len(pts)} particles; nearest-neighbour distance (px): "
          f"median {np.median(nn):.2f}, 5th pct {np.percentile(nn, 5):.2f}")
    if pixelsize:
        print(f"   in Å: median {np.median(nn)*pixelsize:.1f}"
              + (f"   (stated lattice spacing {spacing} Å = "
                 f"{spacing/pixelsize:.2f} px)" if spacing else ""))
    hist, edges = np.histogram(nn, bins=40)
    for h, lo, hi in zip(hist, edges[:-1], edges[1:]):
        print(f"   {lo:6.2f}–{hi:6.2f} px | {'#' * int(60 * h / max(hist.max(), 1))} {h}")
    sc = rng.random(len(pts))
    sweep = []
    for R in radii_px:
        frac = greedy_keep(pts, R, sc).mean()
        sweep.append({"R_px": R, "R_A": (R * pixelsize if pixelsize else None),
                      "retained": round(float(frac), 4), "removed": round(float(1 - frac), 4)})
        print(f"   R={R:5.2f} px"
              + (f" ({R*pixelsize:6.1f} Å)" if pixelsize else "")
              + f"   retained {100*frac:5.1f} %   removed {100*(1-frac):5.1f} %")
    return {"n_particles": int(len(pts)), "nn_median_px": float(np.median(nn)),
            "nn_p5_px": float(np.percentile(nn, 5)), "sweep": sweep}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coords", default=None, help="x y z per line, in pixels")
    ap.add_argument("--pixelsize", type=float, default=None, help="Å/px of those coordinates")
    ap.add_argument("--spacing", type=float, default=None, help="lattice spacing in Å")
    ap.add_argument("--jitter", type=float, default=0.08, help="model jitter, in units of a")
    ap.add_argument("--radii", default=None, help="comma-separated radii (R/a, or px with --coords)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.coords:
        radii = ([float(r) for r in args.radii.split(",")] if args.radii
                 else [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8])
        out = measure(args.coords, args.pixelsize, args.spacing, radii)
    else:
        radii = ([float(r) for r in args.radii.split(",")] if args.radii
                 else [0.3, 0.5, 0.8, 1.0, 1.05, 1.2, 1.5, 1.74, 2.0])
        out = model(args.jitter, radii)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
