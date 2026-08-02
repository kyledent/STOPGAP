#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""De-novo subtomogram averaging from a directory of extracted subtomograms.

Runs the workflow entirely in STOPGAP-python's own convention (no external pose input
needed): alignment-free reference -> global orientation search -> gold-standard averaging
-> iterative local refinement -> exclude low-scoring particles. Data stays GPU-resident;
set STOPGAP_BACKEND=cupy for the GPU (default auto-selects it).

Example (GPU workstation):
    STOPGAP_BACKEND=cupy python examples/denovo_sta.py \
        --subtomo-dir /path/to/subtomograms --box 48 --n 0 \
        --global-angincr 30 --refine-iters 3 --exclude-percentile 25 \
        --out /path/to/sta_out [--ref-check /path/to/reference.mrc]
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subtomo-dir", required=True, help="dir of *.mrc subtomograms")
    ap.add_argument("--box", type=int, default=48)
    ap.add_argument("--n", type=int, default=0, help="use first N subtomos (0 = all)")
    ap.add_argument("--global-angincr", type=float, default=30.0, help="coarse global search step (deg)")
    ap.add_argument("--refine-iters", type=int, default=3, help="local-refinement iterations")
    ap.add_argument("--refine-angincr", type=float, default=10.0)
    ap.add_argument("--lp-rad", type=float, default=12.0, help="low-pass radius (Fourier px) for alignment")
    ap.add_argument("--mask-sigma", type=float, default=11.0)
    ap.add_argument("--cc-radius", type=float, default=9.0)
    ap.add_argument("--exclude-percentile", type=float, default=25.0, help="drop this %% lowest-score")
    ap.add_argument("--seed", default=None, help="MRC to use as the initial reference instead of the "
                    "global average (e.g. select_seed.py's seed.mrc) — the bootstrap start that gives "
                    "the alignment real structure to lock onto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-check", default=None, help="optional reference map to report CC against")
    args = ap.parse_args()

    from stopgap_py import backend
    from stopgap_py.io.mrc import read_mrc, write_mrc
    from stopgap_py.io.motl import empty_motl, write_motl
    from stopgap_py.filters.bandpass import bandpass_3d
    from stopgap_py.subtomo import driver
    xp, tn = backend.xp, backend.to_numpy
    os.makedirs(args.out, exist_ok=True)
    box = args.box
    print(backend.info())

    files = sorted(glob.glob(os.path.join(args.subtomo_dir, "*.mrc")))
    if args.n > 0:
        files = files[:args.n]
    subs = {i + 1: read_mrc(f, xp_out=True) for i, f in enumerate(files)}
    print(f"loaded {len(subs)} subtomograms (box {box})")

    def cc(a, b):
        a = tn(a).ravel().astype(np.float64); b = tn(b).ravel().astype(np.float64)
        a = a - a.mean(); b = b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

    def central(v):
        v = tn(v); q = box // 3
        return float((v[q:2 * q, q:2 * q, q:2 * q] ** 2).mean() / (v ** 2).mean())

    ref_chk = read_mrc(args.ref_check) if args.ref_check else None

    # masks + low-pass band-pass for alignment
    ax = xp.arange(box, dtype=backend.FLOAT)
    X, Y, Z = xp.meshgrid(ax, ax, ax, indexing="ij")
    d = xp.sqrt((X - box // 2) ** 2 + (Y - box // 2) ** 2 + (Z - box // 2) ** 2)
    mask = xp.exp(-(d ** 2) / (2 * args.mask_sigma ** 2)).astype(backend.FLOAT)
    mask = xp.where(mask < np.exp(-2), xp.asarray(0, dtype=backend.FLOAT), mask)
    ccmask = (d < args.cc_radius).astype(backend.FLOAT)
    cube = (0.5 * (1 + xp.cos(np.pi * xp.clip(d / (box // 2), 0, 1)))).astype(backend.FLOAT)
    bpf = bandpass_3d(box, args.lp_rad, 3, 1, 2)
    ones = xp.ones((box,) * 3, dtype=backend.FLOAT)

    # initial reference: a supplied seed (bootstrap) or the alignment-free global average
    if args.seed:
        ref0 = xp.asarray(read_mrc(args.seed), dtype=backend.FLOAT)
        write_mrc(os.path.join(args.out, "ref_seed.mrc"), ref0)
        print(f"[seed] {os.path.basename(args.seed)} std={float(tn(ref0).std()):.4f} "
              f"central={central(ref0):.3f}"
              + (f" CCref={cc(ref0, ref_chk):+.3f}" if ref_chk is not None else ""))
    else:
        ref0 = sum(subs.values()) / len(subs)
        write_mrc(os.path.join(args.out, "ref_alignfree.mrc"), ref0)
        print(f"[align-free] std={float(tn(ref0).std()):.4f} central={central(ref0):.3f}"
              + (f" CCref={cc(ref0, ref_chk):+.3f}" if ref_chk is not None else ""))

    motl = empty_motl(len(subs))
    for i in range(len(subs)):
        motl["motl_idx"][i] = i + 1; motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A" if i % 2 == 0 else "B"; motl["score"][i] = 1.0

    ga = int(round(180 / args.global_angincr))
    t = time.perf_counter()
    motl = driver.global_align_iteration(
        motl, subs, ref0, mask, ccmask, ones, ones, bpf,
        args.global_angincr, ga, args.global_angincr, ga, box)
    print(f"[global align] {time.perf_counter() - t:.0f}s  mean score={float(np.mean(motl['score'])):.3f}")

    def do_average(m):
        return driver.average_iteration(m, subs, mask, ones, ones, ones, cube, bpf,
                                         fthresh=1000.0, symmetry="C1")

    for it in range(args.refine_iters + 1):
        avg = do_average(motl)
        write_mrc(os.path.join(args.out, f"ref_iter{it}_A.mrc"), avg["ref_A"])
        write_mrc(os.path.join(args.out, f"ref_iter{it}_fom.mrc"), avg["fom"])
        line = (f"[iter {it}] Astd={float(tn(avg['ref_A']).std()):.4f} central={central(avg['fom']):.3f}"
                f" FSC[:4]={np.round(avg['fsc'][:4], 2)} A/BCC={cc(avg['ref_A'], avg['ref_B']):.3f}")
        if ref_chk is not None:
            line += f" CCref={cc(avg['fom'], ref_chk):+.3f}"
        print(line)
        if it == args.refine_iters:
            break
        # local refinement against the current combined reference
        t = time.perf_counter()
        motl = driver.align_iteration(
            motl, subs, {"A": avg["ref_A"], "B": avg["ref_B"]}, mask, ccmask, ones, ones, bpf,
            args.refine_angincr, 2, args.refine_angincr, 2, box)
        print(f"  local refine iter{it + 1}: {time.perf_counter() - t:.0f}s"
              f"  mean score={float(np.mean(motl['score'])):.3f}")

    # exclude low-scoring particles, final average
    thr = np.percentile(motl["score"], args.exclude_percentile)
    keep = motl["score"] >= thr
    print(f"[exclude] dropping {int((~keep).sum())}/{len(keep)} below score {thr:.3f}")
    kept = {f: motl[f][keep] for f in motl}
    kept_subs = {int(kept["subtomo_num"][i]): subs[int(kept["subtomo_num"][i])]
                 for i in range(len(kept["motl_idx"]))}
    favg = driver.average_iteration(kept, kept_subs, mask, ones, ones, ones, cube, bpf,
                                    fthresh=1000.0, symmetry="C1")
    write_mrc(os.path.join(args.out, "ref_final_fom.mrc"), favg["fom"])
    write_motl(os.path.join(args.out, "final_motl.star"), kept)
    line = (f"[final] central={central(favg['fom']):.3f} FSC[:4]={np.round(favg['fsc'][:4], 2)}"
            f" A/BCC={cc(favg['ref_A'], favg['ref_B']):.3f}")
    if ref_chk is not None:
        line += f" CCref={cc(favg['fom'], ref_chk):+.3f}"
    print(line)
    print(f"outputs in {args.out}")


if __name__ == "__main__":
    main()
