#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Build a STRUCTURED de-novo seed from a like-oriented particle cluster (Tool #2).

Instead of averaging all particles into a blob, this finds a group already in a consistent
orientation by **wedge-aware pairwise correlation** (Constrained Cross-Correlation) and averages
just that group -> a seed with real features. Pipeline: Tool #1 (`particle_qc`) pre-filters to
the top-M cleanest particles (keeps the O(M^2) matrix cheap); `pairwise.cc_matrix` scores every
pair over the observed Fourier region; `star_cluster` takes the tightest coherent group;
`cluster_seed` aligns it to the hub and averages.

    python examples/build_seed.py --subtomo-dir /path/to/subtomograms \
        --top-m 80 --lp-rad 16 --out /path/to/seed [--ref-check ref.mrc] [--render]
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subtomo-dir", required=True)
    ap.add_argument("--n", type=int, default=0, help="use first N particles (0 = all)")
    ap.add_argument("--top-m", type=int, default=80, help="Tool #1 pre-filter: pairwise over the top-M")
    ap.add_argument("--lp-rad", type=float, default=8.0, help="band-pass low-pass radius (Fourier px); "
                    "tight = focus the low-res envelope where bin-N SNR lives")
    ap.add_argument("--mask-sigma", type=float, default=11.0, help="real-space Gaussian particle mask sigma")
    ap.add_argument("--threshold", type=float, default=None, help="CC edge threshold (default: auto median+MAD)")
    ap.add_argument("--min-size", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-check", default=None, help="reference to report seed CC against")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    from stopgap_py import backend
    from stopgap_py.io.mrc import read_mrc, write_mrc
    from stopgap_py.filters.bandpass import bandpass_3d
    from stopgap_py.subtomo.particle_qc import rank_particles
    from stopgap_py.subtomo.pairwise import cc_matrix, star_cluster, cluster_seed, auto_threshold
    xp, tn = backend.xp, backend.to_numpy
    os.makedirs(args.out, exist_ok=True)
    print(backend.info())

    files = sorted(glob.glob(os.path.join(args.subtomo_dir, "*.mrc")))
    if args.n > 0:
        files = files[:args.n]
    subs = {i + 1: read_mrc(f, xp_out=True) for i, f in enumerate(files)}
    box = int(next(iter(subs.values())).shape[0])
    print(f"loaded {len(subs)} subtomograms (box {box})")

    # Tool #1: pre-filter to the cleanest top-M (keeps the pairwise matrix cheap + drops junk)
    ranked = rank_particles(subs)
    topm = [r["id"] for r in ranked[:args.top_m]]
    print(f"pre-filtered to top-{len(topm)} by seed quality (Tool #1)")

    bpf = bandpass_3d(box, args.lp_rad, 3, 1, 2)
    # real-space Gaussian particle mask — essential at low SNR (concentrates on the particle so
    # solvent noise doesn't dominate the normalisation)
    ax = xp.arange(box, dtype=backend.FLOAT)
    Xg, Yg, Zg = xp.meshgrid(ax, ax, ax, indexing="ij")
    dg = xp.sqrt((Xg - box // 2) ** 2 + (Yg - box // 2) ** 2 + (Zg - box // 2) ** 2)
    rmask = xp.exp(-(dg ** 2) / (2 * args.mask_sigma ** 2)).astype(backend.FLOAT)

    res = cluster_seed(subs, ids_subset=topm, fmask=bpf, rmask=rmask,
                       threshold=args.threshold, min_size=args.min_size)
    if res is None:
        M = cc_matrix({i: subs[i] for i in topm}, fmask=bpf, rmask=rmask)[1]
        off = M[~np.eye(len(topm), dtype=bool)]
        print(f"pairwise CC: off-diag median={np.median(off):.3f} max={off.max():.3f} "
              f"threshold={auto_threshold(M):.3f}")
        print("no coherent cluster found (raise --top-m, lower --min-size/--lp-rad, or set "
              "--threshold). At high orientational diversity a translation-only match is limited — "
              "the bootstrap (align-all-to-probe, SO(3)) is the route on real data; see "
              "STOPGAP/SEED_SELECTION.md.")
        return
    thr = auto_threshold(res["M"]) if args.threshold is None else args.threshold
    print(f"pairwise CC over {len(res['ids'])} particles: off-diag median={res['offdiag_median']:.3f} "
          f"max={res['offdiag_max']:.3f}  threshold={thr:.3f}")
    hub, members, mean_cc = res["hub"], res["members"], res["mean_cc"]
    print(f"coherent cluster: {len(members)} particles, hub id={hub}, mean intra-CC={mean_cc:.3f}")
    print(f"  members: {sorted(members)}")
    seed = res["seed"]
    seed_path = os.path.join(args.out, "seed_cluster.mrc")
    write_mrc(seed_path, seed)
    with open(os.path.join(args.out, "cluster_members.txt"), "w") as fh:
        fh.write(f"# hub={hub} mean_cc={mean_cc:.4f} n={len(members)}\n")
        for m in sorted(members):
            fh.write(f"{m}\t{os.path.basename(files[m - 1])}\n")

    def central(v):
        v = tn(v); q = box // 3
        return float((v[q:2 * q, q:2 * q, q:2 * q] ** 2).mean() / (v ** 2).mean())
    print(f"seed: central-density={central(seed):.3f}  (blob align-free ~ 2.5)")

    if args.ref_check:
        ref = tn(read_mrc(args.ref_check))
        def cc(a, b):
            a = tn(a).ravel() - tn(a).mean(); b = b.ravel() - b.mean()
            return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        print(f"seed raw CC vs {os.path.basename(args.ref_check)} = {cc(seed, ref):+.3f} "
              f"(un-aligned; a single-orientation cluster sits in ITS OWN frame)")
    print(f"wrote {seed_path}")

    if args.render:
        try:
            from PIL import Image
            v = tn(seed); b = v.shape[0] // 2
            panels = [v[b], v[:, b], v[:, :, b], v.sum(0)]
            imgs = [((p - p.min()) / (p.ptp() + 1e-9) * 255).astype("uint8") for p in panels]
            Image.fromarray(np.concatenate(imgs, axis=1)).save(os.path.join(args.out, "seed_cluster.png"))
            print(f"wrote seed_cluster.png")
        except Exception as e:
            print(f"  (render skipped: {e})")


if __name__ == "__main__":
    main()
