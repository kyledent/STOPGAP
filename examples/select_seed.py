#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Rank subtomograms by orientation-invariant quality to pick a de-novo STA **seed**.

Instead of seeding de-novo averaging from a global blob (which has no high-res feature to align
to), pick a single GOOD particle: compact, high-contrast, correctly sized, well-centred. This
scores every particle from its spherical (radial) average + real-space stats — all
orientation-invariant, so no poses are needed — writes a per-particle table, names the best
seed(s), and (optionally) saves the best particle as an MRC to seed a run.

    python examples/select_seed.py --subtomo-dir /path/to/subtomograms \
        --out /path/to/qc --save-seed --top 10 [--render]
"""
from __future__ import annotations

import argparse
import glob
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subtomo-dir", required=True)
    ap.add_argument("--n", type=int, default=0, help="use first N (0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=10, help="how many to report/save")
    ap.add_argument("--r-central", type=float, default=0.33)
    ap.add_argument("--r-bg", type=float, default=0.40)
    ap.add_argument("--k-sigma", type=float, default=2.0)
    ap.add_argument("--save-seed", action="store_true", help="write the best particle as seed.mrc")
    ap.add_argument("--render", action="store_true", help="write PNGs of the top/bottom particles")
    args = ap.parse_args()

    from stopgap_py import backend
    from stopgap_py.io.mrc import read_mrc, write_mrc
    from stopgap_py.subtomo.particle_qc import rank_particles
    os.makedirs(args.out, exist_ok=True)
    print(backend.info())

    files = sorted(glob.glob(os.path.join(args.subtomo_dir, "*.mrc")))
    if args.n > 0:
        files = files[:args.n]
    subs = {i + 1: read_mrc(f, xp_out=True) for i, f in enumerate(files)}
    fmap = {i + 1: files[i] for i in range(len(files))}
    print(f"scoring {len(subs)} subtomograms for seed quality ...")

    ranked = rank_particles(subs, r_central=args.r_central, r_bg=args.r_bg, k_sigma=args.k_sigma)

    # per-particle table (CSV: rank, id, file, metrics)
    csv = os.path.join(args.out, "particle_qc.csv")
    cols = ["contrast", "size", "volume", "centered", "compact", "seed_score"]
    with open(csv, "w") as fh:
        fh.write("rank,id,file," + ",".join(cols) + "\n")
        for rank, r in enumerate(ranked, 1):
            fh.write(f"{rank},{r['id']},{os.path.basename(fmap[r['id']])},"
                     + ",".join(f"{r[c]:.4f}" for c in cols) + "\n")
    print(f"wrote {csv}")

    def show(r, tag):
        print(f"  [{tag}] id={r['id']:4d} {os.path.basename(fmap[r['id']]):20s} "
              f"contrast={r['contrast']:.2f} size={r['size']:.1f} vol={r['volume']:5d} "
              f"centered={r['centered']:.2f} compact={r['compact']:.2f} seed={r['seed_score']:+.2f}")
    print(f"\nTOP {args.top} seed candidates:")
    for r in ranked[:args.top]:
        show(r, "top")
    print("WORST 3 (junk/edge):")
    for r in ranked[-3:]:
        show(r, "low")

    best = ranked[0]
    print(f"\nBEST SEED: id={best['id']}  file={fmap[best['id']]}")
    if args.save_seed:
        seed_path = os.path.join(args.out, "seed.mrc")
        write_mrc(seed_path, subs[best["id"]])
        print(f"wrote {seed_path}  (use as the reference for a seeded run)")

    if args.render:
        try:
            from PIL import Image
            import numpy as np
        except Exception:
            print("  (--render needs pillow; skipped)"); return
        def tile(r):
            v = backend.to_numpy(subs[r["id"]]); b = v.shape[0] // 2
            sl = v[b]; sl = (sl - sl.min()) / (sl.ptp() + 1e-9)
            return (sl * 255).astype("uint8")
        for tag, group in (("top", ranked[:args.top]), ("bottom", ranked[-args.top:])):
            imgs = [tile(r) for r in group]
            w = imgs[0].shape[1]; strip = np.concatenate(imgs, axis=1)
            Image.fromarray(strip).save(os.path.join(args.out, f"seed_{tag}.png"))
        print(f"wrote seed_top.png / seed_bottom.png in {args.out}")


if __name__ == "__main__":
    main()
