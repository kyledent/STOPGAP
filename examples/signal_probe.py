#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Probe where orientational signal emerges — sweep low-pass (resolution) and binning.

Measures, per (binning, low-pass), the CC signal of masked particle pairs vs a phase-randomised
noise floor, and the CC-vs-orientation contrast (is orientation a distinct peak or a flat
envelope?). Prints a table + a recommendation on the effective resolution of usable orientation
signal and whether finer binning (re-extraction) would help. Cheap enough to run on a laptop.

    python examples/signal_probe.py --subtomo-dir /path/to/subtomograms \
        --pixsize 15.68 --bins 1,2 --n-pairs 12 --out /path/to/probe [--render]
"""
from __future__ import annotations

import argparse
import glob
import os


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subtomo-dir", required=True)
    ap.add_argument("--n", type=int, default=0, help="load first N particles (0 = all)")
    ap.add_argument("--pixsize", type=float, default=None, help="native pixel size (A) for the resolution column")
    ap.add_argument("--bins", default="1,2", help="comma list of downsample factors (1 = native)")
    ap.add_argument("--n-pairs", type=int, default=12)
    ap.add_argument("--n-noise", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render", action="store_true", help="save a gap/contrast-vs-resolution plot")
    args = ap.parse_args()

    from stopgap_py import backend
    from stopgap_py.io.mrc import read_mrc
    from stopgap_py.subtomo.signal_probe import probe_resolution
    os.makedirs(args.out, exist_ok=True)
    print(backend.info())

    files = sorted(glob.glob(os.path.join(args.subtomo_dir, "*.mrc")))
    if args.n > 0:
        files = files[:args.n]
    subs = {i + 1: read_mrc(f, xp_out=True) for i, f in enumerate(files)}
    box = int(next(iter(subs.values())).shape[0])
    bins = tuple(int(b) for b in args.bins.split(","))
    print(f"loaded {len(subs)} subtomograms (box {box}); probing bins {bins} "
          f"{'@ %.3f A/px' % args.pixsize if args.pixsize else ''}")

    out = probe_resolution(subs, pixsize_A=args.pixsize, bins=bins,
                           n_pairs=args.n_pairs, n_noise=args.n_noise)
    rows = out["rows"]

    hdr = (f"{'bin':>3} {'box':>4} {'lp':>5} {'res_A':>7} {'signal':>7} {'noise':>6} {'gap':>6} "
           f"{'orient_c':>8} {'noise_c':>7} {'contr_gap':>9} {'Nyq':>4}")
    print("\n" + hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['bin']:>3} {r['box']:>4} {r['lp_rad']:>5} {str(r['res_A']):>7} "
              f"{r['signal']:>7.3f} {r['noise']:>6.3f} {r['gap']:>6.3f} {r['orient_contrast']:>8.2f} "
              f"{r['noise_contrast']:>7.2f} {r['contrast_gap']:>9.2f} {'*' if r['at_nyquist'] else '':>4}")
    with open(os.path.join(args.out, "signal_probe.csv"), "w") as fh:
        fh.write("bin,box,lp_rad,res_A,signal,noise,gap,orient_contrast,noise_contrast,contrast_gap,at_nyquist\n")
        for r in rows:
            fh.write(f"{r['bin']},{r['box']},{r['lp_rad']},{r['res_A']},{r['signal']},{r['noise']},"
                     f"{r['gap']},{r['orient_contrast']},{r['noise_contrast']},{r['contrast_gap']},{r['at_nyquist']}\n")
    print(f"\nRECOMMENDATION: {out['recommendation']}")
    print(f"wrote {os.path.join(args.out, 'signal_probe.csv')}")

    if args.render:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
            for b in sorted(set(r["bin"] for r in rows)):
                rr = [r for r in rows if r["bin"] == b]
                x = [r["res_A"] if r["res_A"] else r["lp_rad"] for r in rr]
                ax1.plot(x, [r["gap"] for r in rr], "o-", label=f"bin{b}")
                ax2.plot(x, [r["contrast_gap"] for r in rr], "s-", label=f"bin{b}")
            for ax, ttl, yl in ((ax1, "signal above noise floor", "gap (signal - noise CC)"),
                                (ax2, "orientation resolvability", "contrast_gap (signal - null peak sharpness)")):
                ax.set_xlabel("resolution (A)" if rows[0]["res_A"] else "low-pass radius (px)")
                ax.set_ylabel(yl); ax.set_title(ttl); ax.legend(); ax.grid(alpha=0.3)
                ax.invert_xaxis()   # finer resolution to the right
            ax1.axhline(0.03, color="k", ls="--", lw=0.8, alpha=0.6)
            ax2.axhline(0.3, color="k", ls="--", lw=0.8, alpha=0.6)
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "signal_probe.png"), dpi=110)
            print(f"wrote {os.path.join(args.out, 'signal_probe.png')}")
        except Exception as e:
            print(f"  (plot skipped: {e})")


if __name__ == "__main__":
    main()
