#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Is the C2 symmetry real, and what does applying it do to the FSC?

Two iterations of the same refinement that differ by the application of C2 raise three separate
questions, and they need separate tests:

1. **Is the symmetry there?** Measured on the map *before* symmetrisation: the masked
   self-correlation of the map with its own 180° rotation. A symmetrised map scores ~1 by
   construction, so only the unsymmetrised one is evidence.
2. **Where is the axis?** The self-CC is scanned over directions on a hemisphere and over the
   rotation angle, so a genuine 2-fold shows as a single sharp peak at 180° about one direction
   rather than a broad plateau (which is what a featureless or spherical map gives).
3. **What does applying it cost or buy?** Symmetrising averages the two halves of the map: if
   the symmetry is real that is a √2 gain in SNR, and if it is not it smears real asymmetric
   density. Both show up in the FSC, so the FSC is computed with and without symmetry applied.

Figure:
  fig17_symmetry_evaluation.png

Usage:
    python3 symmetry_evaluation.py [--maps <dir>] [--out <figdir>] [--sym-order 2]
        [--angle-step 5] [--n-directions 200]
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation as Rot

import fsc_core as fc
import study_config as scfg

warnings.filterwarnings("ignore", category=RuntimeWarning)

CUTOFF = 6
ITER_PALETTE = ("#1f6fb4", "#c0392b", "#2ecc71", "#e08a1e", "#6a51a3")


def protein_positive(vol):
    """Return the map with protein POSITIVE, plus a flag saying whether it was inverted.

    Subtomogram averages are often written with dark (negative) protein. Every density-masked
    measurement below thresholds *above* the mean, so on a dark map it would select solvent and
    return meaningless (often negative) correlations.
    """
    from scipy.stats import skew
    return (-vol, True) if skew(vol.ravel()) < 0 else (vol, False)


def exact_c2(vol, axis, matlab_centre=True):
    """Exact 180 deg rotation about a coordinate axis — an index flip, no interpolation.

    ``axis`` is 0/1/2 in (z,y,x). With MATLAB's centre convention (``floor(N/2)+1``, i.e. 0-based
    index N/2) the flip is ``j -> N-j``, which is ``flip`` followed by ``roll(+1)``; the plain
    numpy flip ``j -> N-1-j`` corresponds to a centre half a voxel lower.
    """
    axes = [a for a in range(3) if a != axis]
    out = vol
    for a in axes:
        out = np.flip(out, axis=a)
        if matlab_centre:
            out = np.roll(out, 1, axis=a)
    return out


def rotate_volume(vol, R, centre=None, order=3):
    """Rotate about ``centre`` (default: the box centre) with cubic interpolation."""
    c = np.array(vol.shape, float) / 2.0 if centre is None else np.asarray(centre, float)
    off = c - R @ c
    return affine_transform(vol, R, offset=off, order=order, mode="constant", cval=0.0)


def plain_cc(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else -1.0


def masked_self_cc(vol, R, centre=None, thr=None):
    """Correlation of a map with its own rotation, over the density region only.

    Masking matters: over a full box the solvent dominates a plain CC and every rotation looks
    symmetric. (Same construction as poser's ``align_volumes._self_cc``.)
    """
    thr = float(vol.mean() + 0.5 * vol.std()) if thr is None else thr
    rot = rotate_volume(vol, R, centre)
    m = (vol > thr) | (rot > thr)
    a, b = vol[m], rot[m]
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else -1.0


def fibonacci_directions(n):
    """~Uniform directions on a hemisphere (axes are undirected, so a hemisphere is enough)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)              # 0..pi/2 over the hemisphere
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(phi), np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta)], 1)


def symmetrise(vol, axis, order, centre=None):
    """Average the map over the ``order``-fold rotations about ``axis``."""
    acc = np.zeros_like(vol)
    for k in range(order):
        R = Rot.from_rotvec(axis * (2 * np.pi * k / order)).as_matrix()
        acc += vol if k == 0 else rotate_volume(vol, R, centre)
    return acc / order


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--sym-order", type=int, default=2)
    ap.add_argument("--angle-step", type=float, default=5.0)
    ap.add_argument("--n-directions", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--cutoff", type=int, default=CUTOFF)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    mask = ds.mask()
    n = ds.signal_max_shell
    x = np.arange(1, n + 1) / ds.extent_A
    order = args.sym_order
    results = {"dataset": ds.describe(), "sym_order": order, "cutoff": args.cutoff,
               "per_iteration": {}}

    # ---- 1/2. direction scan and angle scan, per iteration ---------------------------
    dirs = fibonacci_directions(args.n_directions)
    scan = {}
    for it in ds.iters:
        avg = maps.get((it, "avg"))
        if avg is None:
            avg = 0.5 * (maps[(it, "A")] + maps[(it, "B")])
        avg, inverted = protein_positive(avg)
        # interpolation-free anchors: 180 deg about each coordinate axis, both centre conventions
        exact = {f"axis{a}_{lab}": plain_cc(avg, exact_c2(avg, a, ml))
                 for a in range(3) for ml, lab in ((True, "matlab_centre"), (False, "np_centre"))}
        # the same flips scored the way the direction scan scores them (masked, density only),
        # so the anchors and the scan are directly comparable
        thr_ = float(avg.mean() + 0.5 * avg.std())
        for a in range(3):
            rot_ = exact_c2(avg, a, True)
            m_ = (avg > thr_) | (rot_ > thr_)
            u, v = avg[m_] - avg[m_].mean(), rot_[m_] - rot_[m_].mean()
            exact[f"axis{a}_masked"] = float((u * v).sum()
                                             / np.sqrt((u * u).sum() * (v * v).sum()))
        print(f"  iter {it}: density inverted = {inverted}; exact 180° flips "
              + ", ".join(f"{k.split('_')[0]}:{v:.3f}" for k, v in exact.items()
                          if k.endswith("matlab_centre")))
        cc_dir = np.array([masked_self_cc(avg, Rot.from_rotvec(d * (2 * np.pi / order))
                                          .as_matrix()) for d in dirs])
        best = int(np.argmax(cc_dir))
        axis = dirs[best]
        angles = np.arange(0, 360, args.angle_step)
        cc_ang = np.array([masked_self_cc(avg, Rot.from_rotvec(axis * np.radians(t)).as_matrix())
                           for t in angles])
        scan[it] = {"cc_dir": cc_dir, "axis": axis, "angles": angles, "cc_ang": cc_ang,
                    "avg": avg, "exact": exact, "inverted": inverted}
        print(f"  iter {it}: best {order}-fold axis (z,y,x) = "
              f"({axis[0]:+.3f}, {axis[1]:+.3f}, {axis[2]:+.3f}), "
              f"self-CC {cc_dir[best]:.3f}  [median over directions {np.median(cc_dir):.3f}]")
        results["per_iteration"][str(it)] = {
            "density_inverted_for_analysis": bool(inverted),
            "exact_180_flip_cc": {k: round(v, 4) for k, v in exact.items()},
            "best_axis_zyx": axis.tolist(),
            "best_self_cc": float(cc_dir[best]),
            "median_self_cc_over_directions": float(np.median(cc_dir)),
            "self_cc_contrast": float(cc_dir[best] - np.median(cc_dir)),
            "cc_at_180": float(cc_ang[np.argmin(np.abs(angles - 180))]),
        }

    # ---- 3. what applying the symmetry does to the FSC -------------------------------
    it0 = ds.iters[0]                      # the unsymmetrised iteration
    axis = scan[it0]["axis"]
    a0, b0 = maps[(it0, "A")], maps[(it0, "B")]
    sym_exact = lambda v: 0.5 * (v + exact_c2(v, 0, True))     # C2 about z, no interpolation
    variants = {
        f"iter {it0}, as refined": (a0, b0),
        f"iter {it0}, C{order} about z (exact)": (sym_exact(a0), sym_exact(b0)),
        f"iter {it0}, C{order} about its own best axis": (symmetrise(a0, axis, order),
                                                          symmetrise(b0, axis, order)),
        f"iter {ds.iters[-1]}, as refined": (maps[(ds.iters[-1], "A")],
                                             maps[(ds.iters[-1], "B")]),
    }
    curves = {}
    for name, (aa, bb) in variants.items():
        r = fc.fsc_phase_randomized(aa, bb, mask, args.cutoff, args.repeats, "fixed", seed=1)
        rep = fc.resolution_report(r["corr_fsc"][:n], ds.box, ds.pixelsize)
        curves[name] = {"corr": r["corr_fsc"][:n], "res": float(rep["res_first"]),
                        "denom": float(np.min(r["denom"][:n][args.cutoff:]))}
        print(f"  FSC — {name}: 0.143 at {rep['res_first']:.1f} Å")
    results["fsc_variants"] = {k: {"res_0p143": v["res"],
                                   "min_denom_above_cutoff": v["denom"],
                                   "corr_fsc": v["corr"].tolist()} for k, v in curves.items()}

    # ---- 4. where the asymmetry is ----------------------------------------------------
    avg0 = scan[it0]["avg"]                     # already sign-corrected
    sym0 = 0.5 * (avg0 + exact_c2(avg0, 0, True))
    resid = avg0 - sym0
    d = fc.distance_array(avg0.shape) * ds.pixelsize
    bin_A = ds.native_pixelsize / 2
    edges = np.arange(0, 0.5 * ds.extent_A + bin_A, bin_A)
    rr, frac = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (d >= lo) & (d < hi)
        if sel.sum() < 8:
            continue
        rr.append(0.5 * (lo + hi))
        frac.append(float(np.sqrt((resid[sel] ** 2).mean())
                          / max(np.sqrt((avg0[sel] ** 2).mean()), 1e-30)))
    rr, frac = np.array(rr), np.array(frac)
    results["asymmetry_profile"] = {"radius_A": rr.tolist(), "rms_residual_fraction": frac.tolist()}

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    colour = {it: ITER_PALETTE[i % len(ITER_PALETTE)] for i, it in enumerate(ds.iters)}

    ax = axes[0, 0]
    for it in ds.iters:
        ax.plot(scan[it]["angles"], scan[it]["cc_ang"], color=colour[it], lw=2.0, marker="o",
                ms=3, label=f"iter {it}")
    ax.axvline(360 / order, color="0.45", lw=1.0, ls="--")
    ax.annotate(f" {360//order}° = C{order}", (360 / order, -0.05), fontsize=8, color="0.35")
    ax.set_xlabel("rotation angle about the best axis (°)")
    ax.set_ylabel("masked self-correlation")
    ax.set_ylim(-0.2, 1.05)
    for it in ds.iters:
        ax.axhline(scan[it]["exact"]["axis0_masked"], color=colour[it], lw=1.0, ls=":")
    ax.annotate("dotted = exact 180° flip about z (same masked score, no interpolation);\n"
                "the curve is about each map's OWN best axis", (5, 1.02), fontsize=7,
                color="0.35", va="top")
    ax.set_title(f"(a) is there a {order}-fold? self-CC vs rotation angle", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[0, 1]
    for it in ds.iters:
        ax.hist(scan[it]["cc_dir"], bins=30, alpha=0.55, color=colour[it], label=f"iter {it}")
        ax.axvline(scan[it]["cc_dir"].max(), color=colour[it], lw=1.6, ls="--")
    ax.set_xlabel(f"self-CC of the {360//order}° rotation, over {args.n_directions} axis directions")
    ax.set_ylabel("number of directions")
    ax.set_title("(b) is the axis unique? (dashed = best)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axes[0, 2]
    for it in ds.iters:
        cc = np.sort(scan[it]["cc_dir"])[::-1]
        ax.plot(np.arange(1, len(cc) + 1), cc, color=colour[it], lw=2.0, label=f"iter {it}")
    ax.set_xscale("log")
    ax.set_xlabel("direction rank")
    ax.set_ylabel("self-CC")
    ax.set_title("(c) contrast between the best axis and the rest", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1, 0]
    styles = ["-", "--", ":", "-."]
    cols = ["#1f6fb4", "#2ecc71", "#e08a1e", "#c0392b"]
    for (name, v), st, cl in zip(curves.items(), styles, cols):
        ax.plot(x, v["corr"], color=cl, ls=st, lw=2.0, marker="o", ms=3,
                label=f"{name} → {v['res']:.1f} Å")
    ax.axhline(0.143, color="0.6", lw=0.8, ls="--"); ax.axhline(0, color="0.4", lw=0.7)
    ax.set_ylim(-0.4, 1.05); ax.set_xlim(0, (n + 0.4) / ds.extent_A)
    ax.set_xlabel("spatial frequency (1/Å)"); ax.set_ylabel("corrected FSC")
    ax.set_title(f"(d) what applying C{order} does to the FSC", fontsize=10)
    ax.grid(alpha=0.2); ax.legend(fontsize=7.5, loc="lower left")

    ax = axes[1, 1]
    ax.plot(rr, frac, color="#8e44ad", lw=2.0, marker="o", ms=3.5)
    ax.axhline(0, color="0.4", lw=0.7)
    ax.set_xlabel("radius from box centre (Å)")
    ax.set_ylabel("RMS(map − symmetrised) / RMS(map)")
    ax.set_title(f"(e) where the map disagrees with C{order} about z", fontsize=10)
    ax.grid(alpha=0.25)

    ax = axes[1, 2]
    mid = ds.box // 2
    im = ax.imshow(resid[mid], cmap="RdBu_r",
                   vmin=-np.abs(resid).max(), vmax=np.abs(resid).max())
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(f) iter {it0} − C{order}_z(iter {it0}), central slice", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(f"Evaluating the C{order} symmetry  ({ds.name}: {ds.box}³ @ "
                 f"{ds.pixelsize:.3g} Å/px)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(args.out, "fig17_symmetry_evaluation.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(args.out, "symmetry_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"fig17 + symmetry_results.json -> {args.out}")


if __name__ == "__main__":
    main()
