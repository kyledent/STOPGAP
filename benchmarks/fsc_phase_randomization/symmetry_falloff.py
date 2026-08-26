#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""symmetry_falloff.py -- WHY does the 2-fold break down with resolution?

fig20 showed the symmetry FSC of iteration 21 falling from ~0.86 at 57 A to ~0.05
by 29 A, and the obvious reading is that the specimen is paracrystalline: positional
disorder accumulates, so the 2-fold correspondence degrades at fine scales.  That
reading needs two things fig20 did not have.

1. A NULL FOR THE SYMMETRY FSC.
   fig20 plotted the FSC between the map and its 180 deg rotated copy, with no
   comparison to any other angle.  But at 57 A a 32^3 box holds only ~4 resolution
   elements, and its low-resolution content is one central blob -- which correlates
   with itself under ANY rotation.  So a high value at low resolution may be
   envelope self-similarity rather than symmetry, and the "band-limited 2-fold"
   would then be an artefact of having no baseline.

   This is the same trap as comparing the phase-randomised null on the raw self-CC
   instead of the excess, one level up: the fix is again to measure the same
   quantity at non-symmetry angles and quote the difference.

   So: symmetry FSC at 180 deg, against symmetry FSC at angles that are not
   symmetry operations, shell by shell.  What matters is the GAP between them.

2. A SHAPE TEST FOR THE FALLOFF.
   If the breakdown really is paracrystalline positional disorder, the 2-fold
   partners are displaced by a random vector and the correlation should decay as a
   Debye-Waller factor,

       FSC_sym(q) = A * exp(-2 pi^2 q^2 sigma^2)

   with a single sigma -- the RMS displacement between a subunit and its 2-fold
   mate.  That is a strong, falsifiable shape, and it also yields a number worth
   having.  If instead the decay is much SHARPER than any single Gaussian, the
   failure is not smooth disorder but something more discrete -- a register that
   slips between states, say, which is what the point-set analysis sees between
   maps.

Also computed: the specimen's own half-map FSC on the same axes, so the symmetry
falloff can be told apart from the map simply running out of signal.

Figure: fig21_symmetry_falloff.png

Usage:
    python3 symmetry_falloff.py --maps <dir> --out <figdir>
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
from scipy.optimize import curve_fit

import fsc_core as fc
import study_config as scfg
import symmetry_score as ss

warnings.filterwarnings("ignore", category=RuntimeWarning)

NON_SYM_ANGLES = [40.0, 70.0, 100.0, 130.0, 230.0, 260.0, 290.0, 320.0]


def rotated_fsc(vol, axis, angle, centre, mask, interp_order=3, n_shells=None):
    """FSC between a map and its copy rotated by `angle` about `axis`."""
    R = ss.rotation(axis, angle)
    rot = ss.rotate_volume(vol, R, centre, interp_order)
    return np.asarray(fc.plain_fsc(vol, rot, mask, n_shells=n_shells))


def debye_waller(q, A, sigma):
    return A * np.exp(-2.0 * np.pi ** 2 * q ** 2 * sigma ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--repeat-A", type=float, default=33.8)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    px, box = ds.pixelsize, ds.box
    mask = ds.mask()
    z = ss.AXES["z"]

    V = {k: ss.protein_positive(v)[0] for k, v in maps.items()}
    n_sh = box // 2
    shells = np.arange(1, n_sh)
    res_A = np.array([fc.shell_to_angstrom(s, box, px) for s in shells])
    q = 1.0 / res_A

    out = {}
    for key in [(21, "avg"), (31, "avg"), (21, "A"), (21, "B")]:
        if key not in V:
            continue
        v = V[key]
        sym = rotated_fsc(v, z, 180.0, None, mask, n_shells=n_sh)[1:]
        base = np.array([rotated_fsc(v, z, a, None, mask, n_shells=n_sh)[1:]
                         for a in NON_SYM_ANGLES])
        out[key] = {"sym": sym, "base_mean": base.mean(0), "base_sd": base.std(0),
                    "base_max": base.max(0), "gap": sym - base.mean(0)}
        print(f"{key}: sym {sym[0]:.2f}->{sym[-1]:.2f}   "
              f"non-sym baseline {base.mean(0)[0]:.2f}->{base.mean(0)[-1]:.2f}")

    # the specimen's own half-map FSC, for scale
    own = None
    if (21, "A") in V and (21, "B") in V:
        own = np.asarray(fc.plain_fsc(V[(21, "A")], V[(21, "B")], mask,
                                      n_shells=n_sh))[1:]

    # ---- Debye-Waller fit to the GAP (symmetry above the baseline) ---------- #
    g = out[(21, "avg")]["gap"]
    ok = np.isfinite(g) & (q < 0.07)
    fit, sigma_fit, fit_ok = None, float("nan"), False
    try:
        p0 = [max(g[ok][0], 0.1), 6.0]
        popt, _ = curve_fit(debye_waller, q[ok], g[ok], p0=p0, maxfev=20000)
        fit, sigma_fit, fit_ok = popt, abs(popt[1]), True
        resid = g[ok] - debye_waller(q[ok], *popt)
        rms = float(np.sqrt(np.mean(resid ** 2)))
        print(f"Debye-Waller fit to the gap: A={popt[0]:.3f} sigma={abs(popt[1]):.1f} A, "
              f"residual RMS {rms:.3f}")
    except Exception as e:                                    # pragma: no cover
        rms = float("nan")
        print("Debye-Waller fit failed:", e)

    # two-point sigma estimates: if a single sigma fits, these agree
    def sigma_from(qi, fi, A=1.0):
        if not (0 < fi < A):
            return float("nan")
        return float(np.sqrt(-np.log(fi / A) / (2 * np.pi ** 2 * qi ** 2)))
    s_lo = sigma_from(q[2], out[(21, "avg")]["sym"][2])
    s_hi = sigma_from(q[7], max(out[(21, "avg")]["sym"][7], 1e-3))
    print(f"single-sigma check on the raw symmetry FSC: "
          f"{res_A[2]:.0f} A -> {s_lo:.1f} A ; {res_A[7]:.0f} A -> {s_hi:.1f} A")

    # ------------------------------ figure ---------------------------------- #
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    d = out[(21, "avg")]
    ax.plot(q, d["sym"], color="navy", lw=2.4, marker="o", ms=3,
            label="180$^\\circ$ about z (the symmetry)")
    ax.plot(q, d["base_mean"], color="darkorange", lw=2.0, ls="--",
            label="non-symmetry angles, mean")
    ax.fill_between(q, d["base_mean"] - d["base_sd"], d["base_mean"] + d["base_sd"],
                    color="darkorange", alpha=0.25, label="$\\pm1\\sigma$ over 8 angles")
    if own is not None:
        ax.plot(q, own, color="grey", lw=1.6, ls=":",
                label="the map's own half-map FSC")
    ax.axvline(1.0 / args.repeat_A, color="seagreen", ls="--", lw=1.4,
               label=f"lattice repeat {args.repeat_A:.0f} $\\AA$")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("spatial frequency (1/$\\AA$)")
    ax.set_ylabel("FSC(map, rotated map)")
    ax.set_title("A  Symmetry FSC against its OWN null\n"
                 "what matters is the GAP, not the height", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for key, c, lab in [((21, "avg"), "navy", "iter 21"),
                        ((21, "A"), "tab:blue", "half A"),
                        ((21, "B"), "tab:orange", "half B"),
                        ((31, "avg"), "firebrick", "iter 31 (C2 applied)")]:
        if key in out:
            ax.plot(q, out[key]["gap"], color=c, lw=2.0, marker="o", ms=2.5, label=lab)
    ax.axhline(0, color="k", lw=1.0)
    ax.axvline(1.0 / args.repeat_A, color="seagreen", ls="--", lw=1.4)
    ax.set_xlabel("spatial frequency (1/$\\AA$)")
    ax.set_ylabel("symmetry FSC $-$ non-symmetry baseline")
    ax.set_title("B  The gap: symmetry above what ANY\nrotation gives", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(q, g, color="navy", lw=2.2, marker="o", ms=3, label="observed gap")
    if fit_ok:
        qq = np.linspace(q.min(), 0.07, 200)
        ax.plot(qq, debye_waller(qq, *fit), color="crimson", lw=2.0, ls="--",
                label=f"Debye-Waller fit, $\\sigma$ = {sigma_fit:.1f} $\\AA$")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(1.0 / args.repeat_A, color="seagreen", ls="--", lw=1.4)
    ax.set_xlabel("spatial frequency (1/$\\AA$)")
    ax.set_ylabel("gap")
    ax.set_title("C  Is the falloff smooth positional disorder?\n"
                 "Debye-Waller = one $\\sigma$ fits everywhere", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.set_axis_off()
    peak = float(np.nanmax(g))
    i_peak = int(np.nanargmax(g))
    # where the gap falls to half its peak, and where it reaches zero
    half = np.nan
    zero = np.nan
    for i in range(i_peak, len(g)):
        if np.isfinite(g[i]) and g[i] < 0.5 * peak and np.isnan(half):
            half = res_A[i]
        if np.isfinite(g[i]) and g[i] <= 0 and np.isnan(zero):
            zero = res_A[i]
            break
    lines = [
        "D  What the null changes", "",
        f"  box {box}$^3$ at {px:.3g} A/px, standard mask", "",
        f"  {'resolution':>12}{'sym FSC':>10}{'non-sym':>10}{'gap':>9}",
    ]
    for i in range(0, min(len(q), 12)):
        lines.append(f"  {res_A[i]:>10.0f} A{d['sym'][i]:>10.2f}"
                     f"{d['base_mean'][i]:>10.2f}{g[i]:>9.2f}")
    lines += ["",
              f"  gap peaks at {peak:.2f} ({res_A[i_peak]:.0f} A)",
              f"  falls to half by {half:.0f} A" if np.isfinite(half) else
              "  never falls to half inside the band",
              f"  reaches zero by {zero:.0f} A" if np.isfinite(zero) else
              "  stays positive across the band",
              f"  lattice repeat {args.repeat_A:.0f} A", ""]
    if fit_ok:
        lines += [f"  Debye-Waller fit: sigma = {sigma_fit:.1f} A, residual RMS {rms:.3f}",
                  f"  single-sigma check on the raw curve:",
                  f"      at {res_A[2]:.0f} A -> {s_lo:.1f} A",
                  f"      at {res_A[7]:.0f} A -> {s_hi:.1f} A",
                  "      (a real Debye-Waller gives the SAME sigma at both)", ""]
    lines += [
        "  Reading: a high symmetry FSC at low resolution is NOT",
        "  by itself evidence -- a 32^3 box at 57 A holds ~4",
        "  resolution elements and its content is one blob, which",
        "  correlates with itself under any rotation. Only the gap",
        "  over the non-symmetry angles is symmetry.",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace",
            fontsize=8.3, transform=ax.transAxes)

    fig.suptitle("Why the 2-fold breaks down: symmetry FSC against its own null, and "
                 "the shape of the falloff", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(args.out, "fig21_symmetry_falloff.png")
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)

    rep = {
        "resolution_A": res_A.tolist(), "q": q.tolist(),
        "curves": {str(k): {kk: np.asarray(vv).tolist() for kk, vv in v.items()}
                   for k, v in out.items()},
        "own_halfmap_fsc": own.tolist() if own is not None else None,
        "gap_peak": peak, "gap_peak_res_A": float(res_A[i_peak]),
        "gap_half_res_A": float(half), "gap_zero_res_A": float(zero),
        "debye_waller": {"fitted": bool(fit_ok),
                         "sigma_A": float(sigma_fit) if fit_ok else None,
                         "amplitude": float(fit[0]) if fit_ok else None,
                         "residual_rms": float(rms)},
        "single_sigma_check_A": {"low_res": s_lo, "high_res": s_hi},
        "non_symmetry_angles_deg": NON_SYM_ANGLES,
        "note": ("the gap, not the height, is the symmetry; a high symmetry FSC at "
                 "low resolution can be envelope self-similarity"),
    }
    rp = os.path.join(args.out, "symmetry_falloff_results.json")
    with open(rp, "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print("wrote", rp)


if __name__ == "__main__":
    main()
