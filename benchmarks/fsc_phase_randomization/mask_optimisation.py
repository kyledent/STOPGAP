#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Choose the FSC mask by measurement rather than by habit.

A tighter mask always makes the FSC look better, so "best resolution" is not a criterion — it
is the failure mode. This sweeps mask radius × taper and scores each mask on three things that
can actually be checked:

1. **Containment** — does the mask enclose the particle? Measured from the radial signal
   profile of the half-maps (signal = variance of the mean map minus the variance of the
   difference map, which is an unbiased noise estimate). A mask tighter than the radius
   enclosing ~95 % of the signal is cutting the specimen.
2. **Validity of the correction** — the per-shell denominator ``1 - rFSC`` above the cutoff. A
   sharp or tight mask has a wide Fourier kernel, keeps ``rFSC`` high, and makes
   ``(FSC-rFSC)/(1-rFSC)`` a noise amplifier. Below ~0.15 the corrected values in those shells
   are not measurements.
3. **Seed stability** — the reported resolution must not move when only the RNG changes. A
   mask whose answer depends on the seed is not measuring anything.

The recommendation is the **tightest mask that satisfies all three** — tightest because it
admits the least solvent noise.

WARNING: a mask does not just improve an estimate, it **defines what is being measured**. For a
lattice or any extended specimen a tighter mask legitimately reports a *different* (usually
better) resolution because it asks about a smaller region. So "which mask is optimal" only has
an answer once you say what you want the resolution *of* — set that with ``--target-radius``.
The default target is the edge of the coherent region, measured from the radial profile.

Figure:
  fig15_mask_optimisation.png   containment, resolution/validity vs radius, the (r, σ) grids,
                                and the resulting recommendation

Usage:
    python3 mask_optimisation.py [--maps <dir>] [--out <figdir>] [--repeats 20]
        [--radius-factors 0.6,0.8,1.0,1.25,1.5,1.75,2.0,2.5] [--sigma-factors 0,0.5,1,2,3]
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

import fsc_core as fc
import study_config as scfg

warnings.filterwarnings("ignore", category=RuntimeWarning)

CUTOFF = 6                   # recommended phase-randomisation cutoff, in Fourier px
DENOM_MIN = 0.15             # correction is a >6x noise amplifier below this
SEED_TOL = 0.05              # 5 % spread of the reported resolution across RNG seeds
CONTAINMENT = 0.95           # fraction of radial signal enclosed (reported, not a criterion)
EDGE_FRACTION = 0.5          # "edge of the coherent region": signal at half its plateau


def radial_signal_profile(ds, a, b, bin_A=None):
    """Signal and noise variance vs radius from the box centre, in Å.

    With independent half-maps ``A = S + n1``, ``B = S + n2``: the mean carries the signal plus
    half the noise, and the difference carries only noise. Per radial shell this gives an
    unbiased split without needing a mask or a threshold.
    """
    mean = 0.5 * (a + b)
    diff = 0.5 * (a - b)
    d = fc.distance_array(a.shape) * ds.pixelsize
    # bin in ÅNGSTRÖM and stop at half the box extent: beyond that only the box corners
    # contribute, which mixes directions and is not a radial measurement
    bin_A = bin_A or ds.native_pixelsize / 2
    edges = np.arange(0, 0.5 * ds.extent_A + bin_A, bin_A)
    r, sig, noi = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (d >= lo) & (d < hi)
        if not sel.any():
            continue
        r.append(0.5 * (lo + hi))
        v_mean = float(mean[sel].var())
        v_diff = float(diff[sel].var())
        sig.append(max(v_mean - v_diff, 0.0))     # noise in the mean == var(diff)
        noi.append(v_diff)
    r, sig, noi = np.array(r), np.array(sig), np.array(noi)
    # signal power enclosed within radius r (shell volume weighting ~ r^2)
    w = sig * r ** 2
    enclosed = np.cumsum(w) / max(np.sum(w), 1e-30)
    return {"radius_A": r, "signal_var": sig, "noise_var": noi, "enclosed": enclosed}


def containment_radius(prof, frac):
    i = int(np.searchsorted(prof["enclosed"], frac))
    i = min(i, len(prof["radius_A"]) - 1)
    return float(prof["radius_A"][i])


def _smooth(y, w=3):
    k = np.ones(w) / w
    return np.convolve(y, k, mode="same")


def signal_edge_radius(prof, frac=EDGE_FRACTION):
    """Radius where the radial signal has fallen to ``frac`` of its plateau value.

    The plateau is the median of the profile's top quartile, robust to the lattice-period
    oscillation superimposed on it. This is the outer edge of the region that reproduces
    between half-maps — the natural mask target if you want "everything the data determines".
    """
    r, y = prof["radius_A"], _smooth(prof["signal_var"])
    plateau = float(np.median(y[y >= np.quantile(y, 0.75)]))
    peak = int(np.argmax(y))
    below = np.flatnonzero(y[peak:] < frac * plateau)
    return float(r[peak + below[0]]) if below.size else None


def snr_unity_radius(prof):
    """Outer limit of reproducible density: where the radial signal/noise drops below 1.

    Searched **outward from the profile's peak** — the innermost bins hold a handful of voxels
    and their S/N is meaningless, so searching from r = 0 would return the first bin.
    """
    snr = prof["signal_var"] / np.maximum(prof["noise_var"], 1e-30)
    peak = int(np.argmax(_smooth(prof["signal_var"])))
    below = np.flatnonzero(snr[peak:] < 1.0)
    return float(prof["radius_A"][peak + below[0]]) if below.size else None


def evaluate(ds, a, b, radius_A, sigma_A, repeats, cutoff, seeds=(1, 2, 3)):
    m = ds.mask(radius_A=radius_A, sigma_A=sigma_A)
    n = ds.signal_max_shell
    res, denoms, curves = [], [], []
    for sd in seeds:
        r = fc.fsc_phase_randomized(a, b, m, cutoff, repeats, "fixed", seed=sd)
        curves.append(r["corr_fsc"][:n])
        denoms.append(r["denom"][:n])
        res.append(fc.resolution_report(curves[-1], ds.box, ds.pixelsize)["res_first"])
    res = np.array(res, dtype=float)
    denom = np.mean(denoms, axis=0)
    spread = float((np.nanmax(res) - np.nanmin(res)) / np.nanmedian(res))
    return {"radius_A": radius_A, "sigma_A": sigma_A,
            "res_0p143": float(np.nanmedian(res)),
            "res_spread_over_seeds": spread,
            "min_denom_above_cutoff": float(np.min(denom[cutoff:])),
            "n_unstable_shells": int(np.sum(denom[cutoff:] < DENOM_MIN)),
            "mask_kernel_10pct_shells": float(fc.mask_footprint_shells(m, 0.10)),
            "corr_fsc": curves[0].tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--cutoff", type=int, default=CUTOFF)
    ap.add_argument("--label", default="native")
    ap.add_argument("--radius-factors", default="0.6,0.8,1.0,1.25,1.5,1.75,2.0,2.5")
    ap.add_argument("--sigma-factors", default="0,0.5,1,2,3")
    ap.add_argument("--target-radius", type=float, default=None,
                    help="A; the region you want the resolution OF (default: the signal edge)")
    ap.add_argument("--seeds", type=int, default=3, help="RNG seeds for the stability test")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    it = ds.iters[-1]
    a, b = maps[(it, "A")], maps[(it, "B")]

    unit_r = ds.mask_radius_A                     # the study's reference radius, in Å
    unit_s = ds.mask_sigma_A / 2.0                # 1 native px of taper, in Å
    radii = [unit_r * f for f in (float(v) for v in args.radius_factors.split(","))]
    sigmas = [unit_s * f for f in (float(v) for v in args.sigma_factors.split(","))]

    prof = radial_signal_profile(ds, a, b)
    r95 = containment_radius(prof, CONTAINMENT)
    r99 = containment_radius(prof, 0.99)
    r_edge = signal_edge_radius(prof)
    r_snr1 = snr_unity_radius(prof)
    r_min_allowed = args.target_radius if args.target_radius else (r_edge or r95)
    print(f"  radial signal: edge (half-plateau) {r_edge}, S/N=1 at {r_snr1}, "
          f"95 % enclosed by {r95:.1f} A")
    print(f"  -> target radius (criterion 1): {r_min_allowed:.1f} A"
          + ("  [user-set]" if args.target_radius else "  [= signal edge]"))

    grid = []
    for s_A in sigmas:
        for r_A in radii:
            grid.append(evaluate(ds, a, b, r_A, s_A, args.repeats, args.cutoff,
                                 seeds=tuple(range(1, args.seeds + 1))))
        print(f"  sigma {s_A:5.1f} Å done")

    ref = max((g for g in grid if abs(g["sigma_A"] - sigmas[-1]) < 1e-9),
              key=lambda g: g["radius_A"])
    for g in grid:
        # 1 % tolerance: a grid radius of 42.96 Å must not fail a target of 43 Å
        g["contains_target"] = bool(g["radius_A"] >= 0.99 * r_min_allowed)
        g["correction_valid"] = bool(g["min_denom_above_cutoff"] >= DENOM_MIN)
        g["seed_stable"] = bool(g["res_spread_over_seeds"] <= SEED_TOL)
        g["passes"] = bool(g["contains_target"] and g["correction_valid"] and g["seed_stable"])

    ok = [g for g in grid if g["passes"]]
    # tightest admissible radius; among equals, the one whose correction is most valid
    best = min(ok, key=lambda g: (g["radius_A"], -g["min_denom_above_cutoff"])) if ok else None

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    cmap = plt.get_cmap("viridis")

    ax = axes[0, 0]
    ax.plot(prof["radius_A"], prof["signal_var"] / prof["signal_var"].max(), color="#1f6fb4",
            lw=2.0, label="signal variance (normalised)")
    ax.plot(prof["radius_A"], prof["noise_var"] / prof["signal_var"].max(), color="#c0392b",
            lw=1.4, ls="--", label="noise variance (from the half-map difference)")
    ax.plot(prof["radius_A"], prof["enclosed"], color="k", lw=1.6, alpha=0.7,
            label="cumulative enclosed signal power")
    marks = [(r_edge, "signal edge", "#2ecc71"), (r_snr1, "S/N = 1", "#8e44ad"),
             (r95, "95 % enclosed", "0.45")]
    for v, lab, col in marks:
        if v is None:
            continue
        ax.axvline(v, color=col, lw=1.2, ls=":")
        ax.annotate(f"{lab}\n{v:.0f} Å", (v, 0.62), rotation=90, fontsize=7, color=col,
                    ha="right", va="center")
    ax.set_xlabel("radius from box centre (Å)")
    ax.set_ylabel("normalised variance / cumulative fraction")
    ax.set_title("(a) where the reproducible density actually is", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="center right")

    ax = axes[0, 1]
    for i, s_A in enumerate(sigmas):
        sel = [g for g in grid if abs(g["sigma_A"] - s_A) < 1e-9]
        ax.plot([g["radius_A"] for g in sel], [g["res_0p143"] for g in sel],
                color=cmap(i / max(1, len(sigmas) - 1)), lw=1.8, marker="o", ms=4,
                label=f"σ = {s_A:.1f} Å")
    ax.axvline(r_min_allowed, color="#2ecc71", lw=1.2, ls=":")
    ax.set_xlabel("mask radius (Å)"); ax.set_ylabel("reported 0.143 resolution (Å)")
    ax.set_title("(b) resolution vs mask — tighter always looks better\n"
                 "(which is why this cannot be the criterion)", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

    ax = axes[0, 2]
    for i, s_A in enumerate(sigmas):
        sel = [g for g in grid if abs(g["sigma_A"] - s_A) < 1e-9]
        ax.plot([g["radius_A"] for g in sel], [g["min_denom_above_cutoff"] for g in sel],
                color=cmap(i / max(1, len(sigmas) - 1)), lw=1.8, marker="o", ms=4,
                label=f"σ = {s_A:.1f} Å")
    ax.axhline(DENOM_MIN, color="#c0392b", lw=1.2, ls="--")
    ax.annotate(f"correction unusable below {DENOM_MIN}", (radii[0], DENOM_MIN),
                xytext=(2, -12), textcoords="offset points", fontsize=7.5, color="#c0392b")
    ax.set_xlabel("mask radius (Å)"); ax.set_ylabel("min (1 − rFSC) above the cutoff")
    ax.set_title("(c) validity of the correction", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=7.5)

    res_grid = np.array([[next(g["res_0p143"] for g in grid
                               if abs(g["sigma_A"] - s) < 1e-9 and abs(g["radius_A"] - r) < 1e-9)
                          for r in radii] for s in sigmas])
    den_grid = np.array([[next(g["min_denom_above_cutoff"] for g in grid
                               if abs(g["sigma_A"] - s) < 1e-9 and abs(g["radius_A"] - r) < 1e-9)
                          for r in radii] for s in sigmas])
    pass_grid = np.array([[next(g["passes"] for g in grid
                                if abs(g["sigma_A"] - s) < 1e-9 and abs(g["radius_A"] - r) < 1e-9)
                           for r in radii] for s in sigmas])

    for ax, data, title, cm in ((axes[1, 0], res_grid, "(d) reported resolution (Å)\n"
                                 "grey = corrected FSC never crosses 0.143 (mask-inflated)",
                                 "viridis_r"),
                                (axes[1, 1], den_grid, "(e) min (1 − rFSC) above cutoff",
                                 "magma")):
        cmap_obj = plt.get_cmap(cm).copy()
        cmap_obj.set_bad("0.82")
        im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap_obj, aspect="auto", origin="lower")
        ax.set_xticks(range(len(radii)))
        ax.set_xticklabels([f"{r:.0f}" for r in radii], fontsize=8)
        ax.set_yticks(range(len(sigmas)))
        ax.set_yticklabels([f"{s:.1f}" for s in sigmas], fontsize=8)
        ax.set_xlabel("mask radius (Å)"); ax.set_ylabel("taper σ (Å)")
        ax.set_title(title, fontsize=10)
        for i in range(len(sigmas)):
            for j in range(len(radii)):
                v = data[i, j]
                txt = ("n/a" if not np.isfinite(v)
                       else (f"{v:.2f}" if data is den_grid else f"{v:.1f}"))
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color=("0.3" if not np.isfinite(v) else
                               ("white" if v < np.nanmean(data) else "black")))
        for i in range(len(sigmas)):
            for j in range(len(radii)):
                if pass_grid[i, j]:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                               edgecolor="#2ecc71", lw=2.2))
        fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 2]
    ax.axis("off")
    lines = ["radial structure of the map", "",
             "  signal edge (half of plateau)    : "
             + (f"{r_edge:.0f} A" if r_edge else "not reached in the box"),
             "  S/N = 1 at                       : "
             + (f"{r_snr1:.0f} A" if r_snr1 else "beyond the box"),
             f"  95 % of the radial signal within : {r95:.0f} A", "",
             "criteria (all must hold)", ""]
    lines += [f"  1. encloses the target:    radius >= {r_min_allowed:.0f} A"
              + ("  [user-set]" if args.target_radius else "  [= signal edge]"),
              f"  2. correction is valid:    min(1 - rFSC) >= {DENOM_MIN}",
              f"  3. seed-stable:            resolution spread <= {SEED_TOL:.0%} "
              f"over {args.seeds} seeds", ""]
    if best:
        lines += ["RECOMMENDED (tightest mask passing all three):", "",
                  f"    radius {best['radius_A']:.1f} Å,  taper σ {best['sigma_A']:.1f} Å",
                  f"    = {best['radius_A']/ds.pixelsize:.2f} px, "
                  f"σ {best['sigma_A']/ds.pixelsize:.2f} px  at this sampling", "",
                  f"    resolution         {best['res_0p143']:.1f} Å",
                  f"    min (1 - rFSC)     {best['min_denom_above_cutoff']:.2f}",
                  f"    unstable shells    {best['n_unstable_shells']}",
                  f"    seed spread        {best['res_spread_over_seeds']:.1%}"]
    else:
        lines += ["NO mask in the sweep passes all three criteria.",
                  "Widen the sweep, or relax the cutoff (see fig08)."]
    lines += ["", "NB a tighter mask reports a different, usually better, resolution",
              "because it asks about a smaller region - set --target-radius to say",
              "what you want the resolution OF.", "",
              "green outline in (d)/(e) = passes all three",
              f"cutoff {args.cutoff} ({ds.res_of_shell(args.cutoff):.1f} Å), "
              f"{args.repeats} randomisations, iteration {it}"]
    ax.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", fontsize=8.5,
            family="monospace", transform=ax.transAxes)

    fig.suptitle(f"Choosing the FSC mask by measurement  ({ds.name}: {ds.box}³ @ "
                 f"{ds.pixelsize:.3g} Å/px)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(args.out, "fig15_mask_optimisation.png"), dpi=150)
    plt.close(fig)

    out = {"dataset": ds.describe(), "iteration": it, "cutoff": args.cutoff,
           "cutoff_A": ds.res_of_shell(args.cutoff), "repeats": args.repeats,
           "criteria": {"containment_fraction": CONTAINMENT, "r95_A": r95, "r99_A": r99,
                        "signal_edge_A": r_edge, "snr_unity_A": r_snr1,
                        "target_radius_A": r_min_allowed,
                        "target_is_user_set": bool(args.target_radius),
                        "min_denominator": DENOM_MIN, "seed_tol": SEED_TOL},
           "radial_profile": {k: v.tolist() for k, v in prof.items()},
           "reference_mask": {k: ref[k] for k in ("radius_A", "sigma_A", "res_0p143")},
           "recommended": ({k: best[k] for k in
                            ("radius_A", "sigma_A", "res_0p143", "min_denom_above_cutoff",
                             "n_unstable_shells", "res_spread_over_seeds")} if best else None),
           "grid": [{k: v for k, v in g.items() if k != "corr_fsc"} for g in grid]}
    with open(os.path.join(args.out, "mask_optimisation_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    if best:
        print(f"  recommended: r = {best['radius_A']:.1f} Å, σ = {best['sigma_A']:.1f} Å "
              f"→ {best['res_0p143']:.1f} Å, min(1−rFSC) {best['min_denom_above_cutoff']:.2f}")
    print(f"fig15 + mask_optimisation_results.json -> {args.out}")


if __name__ == "__main__":
    main()
