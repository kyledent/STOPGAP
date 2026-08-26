#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Publication figures for the STOPGAP FSC study (any sampling).

  fig10_recipe.png              recommended settings vs the STOPGAP defaults, with the
                                radial power spectrum underneath showing WHY cutoff 6
  fig11_fsc_publication.{png,pdf,svg}
                                clean gold-standard FSC with the 0.5 / 0.3 / 0.143 criteria
  fig11b_fsc_publication_bare.{png,pdf,svg}
                                the same without the baked-in caption, for a manuscript
  fig12_fsc_with_randomisation.{png,pdf,svg}
                                as fig11 but with the full diagnostic set of traces:
                                corrected, masked-uncorrected, unmasked, and the
                                phase-randomised (rFSC) curve the correction divides by
  fig12b_fsc_with_randomisation_bare.{png,pdf,svg}
                                the same without the baked-in caption

Recommended recipe (see ../FINDINGS.md): mask ``sg_sphere`` r = 42.96 Å, σ = 14.32 Å,
``fourier_cutoff = 6``, ``n_repeats >= 20``, no zero-padding, patched ``R >= cutoff`` boundary.

Usage:
    python3 publication_figures.py [--maps <dir>] [--out <figdir>] [--repeats 40] [--label native]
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
from matplotlib.lines import Line2D

import fsc_core as fc
import study_config as scfg
from paracrystal_power import shell_profiles

warnings.filterwarnings("ignore", category=RuntimeWarning)

DEFAULT_CUTOFF = 5          # STOPGAP default — boundary inside the specimen's power trough
RECOMMENDED_CUTOFF = 6      # first corrected shell = the 33 A lattice shell
THRESHOLDS = (0.5, 0.3, 0.143)
ITER_PALETTE = ("#1f6fb4", "#c0392b", "#2ecc71", "#e08a1e", "#6a51a3")


def iter_colour(ds, it):
    """Stable colour per iteration, by position — iteration numbers are data, not constants."""
    return ITER_PALETTE[list(ds.iters).index(it) % len(ITER_PALETTE)]
SPACING = 33.0


def freq(ds, n=None):
    """Spatial frequency (1/A) at the outer edge of each 1-px shell."""
    n = ds.signal_max_shell if n is None else n
    return np.arange(1, n + 1) / ds.extent_A


def resolution_axis(ax, labels=(200, 100, 50, 33, 25, 20, 16)):
    top = ax.secondary_xaxis("top", functions=(lambda f: f, lambda f: f))
    top.set_xticks([1.0 / r for r in labels])
    top.set_xticklabels([str(r) for r in labels])
    top.set_xlabel("resolution (Å)", labelpad=6)
    return top


def crossings(curve, ds, thresholds=THRESHOLDS):
    """Interpolated first crossing of each threshold -> (shell, resolution in Å)."""
    out = {}
    for t in thresholds:
        shell = fc.first_crossing(curve, t, start_shell=2)
        out[t] = (shell, ds.res_of_shell(shell) if np.isfinite(shell) else np.nan)
    return out


def run(ds, maps, it, cutoff, boundary, repeats, seed=1):
    """FSC for one iteration, truncated to the measured band."""
    n = ds.signal_max_shell
    r = fc.fsc_phase_randomized(maps[(it, "A")], maps[(it, "B")], ds.mask(),
                                cutoff, repeats, boundary, seed=seed)
    return {k: (v[:n] if isinstance(v, np.ndarray) and v.ndim == 1 else v)
            for k, v in r.items()}


# ---------------------------------------------------------------------------------
# fig10 — the recipe
# ---------------------------------------------------------------------------------

def fig_recipe(ds, maps, repeats, outdir, results):
    x = freq(ds)
    n = ds.signal_max_shell
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0),
                             gridspec_kw={"height_ratios": [1.25, 1.0]})
    for col, it in enumerate(ds.iters):
        default = run(ds, maps, it, DEFAULT_CUTOFF, "stock", repeats)
        recomm = run(ds, maps, it, RECOMMENDED_CUTOFF, "fixed", repeats)
        rd = fc.resolution_report(default["corr_fsc"], ds.box, ds.pixelsize)
        rr = fc.resolution_report(recomm["corr_fsc"], ds.box, ds.pixelsize)

        ax = axes[0, col]
        ax.plot(x, default["corr_fsc"], color="#c0392b", lw=1.8, marker="o", ms=4,
                label=f"STOPGAP defaults: cutoff {DEFAULT_CUTOFF}, $R>c$  →  "
                      f"{rd['res_first']:.1f} Å")
        ax.plot(x, recomm["corr_fsc"], color="#1f6fb4", lw=2.2, marker="s", ms=4,
                label=f"recommended: cutoff {RECOMMENDED_CUTOFF}, $R\\geq c$  →  "
                      f"{rr['res_first']:.1f} Å")
        for t in THRESHOLDS:
            ax.axhline(t, color="0.65", lw=0.8, ls="--", zorder=0)
        ax.axhline(0, color="0.3", lw=0.6, zorder=0)
        ax.set_yticks([-0.4, -0.2, 0, 0.143, 0.3, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["-0.4", "-0.2", "0", "0.143", "0.3", "0.5", "0.75", "1.0"])
        ax.set_ylim(-0.45, 1.05)
        ax.set_xlim(0, (n + 0.4) / ds.extent_A)
        ax.set_ylabel("corrected FSC" if col == 0 else "")
        ax.set_xlabel("spatial frequency (1/Å)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
        ax.set_title(f"iteration {it}", fontsize=11, pad=26)
        resolution_axis(ax)

        ax = axes[1, col]
        prof = shell_profiles(ds, maps[(it, "A")], maps[(it, "B")], ds.mask())
        ax.semilogy(prof["freq"][:n], prof["P"][:n], color=iter_colour(ds, it), lw=1.8,
                    marker="o", ms=4)
        for c, col_, lbl in (
                (DEFAULT_CUTOFF, "#c0392b",
                 f"default cutoff {DEFAULT_CUTOFF} = {ds.res_of_shell(DEFAULT_CUTOFF):.1f} Å"
                 "\n(in the power trough)"),
                (RECOMMENDED_CUTOFF, "#1f6fb4",
                 f"cutoff {RECOMMENDED_CUTOFF} = {ds.res_of_shell(RECOMMENDED_CUTOFF):.1f} Å"
                 "\n(first corrected shell\n= the 33 Å lattice shell)")):
            ax.axvline(c / ds.extent_A, color=col_, lw=1.4, ls="--")
            ax.annotate(lbl, (c / ds.extent_A, ax.get_ylim()[0]),
                        xytext=(5 if c > 5 else -5, 8), textcoords="offset points",
                        fontsize=7.5, color=col_, ha="left" if c > 5 else "right",
                        va="bottom")
        ax.set_xlim(0, (n + 0.4) / ds.extent_A)
        ax.set_xlabel("spatial frequency (1/Å)")
        ax.set_ylabel("radial power ⟨|F|²⟩" if col == 0 else "")
        ax.grid(alpha=0.2)
        ax.set_title(f"where the signal is — {SPACING:.0f} Å paracrystalline lattice",
                     fontsize=9.5)

        results.setdefault("recipe", {})[str(it)] = {
            "default": {"cutoff": DEFAULT_CUTOFF, "boundary": "stock",
                        "cutoff_A": ds.res_of_shell(DEFAULT_CUTOFF),
                        "res_first_0p143": float(rd["res_first"])},
            "recommended": {"cutoff": RECOMMENDED_CUTOFF, "boundary": "fixed",
                            "cutoff_A": ds.res_of_shell(RECOMMENDED_CUTOFF),
                            "res_first_0p143": float(rr["res_first"]),
                            "crossings": {str(t): v[1] for t, v in
                                          crossings(recomm["corr_fsc"], ds).items()}},
        }

    fig.suptitle("The recommended FSC recipe vs the STOPGAP defaults — "
                 f"{ds.describe().split(';')[0]}, {repeats} randomisations, no padding",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(outdir, "fig10_recipe.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------
# fig11 / fig12 — publication FSC, without and with the randomisation traces
# ---------------------------------------------------------------------------------

PUB_RC = {
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}


def fig_publication(ds, maps, repeats, outdir, results, caption=True,
                    stem="fig11_fsc_publication", show_randomisation=False):
    x = freq(ds)
    n = ds.signal_max_shell
    plt.rcParams.update(PUB_RC)
    # geometry in INCHES so the caption block and the top resolution axis always fit,
    # whatever the panel height
    cap_in = (1.25 if show_randomisation else 1.05) if caption else 0.0
    axes_in = 3.1 + (0.9 if show_randomisation else 0.0)
    top_in, bot_in = 0.52, 0.55
    height = axes_in + cap_in + top_in + bot_in
    fig, ax = plt.subplots(figsize=(6.4, height))
    bottom = (cap_in + bot_in) / height
    fig.subplots_adjust(left=0.115, right=0.975, top=1 - top_in / height, bottom=bottom)
    table = {}
    for it in ds.iters:
        r = run(ds, maps, it, RECOMMENDED_CUTOFF, "fixed", repeats)
        cr = crossings(r["corr_fsc"], ds)
        table[it] = {"crossings_A": {str(t): (None if not np.isfinite(v[1]) else float(v[1]))
                                     for t, v in cr.items()},
                     "corr_fsc": r["corr_fsc"].tolist(),
                     "fsc_masked": r["fsc"].tolist(),
                     "mean_rfsc": r["mean_rfsc"].tolist()}
        c = iter_colour(ds, it)
        ax.plot(x, r["fsc"], color=c, lw=0.9, ls=":", alpha=0.8, zorder=2)
        if show_randomisation:
            unmasked = fc.plain_fsc(maps[(it, "A")], maps[(it, "B")],
                                    np.ones((ds.box,) * 3))[:n]
            # skip the DC shell: unmasked, mean-zero maps give a meaningless +/-1 there
            ax.plot(x[1:], unmasked[1:], color=c, lw=0.9, ls=(0, (6, 2, 1, 2, 1, 2)),
                    alpha=0.5, zorder=1)
            ax.plot(x, r["mean_rfsc"], color=c, lw=1.3, ls="--", alpha=0.9, zorder=2)
            table[it]["fsc_unmasked"] = unmasked.tolist()
        ax.plot(x, r["corr_fsc"], color=c, lw=2.0, marker="o", ms=4.2, mfc="white",
                mew=1.4, zorder=3, label=f"iteration {it}")
        for t in THRESHOLDS:
            shell, res = cr[t]
            if not np.isfinite(shell):
                continue
            fx = shell / ds.extent_A
            ax.plot([fx, fx], [-0.22, t], color=c, lw=0.7, alpha=0.45, zorder=1)
            ax.plot([fx], [t], marker="o", ms=4.5, color=c, zorder=4)

    if show_randomisation:
        ax.axvline(RECOMMENDED_CUTOFF / ds.extent_A, color="0.45", lw=0.9, ls="-.")
        ax.annotate(f" randomisation cutoff, {ds.res_of_shell(RECOMMENDED_CUTOFF):.1f} Å",
                    (RECOMMENDED_CUTOFF / ds.extent_A, 1.0), fontsize=7.2, color="0.35",
                    ha="left", va="top")
        handles = [Line2D([], [], color="0.35", lw=1.8, marker="o", ms=4.2, mfc="white",
                          mew=1.2, label="mask-corrected FSC"),
                   Line2D([], [], color="0.35", lw=0.9, ls=":", label="masked, uncorrected"),
                   Line2D([], [], color="0.35", lw=1.3, ls="--",
                          label="phase-randomised (rFSC)"),
                   Line2D([], [], color="0.35", lw=0.9, ls=(0, (6, 2, 1, 2, 1, 2)),
                          label="unmasked")]
        style_legend = ax.legend(handles=handles, loc="lower left", frameon=False,
                                 bbox_to_anchor=(0.02, 0.005), fontsize=7.3,
                                 handlelength=3.0, labelspacing=0.3)
        ax.add_artist(style_legend)

    for t in THRESHOLDS:
        ax.axhline(t, color="0.55", lw=0.8, ls="--", dashes=(4, 3), zorder=0)
    ax.axhline(0, color="0.4", lw=0.7, zorder=0)

    ax.set_xlim(0, (n + 0.3) / ds.extent_A)
    ax.set_ylim(-0.22 if show_randomisation else -0.05, 1.03)
    ax.set_yticks([0, 0.143, 0.3, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.143", "0.3", "0.5", "0.75", "1.0"])
    ax.set_xlabel("spatial frequency (Å$^{-1}$)")
    ax.set_ylabel("Fourier shell correlation")
    ax.spines["right"].set_visible(False)
    resolution_axis(ax)

    lines = ["criterion      " + "".join(f"{t:>8g}" for t in THRESHOLDS)]
    for it in ds.iters:
        vals = table[it]["crossings_A"]
        lines.append(f"iteration {it}" + "".join(
            f"{vals[str(t)]:>7.1f} Å" if vals[str(t)] else f"{'–':>9}" for t in THRESHOLDS))
    ax.text(0.035, 0.545 if not show_randomisation else 0.485, "\n".join(lines),
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
            family="monospace", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="0.78", lw=0.7))
    ax.legend(loc="upper left", frameon=False,
              bbox_to_anchor=(0.03, 0.72 if not show_randomisation else 0.70),
              handlelength=1.8, labelspacing=0.35)

    if caption:
        extra = ("Dashed: the phase-randomised FSC the correction divides by; dash-dot-dot:\n"
                 "the unmasked FSC (DC shell omitted). " if show_randomisation else "")
        # the caption block occupies the bottom `cap_in` inches; the axis labels
        # live in the `bot_in` strip above it
        fig.text(0.02, cap_in / height,
                 f"Gold-standard half-map FSC of a {ds.box}³ box at {ds.pixelsize:.3g} Å/px "
                 f"(Nyquist {ds.nyquist_A:.2f} Å).\n"
                 "Solid: mask-corrected by phase randomisation beyond a radius of "
                 f"{RECOMMENDED_CUTOFF} Fourier px\n"
                 f"({ds.res_of_shell(RECOMMENDED_CUTOFF):.1f} Å; the 33 Å lattice shell is the "
                 f"first corrected shell), {repeats}\n"
                 "randomisations, $R\\geq c$ shell boundary. Dotted: uncorrected, same mask.\n"
                 f"{extra}Mask: sg_sphere, radius {ds.mask_radius_A:.1f} Å, taper "
                 f"σ = {ds.mask_sigma_A:.1f} Å. No zero-padding.",
                 fontsize=7.4, color="0.35", va="top", linespacing=1.45)

    for ext, kw in (("png", {"dpi": 600}), ("pdf", {}), ("svg", {})):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), **kw)
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)
    key = "publication_fsc_with_randomisation" if show_randomisation else "publication_fsc"
    results[key] = {
        "settings": {"mask_radius_A": ds.mask_radius_A, "mask_sigma_A": ds.mask_sigma_A,
                     "fourier_cutoff": RECOMMENDED_CUTOFF,
                     "cutoff_A": ds.res_of_shell(RECOMMENDED_CUTOFF),
                     "boundary": "fixed (R >= cutoff)", "n_repeats": repeats,
                     "padding": "none", "pixelsize_A": ds.pixelsize, "box": ds.box},
        "per_iteration": {str(it): table[it] for it in ds.iters},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    results = {"dataset": ds.describe()}
    fig_recipe(ds, maps, args.repeats, args.out, results)
    fig_publication(ds, maps, args.repeats, args.out, results)
    fig_publication(ds, maps, args.repeats, args.out, {}, caption=False,
                    stem="fig11b_fsc_publication_bare")
    fig_publication(ds, maps, args.repeats, args.out, results,
                    stem="fig12_fsc_with_randomisation", show_randomisation=True)
    fig_publication(ds, maps, args.repeats, args.out, {}, caption=False,
                    stem="fig12b_fsc_with_randomisation_bare", show_randomisation=True)
    with open(os.path.join(args.out, "publication_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"fig10 + fig11 + fig12 (+png/pdf/svg) + publication_results.json -> {args.out}")


if __name__ == "__main__":
    main()
