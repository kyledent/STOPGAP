#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Characterise the low-frequency dip in STOPGAP's phase-randomised FSC.

Produces every figure and every number quoted in the accompanying write-up:

  fig01_maps_and_mask.png   central slices of the half-maps + the spherical mask
  fig02_stock_vs_patched.png  shipped vs patched boundary at the default cutoff
  fig03_cutoff_sweep.png    the dip tracking the cutoff shell + reported resolution
  fig04_mask_study.png      mask radius / taper comparison + correction stability
  fig05a/b_padding.png      zero-padding the box before the FSC (bad / good cutoff)
  fig06_oracle_vs_python.png  MCR (MATLAB) oracle vs this NumPy implementation

Usage:
    python3 run_fsc_study.py --maps <dir> --out <figdir> [--oracle <dir>] [--repeats 40]
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np

import fsc_core as fc
import study_config as scfg

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Bound to a dataset by configure(); the placeholders below are overwritten before use.
DS = None
PIXELSIZE = 1.0           # A/px, taken from the map headers
BOX = 0
NPLOT = 0                 # shells to plot/analyse = the measured band
DEFAULT_CUTOFF = 5        # STOPGAP default (fsc_fourier_cutoff / fourier_cutoff)
ITERS = ()


def configure(ds):
    """Bind this module to a dataset (native or resampled). See study_config.Dataset."""
    global DS, PIXELSIZE, BOX, NPLOT, ITERS
    DS = scfg.apply(ds)
    PIXELSIZE, BOX, ITERS = ds.pixelsize, ds.box, ds.iters
    NPLOT = ds.signal_max_shell
    return ds


def cut(curve, n=None):
    """Truncate a per-shell array to the measured band."""
    return np.asarray(curve)[:(NPLOT if n is None else n)]


def PR(a, b, mask, cutoff, repeats, boundary, seed=1, n=None):
    """fsc_phase_randomized, with every per-shell array cut to the measured band.

    Beyond the original Nyquist an interpolated map has no data at all, so those shells are
    dropped here rather than plotted as noise/NaN.
    """
    r = fc.fsc_phase_randomized(a, b, mask, cutoff, repeats, boundary, seed=seed)
    return {k: (cut(v, n) if isinstance(v, np.ndarray) and v.ndim == 1 else v)
            for k, v in r.items()}


def PLAIN(a, b, mask, n=None):
    return cut(fc.plain_fsc(a, b, mask), n)
COL = {"stock": "#c0392b", "fixed": "#1f6fb4", "fsc": "#444444", "rfsc": "#e08a1e"}


# ---------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------

def load_maps(mapdir):
    return DS.load()


def freq_axis(n_shells, box, pixelsize):
    """Spatial frequency (1/A) at the OUTER edge of each 1-px shell."""
    return np.arange(1, n_shells + 1) / (box * pixelsize)


def res_ticks(ax, box, pixelsize, labels=(200, 100, 50, 30, 20, 15)):
    keep = [r for r in labels if r >= 2 * pixelsize]
    ax.set_xticks([1.0 / r for r in keep])
    ax.set_xticklabels([str(r) for r in keep])
    ax.set_xlabel("resolution (Å)")


def style(ax, box=None, pixelsize=None):
    box = BOX if box is None else box
    pixelsize = PIXELSIZE if pixelsize is None else pixelsize
    ax.axhline(0.143, color="0.6", lw=0.8, ls="--")
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax.axhline(0.0, color="0.3", lw=0.6)
    ax.set_ylim(-0.4, 1.05)
    ax.set_xlim(0, (NPLOT + 0.5) / (BOX * PIXELSIZE))
    ax.grid(alpha=0.25)
    res_ticks(ax, box, pixelsize)


# ---------------------------------------------------------------------------------
# figure 1 — maps and mask
# ---------------------------------------------------------------------------------

def fig_maps_and_mask(maps, mask, outdir, results):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for row, it in enumerate(ITERS):
        for col, half in enumerate(("A", "B", "avg")):
            v = maps[(it, half)]
            ax = axes[row, col]
            ax.imshow(v[BOX // 2], cmap="gray")
            ax.contour(mask[BOX // 2], levels=[0.5], colors="#1f6fb4", linewidths=1.0)
            ax.set_title(f"iter {it}  ref_{half}  (z={BOX//2})", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        ax = axes[row, 3]
        ax.imshow(mask[BOX // 2], cmap="magma")
        ax.set_title(f"mask  sg_sphere({BOX}, r={DS.mask_radius_current_px:.3g}, "
                     f"σ={DS.mask_sigma_current_px:.3g})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Gold-standard half-maps, {BOX}³ @ {PIXELSIZE} Å/px "
                 f"(Nyquist {2*PIXELSIZE:.2f} Å, {BOX//2} shells); blue = mask 0.5 contour",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(outdir, "fig01_maps_and_mask.png"), dpi=150)
    plt.close(fig)

    d = fc.distance_array((BOX,) * 3)
    results["mask"] = {
        "constructor": (f"sg_sphere({BOX}, radius={DS.mask_radius_current_px:.4g}, "
                        f"sigma={DS.mask_sigma_current_px:.4g})"),
        "sum_voxels": float(mask.sum()),
        "n_nonzero": int((mask > 0).sum()),
        "outer_radius_px": float(d[mask > 0].max()),
        "note": "sg_sphere taper is exp(-((d-r)/sigma)^2) truncated below exp(-2): "
                "reaches zero at r + sqrt(2)*sigma",
    }


# ---------------------------------------------------------------------------------
# figure 2 — stock vs patched at the default cutoff
# ---------------------------------------------------------------------------------

def fig_stock_vs_patched(maps, mask, cutoff, repeats, outdir, results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = freq_axis(NPLOT, BOX, PIXELSIZE)
    out = {}
    for ax, it in zip(axes, ITERS):
        A, B = maps[(it, "A")], maps[(it, "B")]
        s = PR(A, B, mask, cutoff, repeats, "stock", seed=1)
        f = PR(A, B, mask, cutoff, repeats, "fixed", seed=1)
        ax.plot(x, s["fsc"], color=COL["fsc"], lw=1.2, label="uncorrected FSC")
        ax.plot(x, s["mean_rfsc"], color=COL["rfsc"], lw=1.0, ls="--",
                label="phase-randomised FSC (stock)")
        ax.plot(x, s["corr_fsc"], color=COL["stock"], lw=2.0, marker="o", ms=3.5,
                label="corrected, shipped  (R > cutoff)")
        ax.plot(x, f["corr_fsc"], color=COL["fixed"], lw=2.0, marker="s", ms=3.5,
                label="corrected, patched  (R ≥ cutoff)")
        ax.axvline(x[cutoff - 1], color="0.4", lw=0.9)
        ax.annotate(f" shell {cutoff} = cutoff", (x[cutoff - 1], 0.30),
                    fontsize=8, ha="left", color="0.3")
        ax.plot([x[cutoff - 1]], [s["corr_fsc"][cutoff - 1]], marker="o", ms=11,
                mfc="none", mec=COL["stock"], mew=1.8)
        style(ax)
        rs = fc.resolution_report(s["corr_fsc"], BOX, PIXELSIZE)
        rf = fc.resolution_report(f["corr_fsc"], BOX, PIXELSIZE)
        ax.set_title(f"iteration {it}   (cutoff = {cutoff}, {repeats} randomisations)\n"
                     f"0.143 first-crossing:  shipped {rs['res_first']:.1f} Å   "
                     f"patched {rf['res_first']:.1f} Å", fontsize=10)
        out[it] = {
            "shipped": {"corr_at_cutoff_shell": float(s["corr_fsc"][cutoff - 1]),
                        "fsc_at_cutoff_shell": float(s["fsc"][cutoff - 1]),
                        "rfsc_at_cutoff_shell": float(s["mean_rfsc"][cutoff - 1]),
                        "denominator_at_cutoff_shell": float(s["denom"][cutoff - 1]),
                        "n_randomised_voxels_in_cutoff_shell":
                            int(s["n_randomized_per_shell"][cutoff - 1]),
                        "n_voxels_in_cutoff_shell": int(s["n_voxels_per_shell"][cutoff - 1]),
                        **{k: (None if v is None or not np.isfinite(np.float64(v)) else float(v))
                           for k, v in rs.items()}},
            "patched": {"corr_at_cutoff_shell": float(f["corr_fsc"][cutoff - 1]),
                        "n_randomised_voxels_in_cutoff_shell":
                            int(f["n_randomized_per_shell"][cutoff - 1]),
                        **{k: (None if v is None or not np.isfinite(np.float64(v)) else float(v))
                           for k, v in rf.items()}},
            "curves": {"fsc": s["fsc"].tolist(),
                       "corr_shipped": s["corr_fsc"].tolist(),
                       "corr_patched": f["corr_fsc"].tolist(),
                       "rfsc_shipped": s["mean_rfsc"].tolist()},
        }
    axes[0].set_ylabel("Fourier shell correlation")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig02_stock_vs_patched.png"), dpi=150)
    plt.close(fig)
    results["stock_vs_patched"] = {"cutoff": cutoff, "repeats": repeats, "per_iteration": out}


# ---------------------------------------------------------------------------------
# figure 3 — cutoff sweep
# ---------------------------------------------------------------------------------

def fig_cutoff_sweep(maps, mask, cuts, repeats, outdir, results):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    x = freq_axis(NPLOT, BOX, PIXELSIZE)
    cmap = plt.get_cmap("viridis")
    sweep = {}
    for col, it in enumerate(ITERS):
        A, B = maps[(it, "A")], maps[(it, "B")]
        rows = {"stock": [], "fixed": []}
        for ci, c in enumerate(cuts):
            for bnd in ("stock", "fixed"):
                r = PR(A, B, mask, c, repeats, bnd, seed=1)
                rep = fc.resolution_report(r["corr_fsc"], BOX, PIXELSIZE)
                rows[bnd].append({"cutoff": int(c),
                                  "corr_at_cutoff_shell": float(r["corr_fsc"][c - 1]),
                                  "res_first": float(rep["res_first"]),
                                  "curve": r["corr_fsc"].tolist(),
                                  "denom": r["denom"].tolist()})
            ax = axes[0, col]
            ax.plot(x, rows["stock"][-1]["curve"], color=cmap(ci / max(1, len(cuts) - 1)),
                    lw=1.4, label=f"cutoff {c}")
            ax.plot([x[c - 1]], [rows["stock"][-1]["corr_at_cutoff_shell"]], marker="o",
                    ms=7, mfc="none", mec="#c0392b", mew=1.4)
        ax = axes[0, col]
        style(ax)
        ax.set_title(f"iter {it} — SHIPPED (R > cutoff): the dip sits on shell = cutoff",
                     fontsize=10)
        ax = axes[1, col]
        for ci, c in enumerate(cuts):
            ax.plot(x, rows["fixed"][ci]["curve"], color=cmap(ci / max(1, len(cuts) - 1)),
                    lw=1.4, label=f"cutoff {c}")
        style(ax)
        ax.set_title(f"iter {it} — PATCHED (R ≥ cutoff)", fontsize=10)
        sweep[it] = rows
    axes[0, 0].set_ylabel("corrected FSC")
    axes[1, 0].set_ylabel("corrected FSC")
    axes[0, 1].legend(fontsize=7, ncol=2, loc="lower left")
    fig.suptitle(f"Phase-randomisation cutoff sweep ({repeats} randomisations, "
                 f"mask sg_sphere(r=6, σ=2))", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(outdir, "fig03_cutoff_sweep.png"), dpi=150)
    plt.close(fig)

    # companion: reported resolution vs cutoff
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, it in zip(axes, ITERS):
        for bnd, lbl in (("stock", "shipped (R > cutoff)"), ("fixed", "patched (R ≥ cutoff)")):
            ax.plot(cuts, [r["res_first"] for r in sweep[it][bnd]], marker="o",
                    color=COL[bnd], label=lbl)
        ax.set_xlabel("fourier_cutoff (Fourier px)")
        ax.set_ylabel("reported 0.143 resolution (Å)")
        ax.set_title(f"iteration {it}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.invert_yaxis()
    axes[0].legend(fontsize=8)
    fig.suptitle("Reported resolution vs phase-randomisation cutoff "
                 "(should be flat — the shipped curve is not)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(outdir, "fig03b_resolution_vs_cutoff.png"), dpi=150)
    plt.close(fig)

    results["cutoff_sweep"] = {
        "cutoffs": [int(c) for c in cuts], "repeats": repeats,
        "per_iteration": {str(it): {bnd: [{k: v for k, v in row.items() if k != "curve"}
                                          for row in sweep[it][bnd]]
                                    for bnd in ("stock", "fixed")} for it in ITERS},
    }
    return sweep


# ---------------------------------------------------------------------------------
# figure 4 — mask study
# ---------------------------------------------------------------------------------

def mask_variants():
    r0, s0 = DS.mask_radius_px, DS.mask_sigma_px
    return [
        # Radii and tapers are multiples of the reference mask, converted to ÅNGSTRÖM by the
        # dataset, so the same physical masks are built on any sampling. Labels are in pixels of
        # the native sampling, which is how a mask is usually specified.
        ("no mask (ones)", np.ones((BOX,) * 3)),
        (f"sphere r={r0:g} σ=0 (hard)", DS.mask(sigma_A=0)),
        (f"sphere r={r0:g} σ={s0/2:g}", DS.mask(sigma_A=DS.mask_sigma_A / 2)),
        (f"sphere r={r0:g} σ={s0:g}  ★", DS.mask()),
        (f"sphere r={r0:g} σ={1.5*s0:g}", DS.mask(sigma_A=1.5 * DS.mask_sigma_A)),
        (f"cosine r={r0:g} edge={s0:g}", DS.cosine_mask()),
        (f"sphere r={4*r0/3:g} σ={s0:g}", DS.mask(radius_A=4 * DS.mask_radius_A / 3)),
        (f"sphere r={5*r0/3:g} σ={s0:g}", DS.mask(radius_A=5 * DS.mask_radius_A / 3)),
    ]


def fig_mask_study(maps, cutoff, repeats, outdir, results):
    variants = mask_variants()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    x = freq_axis(NPLOT, BOX, PIXELSIZE)
    cmap = plt.get_cmap("tab10")
    table = {}

    # radial profiles
    d = fc.distance_array((BOX,) * 3)
    ax = axes[0, 0]
    rr = np.linspace(0, 14, 400)
    for i, (name, m) in enumerate(variants):
        if name.startswith("no mask"):
            continue
        prof = [m[(d >= r - 0.25) & (d < r + 0.25)].mean() if ((d >= r - 0.25) & (d < r + 0.25)).any()
                else np.nan for r in rr]
        ax.plot(rr, prof, color=cmap(i), lw=1.4, label=name)
    ax.set_xlabel("radius (px)"); ax.set_ylabel("mask value")
    ax.set_title("mask radial profiles", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=7)

    for col, it in enumerate(ITERS):
        A, B = maps[(it, "A")], maps[(it, "B")]
        ax_c = axes[0, col + 1]
        ax_d = axes[1, col + 1]
        table[it] = []
        for i, (name, m) in enumerate(variants):
            r = PR(A, B, m, cutoff, repeats, "fixed", seed=1)
            rep = fc.resolution_report(r["corr_fsc"], BOX, PIXELSIZE)
            ax_c.plot(x, r["corr_fsc"], color=cmap(i), lw=1.6 if "★" in name else 1.1,
                      label=name)
            ax_d.plot(x, r["denom"], color=cmap(i), lw=1.6 if "★" in name else 1.1)
            table[it].append({
                "mask": name, "res_first": float(rep["res_first"]),
                "res_sustained": (float(rep["res_sustained"])
                                  if rep["res_sustained"] == rep["res_sustained"] else None),
                "min_denominator_above_cutoff": float(np.min(r["denom"][cutoff:])),
                "n_unstable_shells": int(r["unstable_shells"].size),
                "unstable_shells": [int(s) for s in r["unstable_shells"]],
                "curve": r["corr_fsc"].tolist(),
            })
        style(ax_c)
        ax_c.set_title(f"iter {it}: corrected FSC (patched boundary, cutoff {cutoff})",
                       fontsize=10)
        ax_d.axhline(0.15, color="#c0392b", lw=1.0, ls="--")
        ax_d.set_ylim(0, 1.05)
        ax_d.set_xlim(0, (NPLOT + 0.5) / (BOX * PIXELSIZE))
        res_ticks(ax_d, BOX, PIXELSIZE)
        ax_d.grid(alpha=0.25)
        ax_d.set_title(f"iter {it}: correction denominator 1 − rFSC\n"
                       "(< 0.15, red line = correction amplifies shell noise > 6×)",
                       fontsize=10)
    axes[0, 1].legend(fontsize=7, loc="lower left")

    # mask Fourier kernels — the width that sets the contamination zone
    ax = axes[1, 0]
    foot = {}
    for i, (name, m) in enumerate(variants):
        if name.startswith("no mask"):
            continue
        prof = fc.mask_ft_profile(m)
        ax.semilogy(np.arange(1, prof.size + 1), np.maximum(prof, 1e-6), color=cmap(i), lw=1.4,
                    label=name)
        foot[name] = {
            "width_10pct_shells": fc.mask_footprint_shells(m, 0.10),
            "width_1pct_shells": fc.mask_footprint_shells(m, 0.01),
            "sidelobe_max_beyond_6_shells": float(prof[6:].max()),
        }
    ax.axhline(0.1, color="#c0392b", lw=1.0, ls="--")
    ax.set_xlabel("Fourier shell offset (px)")
    ax.set_ylabel("|FT(mask)| / DC")
    ax.set_ylim(1e-4, 2)
    ax.grid(alpha=0.25)
    ax.set_title("mask Fourier kernel — masking CONVOLVES by this,\n"
                 "so signal leaks this far across the cutoff", fontsize=10)
    ax.legend(fontsize=7)
    results["mask_fourier_footprint"] = foot
    fig.suptitle("Spherical-mask study", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(outdir, "fig04_mask_study.png"), dpi=150)
    plt.close(fig)
    results["mask_study"] = {
        "cutoff": cutoff, "repeats": repeats,
        "per_iteration": {str(it): [{k: v for k, v in row.items() if k != "curve"}
                                    for row in table[it]] for it in ITERS},
    }


# ---------------------------------------------------------------------------------
# figure 5 — padding
# ---------------------------------------------------------------------------------

def fig_padding(maps, base_cutoff, repeats, outdir, results, tag, pad_factors=(1, 1.5, 2)):
    factors = [(int(round(BOX * f)), f) for f in pad_factors]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    cmap = plt.get_cmap("plasma")
    table = {}
    for col, it in enumerate(ITERS):
        A, B = maps[(it, "A")], maps[(it, "B")]
        table[it] = []
        for i, (box, fac) in enumerate(factors):
            cut = int(round(base_cutoff * fac))
            a, b = fc.pad_volume(A, box), fc.pad_volume(B, box)
            m = fc.sphere(box, DS.mask_radius_current_px, DS.mask_sigma_current_px)
            x = freq_axis(int(NPLOT * box / BOX), box, PIXELSIZE)
            npad = int(round(NPLOT * box / BOX))
            s = PR(a, b, m, cut, repeats, "stock", seed=1, n=npad)
            f = PR(a, b, m, cut, repeats, "fixed", seed=1, n=npad)
            c = cmap(i / (len(factors) - 0.5))
            axes[0, col].plot(x, s["corr_fsc"], color=c, lw=1.5,
                              label=f"box {box} (×{fac}), cutoff {cut}")
            axes[0, col].plot([x[cut - 1]], [s["corr_fsc"][cut - 1]], marker="o", ms=7,
                              mfc="none", mec="#c0392b", mew=1.4)
            axes[1, col].plot(x, f["corr_fsc"], color=c, lw=1.5,
                              label=f"box {box} (×{fac}), cutoff {cut}")
            rs = fc.resolution_report(s["corr_fsc"], box, PIXELSIZE)
            rf = fc.resolution_report(f["corr_fsc"], box, PIXELSIZE)
            table[it].append({
                "box": box, "cutoff": cut,
                "shipped": {"corr_at_cutoff_shell": float(s["corr_fsc"][cut - 1]),
                            "res_first": float(rs["res_first"])},
                "patched": {"corr_at_cutoff_shell": float(f["corr_fsc"][cut - 1]),
                            "res_first": float(rf["res_first"]),
                            "min_denominator_above_cutoff": float(np.min(f["denom"][cut:]))},
            })
        for row in (0, 1):
            ax = axes[row, col]
            ax.axhline(0.143, color="0.6", lw=0.8, ls="--")
            ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
            ax.axhline(0.0, color="0.3", lw=0.6)
            ax.set_ylim(-0.4, 1.05)
            ax.set_xlim(0, (NPLOT + 0.5) / (BOX * PIXELSIZE))
            res_ticks(ax, BOX, PIXELSIZE)
            ax.grid(alpha=0.25)
        res_s = ", ".join(f"{r['box']}:{r['shipped']['res_first']:.1f}Å" for r in table[it])
        res_f = ", ".join(f"{r['box']}:{r['patched']['res_first']:.1f}Å" for r in table[it])
        axes[0, col].set_title(f"iter {it} — SHIPPED boundary, zero-padded\n"
                               f"0.143: {res_s}", fontsize=10)
        axes[1, col].set_title(f"iter {it} — PATCHED boundary, zero-padded\n"
                               f"0.143: {res_f}", fontsize=10)
    axes[0, 0].set_ylabel("corrected FSC"); axes[1, 0].set_ylabel("corrected FSC")
    axes[0, 1].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Zero-padding the {BOX}³ box before the FSC "
                 f"(cutoff scaled with the box so the physical cutoff frequency is fixed; "
                 f"base cutoff {base_cutoff}, curves on a common frequency axis)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(outdir, f"fig05{tag}_padding.png"), dpi=150)
    plt.close(fig)
    results[f"padding_cutoff{base_cutoff}"] = {"base_cutoff": base_cutoff,
                                                "repeats": repeats,
                          "per_iteration": {str(it): table[it] for it in ITERS}}


# ---------------------------------------------------------------------------------
# figure 7 — seed stability of the reported resolution
# ---------------------------------------------------------------------------------

def fig_seed_stability(maps, mask, cuts, repeats, n_seeds, outdir, results):
    """How much does the REPORTED resolution move if only the RNG seed changes?"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    jit = np.random.default_rng(0)
    table = {}
    for col, it in enumerate(ITERS):
        A, B = maps[(it, "A")], maps[(it, "B")]
        table[it] = []
        for k, c in enumerate(cuts):
            for bnd, dx in (("stock", -0.14), ("fixed", +0.14)):
                res, dip = [], []
                for s in range(n_seeds):
                    r = PR(A, B, mask, c, repeats, bnd, seed=100 + s)
                    res.append(fc.resolution_report(r["corr_fsc"], BOX, PIXELSIZE)["res_first"])
                    dip.append(r["corr_fsc"][c - 1])
                res = np.array(res, dtype=np.float64)
                dip = np.array(dip, dtype=np.float64)
                lbl = ("shipped (R > cutoff)" if bnd == "stock"
                       else "patched (R ≥ cutoff)") if k == 0 else None
                xs = np.full(res.shape, k + dx) + jit.normal(0, 0.02, res.size)
                axes[0, col].scatter(xs, res, s=18, alpha=0.75, color=COL[bnd], label=lbl)
                axes[1, col].scatter(xs, dip, s=18, alpha=0.75, color=COL[bnd], label=lbl)
                table[it].append({
                    "cutoff": int(c), "boundary": bnd, "n_seeds": n_seeds,
                    "repeats": repeats,
                    "res_min": float(np.nanmin(res)), "res_max": float(np.nanmax(res)),
                    "res_median": float(np.nanmedian(res)),
                    "n_truncated_worse_than_30A": int(np.sum(res > 30)),
                    "corr_at_cutoff_shell_min": float(dip.min()),
                    "corr_at_cutoff_shell_max": float(dip.max()),
                    "corr_at_cutoff_shell_median": float(np.median(dip)),
                    "true_fsc_at_cutoff_shell": float(
                        PLAIN(A, B, mask)[c - 1]),
                })
        for row in (0, 1):
            ax = axes[row, col]
            ax.set_xticks(range(len(cuts)))
            ax.set_xticklabels([str(c) for c in cuts])
            ax.set_xlabel("fourier_cutoff (Fourier px)")
            ax.grid(alpha=0.25)
        axes[0, col].set_yscale("log")
        axes[0, col].set_yticks([15, 20, 30, 50, 80])
        axes[0, col].set_yticklabels(["15", "20", "30", "50", "80"])
        axes[0, col].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[0, col].set_title(f"iteration {it}: reported resolution "
                               f"({n_seeds} seeds × {repeats} randomisations)", fontsize=10)
        axes[1, col].axhline(0.143, color="0.4", lw=1.0, ls="--")
        true_fsc = PLAIN(maps[(it, "A")], maps[(it, "B")], mask)
        for k, c in enumerate(cuts):
            axes[1, col].plot([k - 0.35, k + 0.35], [true_fsc[c - 1]] * 2, color="k", lw=1.6)
        axes[1, col].set_ylim(-0.4, 1.05)
        axes[1, col].set_title(f"iteration {it}: corrected FSC AT the cutoff shell\n"
                               "(black bar = the uncorrected value it should be near)",
                               fontsize=10)
    axes[0, 0].set_ylabel("reported 0.143 resolution (Å)")
    axes[1, 0].set_ylabel("corrected FSC at shell = cutoff")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Same maps, same parameters, different RNG seed: where the correction is "
                 "unstable the REPORTED resolution is a coin-flip", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(outdir, "fig07_seed_stability.png"), dpi=150)
    plt.close(fig)
    results["seed_stability"] = {str(it): table[it] for it in ITERS}


def cutoff_recommendation(maps, mask, results):
    """Where does the UNMASKED FSC leave the high-signal regime? (Chen/Henderson recipe)"""
    ones = np.ones((BOX,) * 3)
    rec = {}
    for it in ITERS:
        raw = PLAIN(maps[(it, "A")], maps[(it, "B")], ones)
        msk = PLAIN(maps[(it, "A")], maps[(it, "B")], mask)
        def first_below(curve, t):
            idx = np.flatnonzero(curve < t)
            return int(idx[0] + 1) if idx.size else None
        rec[str(it)] = {
            "unmasked_fsc": raw.tolist(),
            "masked_fsc": msk.tolist(),
            "note": "these are 32^3 subtomogram averages: outside the particle the box is "
                    "pure noise, so the UNMASKED FSC is not usable for choosing the cutoff "
                    "the way it is in single-particle work",
            "first_shell_masked_below_0.8": first_below(msk, 0.8),
            "first_shell_masked_below_0.5": first_below(msk, 0.5),
            "first_shell_masked_below_0.143": first_below(msk, 0.143),
        }
    results["cutoff_recommendation"] = rec


# ---------------------------------------------------------------------------------
# figure 6 — oracle comparison
# ---------------------------------------------------------------------------------

def fig_oracle(maps, mask, oracle_dir, repeats, outdir, results):
    import scipy.io as sio
    sph = sio.loadmat(os.path.join(oracle_dir, "sphere_oracle.mat"))
    m_oracle = sph["mask"].astype(np.float64)
    m_py = DS.mask()
    sphere_err = float(np.abs(m_oracle - m_py).max())
    hard_err = float(np.abs(sph["mask_cos"].astype(np.float64) - DS.mask(sigma_A=0)).max())

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    x = freq_axis(NPLOT, BOX, PIXELSIZE)
    cmp_table = {}
    for col, it in enumerate(ITERS):
        d = sio.loadmat(os.path.join(oracle_dir, f"fsc_oracle_{it}.mat"))
        fsc_o = d["fsc"].ravel()
        cuts = d["cuts"].ravel()
        A, B = maps[(it, "A")], maps[(it, "B")]
        fsc_p = PLAIN(A, B, mask)
        cmp_table[it] = {"plain_fsc_max_abs_diff": float(np.abs(fsc_o - fsc_p).max()),
                         "cutoffs": [int(c) for c in cuts], "per_cutoff": []}
        ci = int(np.flatnonzero(cuts == DEFAULT_CUTOFF)[0])
        for bnd, key, row in (("stock", "rstock", 0), ("fixed", "rfixed", 1)):
            r_o = d[key][ci]
            corr_o = np.mean((fsc_o[None, :] - r_o) / (1.0 - r_o), axis=0)
            prot = DEFAULT_CUTOFF - 1 if bnd == "stock" else DEFAULT_CUTOFF
            corr_o[:prot] = fsc_o[:prot]
            r_p = PR(A, B, mask, DEFAULT_CUTOFF, repeats, bnd, seed=1)
            ax = axes[row, col]
            ax.plot(x, corr_o, color="k", lw=2.2, marker="o", ms=4,
                    label=f"MCR oracle (MATLAB, {int(d['n_rep'].ravel()[0])} reps)")
            ax.plot(x, r_p["corr_fsc"], color=COL[bnd], lw=1.6, marker="s", ms=4, ls="--",
                    label=f"STOPGAP-python ({repeats} reps)")
            style(ax)
            ax.set_title(f"iter {it} — {'shipped (R > c)' if bnd=='stock' else 'patched (R ≥ c)'}"
                         f", cutoff {DEFAULT_CUTOFF}", fontsize=10)
            cmp_table[it][f"{bnd}_corr_at_cutoff"] = {
                "oracle": float(corr_o[DEFAULT_CUTOFF - 1]),
                "python": float(r_p["corr_fsc"][DEFAULT_CUTOFF - 1])}
        for cj, c in enumerate(cuts):
            r_o = d["rstock"][cj]
            corr_o = np.mean((fsc_o[None, :] - r_o) / (1.0 - r_o), axis=0)
            corr_o[:c - 1] = fsc_o[:c - 1]
            r_p = PR(A, B, mask, int(c), repeats, "stock", seed=1)
            cmp_table[it]["per_cutoff"].append({
                "cutoff": int(c),
                "oracle_corr_at_cutoff_shell": float(corr_o[c - 1]),
                "python_corr_at_cutoff_shell": float(r_p["corr_fsc"][c - 1]),
                "oracle_res_first": float(fc.resolution_report(corr_o, BOX, PIXELSIZE)["res_first"]),
                "python_res_first": float(fc.resolution_report(r_p["corr_fsc"], BOX,
                                                               PIXELSIZE)["res_first"]),
            })
    axes[0, 0].legend(fontsize=8, loc="lower left")
    axes[0, 0].set_ylabel("corrected FSC"); axes[1, 0].set_ylabel("corrected FSC")
    fig.suptitle("MATLAB (MCR) oracle vs STOPGAP-python — independent RNGs, so agreement "
                 "is in shape, not bit-exact (D-14)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(outdir, "fig06_oracle_vs_python.png"), dpi=150)
    plt.close(fig)
    results["oracle"] = {"sg_sphere_max_abs_diff": sphere_err,
                         "sg_sphere_hard_max_abs_diff": hard_err,
                         "per_iteration": {str(it): cmp_table[it] for it in ITERS}}


# ---------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--oracle", default=None,
                    help="directory holding fsc_oracle_<iter>.mat + sphere_oracle.mat")
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--cutoff", type=int, default=DEFAULT_CUTOFF)
    ap.add_argument("--label", default="native")
    ap.add_argument("--seeds", type=int, default=20, help="RNG seeds for fig07")
    ap.add_argument("--seed-repeats", type=int, default=20, help="randomisations per seed, fig07")
    ap.add_argument("--pad-factors", default="1,1.5,2",
                    help="zero-padding factors for fig05 (comma-separated)")
    ap.add_argument("--figs", default="all",
                    help="subset to (re)generate: maps,stock,sweep,mask,padding,seeds,oracle")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = configure(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = load_maps(args.maps)
    mask = DS.mask()
    results = {"inputs": {"maps": args.maps, "dataset": ds.describe(), "box": BOX,
                          "pixelsize_A": PIXELSIZE, "n_shells": BOX // 2,
                          "measured_band_shells": NPLOT, "nyquist_A": ds.nyquist_A,
                          "iterations": list(ITERS), "repeats": args.repeats,
                          "default_cutoff": args.cutoff,
                          "seed_stability": {"seeds": args.seeds,
                                             "repeats": args.seed_repeats},
                          "padding_factors": args.pad_factors}}

    want = (lambda k: args.figs == "all" or k in args.figs.split(","))
    rpath = os.path.join(args.out, "results.json")
    if args.figs != "all" and os.path.exists(rpath):      # merge, don't clobber
        with open(rpath) as fh:
            results = {**json.load(fh), **results}

    if want("maps"):
        fig_maps_and_mask(maps, mask, args.out, results)
    if want("stock"):
        fig_stock_vs_patched(maps, mask, args.cutoff, args.repeats, args.out, results)
    if want("sweep"):
        fig_cutoff_sweep(maps, mask, list(range(3, 11)), args.repeats, args.out, results)
    if want("mask"):
        fig_mask_study(maps, args.cutoff, args.repeats, args.out, results)
    if want("padding"):
        factors = [float(f) for f in args.pad_factors.split(",")]
        fig_padding(maps, 4, args.repeats, args.out, results, "a", factors)
        fig_padding(maps, 6, args.repeats, args.out, results, "b", factors)
    if want("seeds"):
        fig_seed_stability(maps, mask, [4, 5, 6, 7], args.seed_repeats, args.seeds,
                           args.out, results)
    if want("maps"):
        cutoff_recommendation(maps, mask, results)
    if args.oracle and want("oracle"):
        fig_oracle(maps, mask, args.oracle, args.repeats, args.out, results)

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"figures + results.json -> {args.out}")


if __name__ == "__main__":
    main()
