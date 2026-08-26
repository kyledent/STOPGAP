#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Where does half-map agreement fall off as you move out from the centre of the box?

An FSC is a single curve for the whole (masked) volume: it says nothing about *where* the
agreement lives. Two complementary views of that, one in each domain:

**Real space** — no Fourier transform, no mask, no correction:
  * signal and noise variance per radial shell, from the half-map mean and difference
    (``A = S + n1``, ``B = S + n2`` → the mean carries the signal, the difference only noise);
  * the local correlation of A and B inside each radial shell;
  * a slice of the voxel-wise local correlation map (a smoothed CC in a moving window), which
    also shows *anisotropy* — something a radial profile averages away.

**Reciprocal space** — an FSC per concentric annulus ("onion" masks), which is a
resolution-vs-radius profile: the same question the real-space view asks, answered in shells of
spatial frequency instead of a single number.
  ⚠️ Annular masks are thin, so their Fourier kernels are broad and the phase-randomisation
  correction is fragile: the per-annulus correction denominator is reported alongside, and
  annuli where it is small are flagged rather than quietly plotted.

Figure:
  fig16_radial_agreement.png

Usage:
    python3 radial_agreement.py [--maps <dir>] [--out <figdir>] [--repeats 10] [--n-annuli 6]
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
from mask_optimisation import radial_signal_profile, signal_edge_radius, snr_unity_radius

warnings.filterwarnings("ignore", category=RuntimeWarning)

CUTOFF = 6
DENOM_MIN = 0.15


def shell_correlation(ds, a, b, bin_A=None):
    """Pearson correlation of A and B computed *within* each radial shell (real space)."""
    d = fc.distance_array(a.shape) * ds.pixelsize
    bin_A = bin_A or ds.native_pixelsize / 2
    edges = np.arange(0, 0.5 * ds.extent_A + bin_A, bin_A)
    r, cc = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (d >= lo) & (d < hi)
        if sel.sum() < 8:
            continue
        x, y = a[sel], b[sel]
        x = x - x.mean()
        y = y - y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        r.append(0.5 * (lo + hi))
        cc.append(float((x * y).sum() / den) if den > 0 else np.nan)
    return np.array(r), np.array(cc)


def local_cc_map(a, b, window_px):
    """Voxel-wise local correlation of two maps, smoothed over a box window.

    Local means/variances by uniform filtering, i.e. the standard local-CC construction. Cheap
    and, unlike a radial profile, it keeps the directionality.
    """
    from scipy.ndimage import uniform_filter
    w = int(max(3, round(window_px)))
    ma = uniform_filter(a, w)
    mb = uniform_filter(b, w)
    va = uniform_filter(a * a, w) - ma * ma
    vb = uniform_filter(b * b, w) - mb * mb
    cab = uniform_filter(a * b, w) - ma * mb
    return cab / np.sqrt(np.maximum(va * vb, 1e-30))


def annulus_mask(ds, r_in_A, r_out_A, taper_A):
    """Soft-edged spherical annulus: outer sphere minus inner sphere, both tapered."""
    outer = ds.mask(radius_A=r_out_A, sigma_A=taper_A)
    if r_in_A <= 0:
        return outer
    inner = ds.mask(radius_A=r_in_A, sigma_A=taper_A)
    return np.clip(outer - inner, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--cutoff", type=int, default=CUTOFF)
    ap.add_argument("--n-annuli", type=int, default=6)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    it = ds.iters[-1]
    a, b = maps[(it, "A")], maps[(it, "B")]
    n = ds.signal_max_shell
    x = np.arange(1, n + 1) / ds.extent_A

    prof = radial_signal_profile(ds, a, b)
    r_edge = signal_edge_radius(prof)
    r_snr1 = snr_unity_radius(prof)
    r_cc, cc = shell_correlation(ds, a, b)

    # annuli spanning the half-box, each one native-pixel-tapered
    r_max = 0.5 * ds.extent_A
    edges = np.linspace(0, r_max, args.n_annuli + 1)
    taper = ds.native_pixelsize * 1.5
    annuli = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = annulus_mask(ds, lo, hi, taper)
        if m.sum() < 50:
            continue
        r = fc.fsc_phase_randomized(a, b, m, args.cutoff, args.repeats, "fixed", seed=1)
        corr = r["corr_fsc"][:n]
        denom = r["denom"][:n]
        rep = fc.resolution_report(corr, ds.box, ds.pixelsize)
        annuli.append({"r_in_A": float(lo), "r_out_A": float(hi),
                       "mask_sum": float(m.sum()),
                       "res_0p143": float(rep["res_first"]),
                       "res_sustained": float(rep["res_sustained"] or np.nan),
                       "min_denom_above_cutoff": float(np.min(denom[args.cutoff:])),
                       "corr_fsc": corr.tolist(),
                       "fsc_uncorrected": r["fsc"][:n].tolist()})
        print(f"  annulus {lo:6.1f}–{hi:6.1f} Å : 0.143 at {rep['res_first']:6.1f} Å, "
              f"min(1−rFSC) {np.min(denom[args.cutoff:]):.2f}")

    # cumulative spheres: "everything within r". Thin annuli are dominated by their own mask
    # transform (their 0.143 crossing is often undefined), so the quantitative
    # resolution-vs-radius curve is taken from nested spheres instead.
    spheres = []
    for hi in edges[1:]:
        m = ds.mask(radius_A=hi, sigma_A=taper)
        r = fc.fsc_phase_randomized(a, b, m, args.cutoff, args.repeats, "fixed", seed=1)
        corr = r["corr_fsc"][:n]
        denom = r["denom"][:n]
        rep = fc.resolution_report(corr, ds.box, ds.pixelsize)
        spheres.append({"radius_A": float(hi), "res_0p143": float(rep["res_first"]),
                        "res_sustained": float(rep["res_sustained"] or np.nan),
                        "min_denom_above_cutoff": float(np.min(denom[args.cutoff:])),
                        "corr_fsc": corr.tolist()})
        print(f"  sphere  r <= {hi:6.1f} Å : 0.143 at {rep['res_first']:6.1f} Å, "
              f"min(1−rFSC) {spheres[-1]['min_denom_above_cutoff']:.2f}")

    lcc = local_cc_map(a, b, window_px=max(3, ds.native_pixelsize / ds.pixelsize * 2))

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))

    ax = axes[0, 0]
    ax.plot(prof["radius_A"], prof["signal_var"], color="#1f6fb4", lw=2.0, label="signal")
    ax.plot(prof["radius_A"], prof["noise_var"], color="#c0392b", lw=1.6, ls="--", label="noise")
    ax.set_yscale("log")
    for v, lab, col in ((r_edge, "signal edge", "#2ecc71"), (r_snr1, "S/N = 1", "#8e44ad")):
        if v:
            ax.axvline(v, color=col, lw=1.2, ls=":")
            ax.annotate(f"{lab} {v:.0f} Å", (v, ax.get_ylim()[1]), rotation=90, fontsize=7.5,
                        color=col, ha="right", va="top")
    ax.set_xlabel("radius from box centre (Å)"); ax.set_ylabel("variance per shell")
    ax.set_title("(a) REAL space: signal and noise vs radius", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(r_cc, cc, color="#1f6fb4", lw=2.0, marker="o", ms=3.5)
    snr = prof["signal_var"] / np.maximum(prof["noise_var"], 1e-30)
    ax.plot(prof["radius_A"], snr / (1 + snr), color="0.45", lw=1.4, ls="--",
            label="SNR/(1+SNR) predicted from (a)")
    ax.axhline(0, color="0.4", lw=0.7)
    ax.set_ylim(-0.1, 1.05)
    ax.set_xlabel("radius from box centre (Å)")
    ax.set_ylabel("half-map correlation within the shell")
    ax.set_title("(b) REAL space: agreement falls off with radius", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[0, 2]
    mid = ds.box // 2
    im = ax.imshow(lcc[mid], cmap="RdYlBu_r", vmin=-1, vmax=1)
    th = np.linspace(0, 2 * np.pi, 400)
    for v, col in ((r_edge, "#2ecc71"), (r_snr1, "#8e44ad")):
        if v:
            rp = v / ds.pixelsize
            ax.plot(mid + rp * np.cos(th), mid + rp * np.sin(th), color=col, lw=1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(c) REAL space: local half-map correlation\n"
                 "(central slice; rings = signal edge, S/N = 1)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 0]
    cmap = plt.get_cmap("viridis")
    for i, sp in enumerate(spheres):
        ax.plot(x, sp["corr_fsc"], color=cmap(i / max(1, len(spheres) - 1)), lw=2.0,
                marker="o", ms=3, label=f"r ≤ {sp['radius_A']:.0f} Å")
    ax.axhline(0.143, color="0.6", lw=0.8, ls="--"); ax.axhline(0, color="0.4", lw=0.7)
    ax.set_ylim(-0.4, 1.05); ax.set_xlim(0, (n + 0.4) / ds.extent_A)
    ax.set_xlabel("spatial frequency (1/Å)"); ax.set_ylabel("corrected FSC")
    ax.set_title("(d) RECIPROCAL space: FSC of everything within radius r", fontsize=10)
    ax.grid(alpha=0.2); ax.legend(fontsize=7)

    ax = axes[1, 1]
    grid = np.array([an["corr_fsc"] for an in annuli])
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="RdYlBu_r", vmin=-0.4, vmax=1,
                   extent=[x[0], x[-1], 0, len(annuli)])
    ax.set_yticks(np.arange(len(annuli)) + 0.5)
    ax.set_yticklabels([f"{an['r_in_A']:.0f}–{an['r_out_A']:.0f}" for an in annuli], fontsize=8)
    ax.set_xlabel("spatial frequency (1/Å)"); ax.set_ylabel("annulus (Å from centre)")
    ax.set_title("(e) agreement in both coordinates at once", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="corrected FSC")

    ax = axes[1, 2]
    # A single "resolution" is undefined for most sub-regions here: the corrected FSC does not
    # cross 0.143 (or does not stay below it) — the tail of these maps does not decay to zero.
    # The agreement at a FIXED frequency is always defined, and is the more direct answer to
    # "how does agreement fall off with radius".
    # three well-separated shells across the measured band
    probe_idx = sorted({int(np.clip(round(f * n) - 1, 0, n - 1)) for f in (0.25, 0.5, 0.8)})
    cols = ["#1f6fb4", "#e08a1e", "#c0392b"]
    for k, (pi, col) in enumerate(zip(probe_idx, cols)):
        ax.plot([sp["radius_A"] for sp in spheres], [sp["corr_fsc"][pi] for sp in spheres],
                color=col, lw=2.0, marker="o",
                label=f"{ds.res_of_shell(pi + 1):.0f} Å — within r")
        ax.plot([0.5 * (an["r_in_A"] + an["r_out_A"]) for an in annuli],
                [an["corr_fsc"][pi] for an in annuli], color=col, lw=1.2, ls="--", marker="s",
                ms=5, alpha=0.8, label=f"{ds.res_of_shell(pi + 1):.0f} Å — annulus at r")
    ax.axhline(0.143, color="0.6", lw=0.8, ls="--")
    ax.axhline(0, color="0.4", lw=0.7)
    n_undef = int(np.sum([not np.isfinite(sp["res_sustained"]) for sp in spheres]))
    ax.annotate(f"{n_undef}/{len(spheres)} sub-regions have no sustained 0.143 crossing,\n"
                "so agreement is shown at fixed frequencies instead",
                (0.03, 0.23), xycoords="axes fraction", fontsize=7, color="0.35", va="bottom")
    ax.set_xlabel("radius from box centre (Å)")
    ax.set_ylabel("corrected FSC at that frequency")
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("(f) agreement at fixed frequencies vs radius", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=6.5, ncol=1, loc="lower left", framealpha=0.9)

    fig.suptitle(f"Where the half-maps agree: real and reciprocal space  "
                 f"({ds.name}: {ds.box}³ @ {ds.pixelsize:.3g} Å/px, iteration {it})",
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(os.path.join(args.out, "fig16_radial_agreement.png"), dpi=150)
    plt.close(fig)

    out = {"dataset": ds.describe(), "iteration": it, "cutoff": args.cutoff,
           "signal_edge_A": r_edge, "snr_unity_A": r_snr1,
           "radial_profile": {k: v.tolist() for k, v in prof.items()},
           "shell_correlation": {"radius_A": r_cc.tolist(), "cc": cc.tolist()},
           "annuli": [{k: v for k, v in an.items() if k not in ("corr_fsc", "fsc_uncorrected")}
                      for an in annuli],
           "cumulative_spheres": [{k: v for k, v in sp.items() if k != "corr_fsc"}
                                  for sp in spheres]}
    with open(os.path.join(args.out, "radial_agreement_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"fig16 + radial_agreement_results.json -> {args.out}")


if __name__ == "__main__":
    main()
