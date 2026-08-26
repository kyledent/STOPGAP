#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""How the low-frequency dip behaves WITHOUT a mask, and as a mask is tightened.

The mask-corrected FSC has two different dips in it and they are easy to confuse:

* an **intrinsic** dip, where the specimen itself has little power (here: between the particle
  envelope and the first lattice reflection). It is present in the raw, unmasked FSC, before
  any mask or any phase randomisation.
* an **artefactual** collapse at the shell numbered ``fourier_cutoff``, caused by upstream's
  ``>`` / ``1..cutoff-1`` off-by-one.

This script separates them:

  fig14_unmasked_fsc.png
    (a) the unmasked FSC with the radial power spectrum behind it — the intrinsic dip
    (b) unmasked → progressively tighter masks: the dip fills in as the mask's Fourier kernel
        averages neighbouring shells together
    (c) the control: the shipped boundary applied with NO mask. The cutoff shell goes to
        **exactly zero** — with no mask the unrandomised shells are untouched, so
        ``rFSC == FSC`` there and ``(fsc-rfsc)/(1-rfsc) = 0/(1-fsc)`` identically. With a mask
        the same zero-numerator effect is multiplied by a collapsing denominator, which is why
        it becomes wild rather than merely wrong.
    (d) how deep each dip is as a function of mask radius

Usage:
    python3 unmasked_fsc.py [--maps <dir>] [--out <figdir>] [--repeats 20] [--label native]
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
from paracrystal_power import shell_profiles

warnings.filterwarnings("ignore", category=RuntimeWarning)

SHIPPED_CUTOFF = 5          # STOPGAP default, in Fourier px
ITER_PALETTE = ("#1f6fb4", "#c0392b", "#2ecc71", "#e08a1e", "#6a51a3")


def iter_colour(ds, it):
    """Stable colour per iteration, by position — iteration numbers are data, not constants."""
    return ITER_PALETTE[list(ds.iters).index(it) % len(ITER_PALETTE)]
SPACING = 33.0
# mask radii to sweep, in units of the study's reference radius (42.96 A = 6 px natively)
RADIUS_FACTORS = (1.0, 4 / 3, 5 / 3, 2.0, 8 / 3)


def masks_for(ds):
    """(label, mask) from no mask through progressively looser spheres."""
    out = [("no mask", np.ones((ds.box,) * 3))]
    for f in reversed(RADIUS_FACTORS):
        r_A = ds.mask_radius_A * f
        out.append((f"sphere r = {r_A:.0f} Å", ds.mask(radius_A=r_A)))
    return out


def fig_unmasked(ds, maps, repeats, outdir, results):
    n = ds.signal_max_shell
    x = np.arange(1, n + 1) / ds.extent_A
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    ones = np.ones((ds.box,) * 3)
    ref_mask = ds.mask()

    # ---- (a) the unmasked FSC against the radial power spectrum ---------------------
    ax, axp = axes[0, 0], axes[0, 0].twinx()
    for it in ds.iters:
        a, b = maps[(it, "A")], maps[(it, "B")]
        raw = fc.plain_fsc(a, b, ones)[:n]
        prof = shell_profiles(ds, a, b, ones)
        # DC shell is meaningless for mean-zero maps (+/-1); start at shell 2
        ax.plot(x[1:], raw[1:], color=iter_colour(ds, it), lw=2.0, marker="o", ms=4,
                label=f"iter {it}: unmasked FSC", zorder=3)
        axp.semilogy(x[1:], prof["P"][1:n], color=iter_colour(ds, it), lw=1.0, ls=":", alpha=0.6,
                     zorder=1)
        axp.set_ylim(prof["P"][1:n].max() * 1e-5, prof["P"][1:n].max() * 5)
        results[f"iter_{it}"] = {"unmasked_fsc": raw.tolist(),
                                 "unmasked_power": prof["P"][:n].tolist()}
    trough = int(np.argmin(shell_profiles(ds, maps[(ds.iters[0], "A")],
                                          maps[(ds.iters[0], "B")], ones)["P"][2:6]) + 3)
    ax.axvspan(2.5 / ds.extent_A, 5.5 / ds.extent_A, color="0.85", zorder=0)
    ax.annotate("power trough", (4 / ds.extent_A, 1.0), fontsize=8, color="0.35", ha="center",
                va="top")
    ax.axvline(1.0 / SPACING, color="0.45", lw=1.0)
    ax.annotate(f" {SPACING:.0f} Å lattice", (1.0 / SPACING, 0.72), fontsize=8,
                color="0.35")
    axp.set_ylabel("radial power (dotted)", fontsize=9, color="0.4")
    ax.set_title("(a) the INTRINSIC dip: unmasked FSC, no correction of any kind",
                 fontsize=10)
    ax.set_ylabel("FSC")

    # ---- (b) unmasked -> progressively tighter masks ---------------------------------
    ax = axes[0, 1]
    it = ds.iters[-1]
    a, b = maps[(it, "A")], maps[(it, "B")]
    cmap = plt.get_cmap("viridis")
    variants = masks_for(ds)
    table = []
    for i, (label, m) in enumerate(variants):
        curve = fc.plain_fsc(a, b, m)[:n]
        ax.plot(x[1:], curve[1:], color=cmap(i / (len(variants) - 1)), lw=1.8,
                marker="o", ms=3.5, label=label)
        table.append({"mask": label, "fsc_at_trough_shell": float(curve[trough - 1]),
                      "fsc_curve": curve.tolist()})
    ax.set_title(f"(b) iter {it}: the same dip as the mask is tightened\n"
                 "(uncorrected FSC — masking averages neighbouring shells together)",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")

    # ---- (c) the control: shipped boundary with and without a mask --------------------
    ax = axes[1, 0]
    ctrl = {}
    for tag, m, style in (("no mask", ones, dict(ls="--", lw=1.8)),
                          ("with mask", ref_mask, dict(ls="-", lw=2.2))):
        r = fc.fsc_phase_randomized(a, b, m, SHIPPED_CUTOFF, repeats, "stock", seed=1)
        ax.plot(x[1:], r["corr_fsc"][1:n], color="#c0392b" if tag == "with mask" else "#555555",
                marker="o", ms=4, label=f"shipped correction, {tag}", **style)
        ax.plot(x[1:], r["mean_rfsc"][1:n], color="#e08a1e", lw=1.0,
                ls=":" if tag == "no mask" else "-.", alpha=0.9,
                label=f"phase-randomised FSC, {tag}")
        ctrl[tag] = {
            "corr_at_cutoff_shell": float(r["corr_fsc"][SHIPPED_CUTOFF - 1]),
            "fsc_at_cutoff_shell": float(r["fsc"][SHIPPED_CUTOFF - 1]),
            "rfsc_at_cutoff_shell": float(r["mean_rfsc"][SHIPPED_CUTOFF - 1]),
            "denominator": float(1 - r["mean_rfsc"][SHIPPED_CUTOFF - 1]),
            "numerator": float(r["fsc"][SHIPPED_CUTOFF - 1]
                               - r["mean_rfsc"][SHIPPED_CUTOFF - 1]),
        }
    ax.axvline(SHIPPED_CUTOFF / ds.extent_A, color="0.4", lw=0.9)
    ax.annotate(f" cutoff shell {SHIPPED_CUTOFF}", (SHIPPED_CUTOFF / ds.extent_A, 0.72),
                fontsize=8, color="0.35")
    ax.set_title(f"(c) iter {it}: the ARTEFACT, with and without a mask\n"
                 "no mask → rFSC = FSC exactly at the cutoff shell → corrected = exactly 0",
                 fontsize=10)
    ax.set_ylabel("FSC")
    ax.legend(fontsize=7.5, loc="lower left")

    # ---- (d) dip depth vs mask radius -------------------------------------------------
    ax = axes[1, 1]
    radii, intrinsic, artefact = [], [], []
    nomask = {}
    for label, m in variants:
        curve = fc.plain_fsc(a, b, m)[:n]
        rr = fc.fsc_phase_randomized(a, b, m, SHIPPED_CUTOFF, repeats, "stock", seed=1)
        if label == "no mask":
            nomask = {"intrinsic": float(curve[trough - 1]),
                      "artefact": float(rr["corr_fsc"][SHIPPED_CUTOFF - 1])}
            continue
        radii.append(float(label.split("=")[1].split("Å")[0]))
        intrinsic.append(curve[trough - 1])
        artefact.append(rr["corr_fsc"][SHIPPED_CUTOFF - 1])
    order = np.argsort(radii)
    radii = np.array(radii)[order]
    ax.plot(radii, np.array(intrinsic)[order], color="#1f6fb4", lw=2.0, marker="o",
            label=f"uncorrected FSC at the trough shell ({ds.res_of_shell(trough):.0f} Å)")
    ax.plot(radii, np.array(artefact)[order], color="#c0392b", lw=2.0, marker="s",
            label=f"shipped corrected FSC at the cutoff shell "
                  f"({ds.res_of_shell(SHIPPED_CUTOFF):.0f} Å)")
    ax.axhline(nomask["intrinsic"], color="#1f6fb4", lw=1.2, ls=":")
    ax.annotate(f"no mask: {nomask['intrinsic']:.2f}", (radii[0], nomask["intrinsic"]),
                xytext=(2, 4), textcoords="offset points", fontsize=7.5, color="#1f6fb4")
    ax.axhline(nomask["artefact"], color="#c0392b", lw=1.2, ls=":")
    ax.annotate(f"no mask: {abs(nomask['artefact']):.2f} (exactly 0)",
                (radii[0], nomask["artefact"]), xytext=(2, 5), textcoords="offset points",
                fontsize=7.5, color="#c0392b")
    ax.axhline(0.143, color="0.6", lw=0.8, ls="--")
    ax.axhline(0, color="0.4", lw=0.7)
    ax.set_xlabel("mask radius (Å)")
    ax.set_ylabel("FSC in that shell")
    ax.set_title("(d) how deep each dip is, vs mask radius\n"
                 "(the patched boundary leaves the cutoff shell ON the blue curve)",
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.axhline(0.143, color="0.6", lw=0.8, ls="--")
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_ylim(-0.4, 1.05)
        ax.set_xlim(0, (n + 0.4) / ds.extent_A)
        ax.set_xlabel("spatial frequency (1/Å)")
        ax.grid(alpha=0.2)
        top = ax.secondary_xaxis("top", functions=(lambda f: f, lambda f: f))
        labels = [r for r in (200, 100, 50, 33, 25, 20, 16) if r >= ds.nyquist_A]
        top.set_xticks([1.0 / r for r in labels])
        top.set_xticklabels([str(r) for r in labels], fontsize=8)
        top.set_xlabel("resolution (Å)", fontsize=9)
    axes[0, 0].legend(fontsize=8, loc="lower left")

    fig.suptitle("Unmasked FSC: separating the specimen's own dip from the "
                 f"phase-randomisation artefact  ({ds.name}: {ds.box}³ @ "
                 f"{ds.pixelsize:.3g} Å/px, {repeats} randomisations)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(outdir, "fig14_unmasked_fsc.png"), dpi=150)
    plt.close(fig)

    results["trough_shell"] = trough
    results["trough_A"] = ds.res_of_shell(trough)
    results["mask_sweep_iter"] = it
    results["mask_sweep"] = table
    results["shipped_cutoff_control"] = ctrl
    results["dip_vs_radius"] = {"radius_A": radii.tolist(),
                                "uncorrected_at_trough": np.array(intrinsic)[order].tolist(),
                                "shipped_corrected_at_cutoff": np.array(artefact)[order].tolist(),
                                "no_mask": nomask}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    results = {"dataset": ds.describe(), "shipped_cutoff": SHIPPED_CUTOFF,
               "shipped_cutoff_A": ds.res_of_shell(SHIPPED_CUTOFF), "repeats": args.repeats}
    fig_unmasked(ds, ds.load(), args.repeats, args.out, results)
    with open(os.path.join(args.out, "unmasked_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"fig14 + unmasked_results.json -> {args.out}")


if __name__ == "__main__":
    main()
