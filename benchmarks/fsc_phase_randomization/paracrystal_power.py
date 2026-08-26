#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Shell-averaged (radial) analysis of the half-maps: where is the signal, in frequency?

The specimen is paracrystalline with a basic spacing of ~33 Å, so the map's power is not a
smooth monotonic falloff — it has a lattice peak. Per Fourier shell this measures

  P(k) = ½(⟨|A|²⟩ + ⟨|B|²⟩)     total power           (signal + noise)
  S(k) = ⟨Re A·B*⟩               cross-power           (signal only — noise is independent)
  N(k) = P(k) − S(k)             noise power
  SSNR = S/N                     per-half-map SSNR  (= FSC/(1−FSC); ×2 for the full map)

and relates it to the phase-randomisation artefact studied in ``run_fsc_study.py``: the
correction is least stable exactly where the specimen has least power.

Figures:
  fig08_power_spectra.png       radial power / signal / noise / SSNR vs spatial frequency
  fig09_lattice_evidence.png    power-spectrum central sections + real-space autocorrelation

Usage:
    python3 paracrystal_power.py [--maps <dir>] [--out <figdir>] [--spacing 33] [--label native]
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

ITER_PALETTE = ("#1f6fb4", "#c0392b", "#2ecc71", "#e08a1e", "#6a51a3")


def iter_colour(ds, it):
    """Stable colour per iteration, by position — iteration numbers are data, not constants."""
    return ITER_PALETTE[list(ds.iters).index(it) % len(ITER_PALETTE)]

AUTOCORR_BIN_A = 3.58        # radial autocorrelation bin width (= half the native pixel)


def shell_profiles(ds, a, b, mask, box=None):
    """Per-shell total power, cross-power, noise and SSNR for a half-map pair.

    ``box`` zero-pads (real space) before the transform — a finer *display* sampling of the
    same continuous spectrum; the quantitative numbers use the native box.
    """
    if box is not None and box != a.shape[0]:
        a, b = fc.pad_volume(a, box), fc.pad_volume(b, box)
        mask = fc.sphere(box, ds.mask_radius_current_px, ds.mask_sigma_current_px)
    idx, _, n = fc.shell_index(a.shape)
    fa = fc._fftn(a * mask)
    fb = fc._fftn(b * mask)
    counts = np.maximum(fc._bin_sums(np.ones(a.shape), idx, n), 1)
    P = 0.5 * (fc._bin_sums(np.abs(fa) ** 2, idx, n)
               + fc._bin_sums(np.abs(fb) ** 2, idx, n)) / counts
    S = fc._bin_sums(np.real(fa) * np.real(fb) + np.imag(fa) * np.imag(fb), idx, n) / counts
    N = P - S
    k = np.arange(1, n + 1)
    extent = a.shape[0] * (ds.extent_A / ds.box) if box else ds.extent_A
    return {"shell": k, "freq": k / extent, "P": P, "S": S, "N": N,
            "ssnr_half": S / np.maximum(N, 1e-30)}


def radial_autocorrelation(ds, vol, mask):
    """Radial profile of the autocorrelation of the masked map (real space, in Å)."""
    v = vol * mask
    v = v - v.mean()
    ac = np.fft.fftshift(np.real(fc._ifftn(np.abs(fc._fftn(v)) ** 2)))
    ac /= ac.max()
    d = fc.distance_array(v.shape) * ds.pixelsize
    # bin in ÅNGSTRÖM, not pixels: with pixel-width bins a finer grid resolves a different
    # (earlier) local maximum and the side-lobe estimate silently changes with the sampling
    edges = np.arange(0, 0.52 * ds.extent_A, AUTOCORR_BIN_A)
    r, prof = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (d >= lo) & (d < hi)
        if sel.any():
            r.append(0.5 * (lo + hi))
            prof.append(ac[sel].mean())
    return np.array(r), np.array(prof)


def peak_near(x, y, target, window):
    """Parabolic-refined local maximum of y(x) within ``target ± window``."""
    sel = np.flatnonzero(np.abs(x - target) <= window)
    if sel.size < 3:
        return float("nan"), float("nan")
    i = sel[int(np.argmax(y[sel]))]
    if i <= 0 or i >= len(x) - 1:
        return float(x[i]), float(y[i])
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    denom = (y0 - 2 * y1 + y2)
    shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    dx = x[i + 1] - x[i]
    return float(x[i] + shift * dx), float(y1)


def fig_power(ds, maps, spacing, outdir, results):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    marks = [spacing, spacing / 2, spacing / 3]
    n = ds.signal_max_shell
    mask = ds.mask()

    for it in ds.iters:
        a, b = maps[(it, "A")], maps[(it, "B")]
        native = shell_profiles(ds, a, b, mask)                     # quantitative
        # the ×4 padded display curve costs (4·box)³ — only affordable on a small box
        fine_box = 4 * ds.box if 4 * ds.box <= 256 else None
        fine = shell_profiles(ds, a, b, mask, box=fine_box) if fine_box else None
        nf = 4 * n
        c = iter_colour(ds, it)

        if fine is not None:
            axes[0, 0].semilogy(fine["freq"][:nf], fine["P"][:nf], color=c, lw=1.4, alpha=0.55)
        axes[0, 0].semilogy(native["freq"][:n], native["P"][:n], color=c, lw=2.0, marker="o",
                            ms=4, label=f"iter {it} (1-px shells)")
        axes[0, 1].semilogy(native["freq"][:n], np.maximum(native["S"][:n], 1e-6), color=c,
                            lw=2.0, marker="o", ms=4, label=f"iter {it}: signal ⟨Re A·B*⟩")
        axes[0, 1].semilogy(native["freq"][:n], np.maximum(native["N"][:n], 1e-6), color=c,
                            lw=1.2, ls="--", marker="s", ms=3, label=f"iter {it}: noise P − S")
        axes[1, 0].semilogy(native["freq"][:n], np.maximum(native["ssnr_half"][:n], 1e-3),
                            color=c, lw=2.0, marker="o", ms=4, label=f"iter {it}")
        fsc_curve = fc.plain_fsc(a, b, mask)[:n]
        axes[1, 1].plot(native["freq"][:n], fsc_curve, color=c, lw=2.0, marker="o", ms=4,
                        label=f"iter {it}: masked FSC")

        f_coarse, _ = peak_near(native["freq"][:n], native["P"][:n], 1.0 / spacing,
                                0.35 / spacing)
        f_fine = (peak_near(fine["freq"][:nf], fine["P"][:nf], 1.0 / spacing,
                            0.35 / spacing)[0] if fine is not None else float("nan"))
        P, ssnr = native["P"][:n], native["ssnr_half"][:n]
        lo, hi = ds.shell_of_res(80.0), ds.shell_of_res(40.0)      # trough search window
        pk_lo, pk_hi = ds.shell_of_res(45.0), ds.shell_of_res(24.0)  # peak search window
        tr = int(np.argmin(P[int(lo):int(hi)]) + int(lo))
        pk = int(np.argmax(P[int(pk_lo):int(pk_hi)]) + int(pk_lo))
        results[f"iter_{it}"] = {
            "shell_A": ds.res_of_shell(native["shell"][:n]).tolist(),
            "total_power": P.tolist(), "signal_power": native["S"][:n].tolist(),
            "noise_power": native["N"][:n].tolist(), "ssnr_half": ssnr.tolist(),
            "fsc_masked": fsc_curve.tolist(),
            "power_trough_shell": tr + 1, "power_trough_A": ds.res_of_shell(tr + 1),
            "power_peak_shell": pk + 1, "power_peak_A": ds.res_of_shell(pk + 1),
            "measured_lattice_spacing_A": (1.0 / f_coarse) if f_coarse == f_coarse else None,
            "measured_lattice_spacing_A_padded": ((1.0 / f_fine) if f_fine == f_fine else None),
            "spacing_estimate_note": ("_padded uses the ×4 zero-padded (finely sampled) "
                                      "spectrum and is the better estimate; the unpadded one "
                                      "is parabola-refined over 1-px shells"),
            "ssnr_at_power_trough": float(ssnr[tr]),
            "ssnr_at_lattice_peak": float(ssnr[pk]),
        }

    for ax, title, ylab in (
            (axes[0, 0], "radial power spectrum of the masked half-maps", "⟨|F|²⟩ per shell"),
            (axes[0, 1], "signal vs noise power per shell", "power"),
            (axes[1, 0], "per-half-map SSNR = S/N  (= FSC/(1−FSC))", "SSNR"),
            (axes[1, 1], "masked FSC (same shells)", "FSC")):
        for j, mk in enumerate(marks):
            ax.axvline(1.0 / mk, color="0.45", lw=1.0, ls=("-" if j == 0 else ":"))
        ax.set_xlabel("spatial frequency (1/Å)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        ax.set_xlim(0, n / ds.extent_A)
        top = ax.secondary_xaxis("top", functions=(lambda f: f, lambda f: f))
        labels = [r for r in (100, 50, 33, 25, 20, 16) if r >= ds.nyquist_A]
        top.set_xticks([1.0 / r for r in labels])
        top.set_xticklabels([str(r) for r in labels], fontsize=8)
        top.set_xlabel("resolution (Å)", fontsize=9)
    axes[1, 1].set_ylim(-0.1, 1.05)
    axes[1, 1].axhline(0.143, color="0.6", lw=0.8, ls="--")
    axes[1, 0].axhline(0.143 / (1 - 0.143), color="0.6", lw=0.8, ls="--")
    fig.suptitle(f"Where the signal is: radial (shell) analysis of the half-maps — "
                 f"paracrystalline basic spacing {spacing:.0f} Å "
                 f"({ds.name}: {ds.box}³ @ {ds.pixelsize:.3g} Å/px"
                 + ("; faint = ×4 zero-padded, display only)" if 4 * ds.box <= 256
                    else "; ×4 display padding omitted — too large at this box)"),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(outdir, "fig08_power_spectra.png"), dpi=150)
    plt.close(fig)


def fig_lattice(ds, maps, spacing, outdir, results):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    mask = ds.mask()
    for row, it in enumerate(ds.iters):
        avg = maps.get((it, "avg"))
        if avg is None:
            avg = 0.5 * (maps[(it, "A")] + maps[(it, "B")])
        # crop the power-spectrum sections to the measured band so the panel is comparable
        # across samplings (an up-sampled map is mostly empty Fourier space)
        # 2x padding sharpens the lattice spots; skip it once the box makes that too big
        pad_f = 2 if 2 * ds.box <= 256 else 1
        pad = fc.pad_volume(avg * mask, pad_f * ds.box)
        ps = np.fft.fftshift(np.abs(fc._fftn(pad)) ** 2)
        c = pad.shape[0] // 2
        half = int(1.6 * pad_f * ds.signal_max_shell)
        sl = slice(c - half, c + half + 1)
        lp = np.log10(np.maximum(ps, ps.max() * 1e-8))
        k_px = pad_f * ds.extent_A / spacing        # lattice radius in padded Fourier px
        for col, (plane, lbl) in enumerate(((lp[c][sl, sl], "kx–ky (kz=0)"),
                                            (lp[:, c][sl, sl], "kx–kz (ky=0)"))):
            ax = axes[row, col]
            ax.imshow(plane, cmap="inferno")
            th = np.linspace(0, 2 * np.pi, 400)
            ax.plot(half + k_px * np.cos(th), half + k_px * np.sin(th), color="cyan", lw=0.9)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"iter {it}: log power, {lbl}\ncyan ring = 1/{spacing:.0f} Å⁻¹",
                         fontsize=9)
        ax = axes[row, 2]
        r, prof = radial_autocorrelation(ds, avg, mask)
        ax.plot(r, prof, color="#1f6fb4", lw=1.8)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.axvline(spacing, color="0.45", lw=1.0)
        i_min = next((j for j in range(1, len(prof) - 1)
                      if prof[j] <= prof[j - 1] and prof[j] < prof[j + 1]), None)
        i_max = None
        if i_min is not None:
            i_max = next((j for j in range(i_min + 1, len(prof) - 1)
                          if prof[j] >= prof[j - 1] and prof[j] > prof[j + 1]), None)
        if i_max is not None:
            ax.plot([r[i_max]], [prof[i_max]], marker="v", color="#c0392b", ms=8)
            ax.annotate(f"first side-lobe\n≈{r[i_max]:.0f} Å (bin-sensitive)",
                        (r[i_max], prof[i_max]), xytext=(6, 8), textcoords="offset points",
                        fontsize=8, color="#c0392b")
            results[f"iter_{it}"]["autocorr_first_sidelobe_A"] = float(r[i_max])
            results[f"iter_{it}"]["autocorr_first_minimum_A"] = float(r[i_min])
            results[f"iter_{it}"]["autocorr_note"] = (
                "QUALITATIVE ONLY: the side-lobe position of a radially averaged "
                "autocorrelation sits on the shoulder of the decaying central peak and moves "
                "with the bin alignment (~1 bin = %.1f Å). Quantify the spacing from the "
                "power-spectrum peak instead." % AUTOCORR_BIN_A)
        ax.set_xlabel("radial separation (Å)")
        ax.set_ylabel("autocorrelation")
        ax.set_xlim(0, 0.5 * ds.extent_A)
        ax.set_title(f"iter {it}: radial autocorrelation of the masked map\n"
                     f"(grey line = stated {spacing:.0f} Å spacing)", fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Evidence for the paracrystalline lattice in the half-maps "
                 f"({ds.name}: {ds.box}³ @ {ds.pixelsize:.3g} Å/px)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(outdir, "fig09_lattice_evidence.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--spacing", type=float, default=33.0,
                    help="paracrystalline basic spacing in Å")
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    maps = ds.load()
    results = {"dataset": ds.describe(), "stated_spacing_A": args.spacing,
               "note": "1-px-shell numbers are from the native box; the ×4 padded curve in "
                       "fig08 is a display-only interpolation"}
    fig_power(ds, maps, args.spacing, args.out, results)
    fig_lattice(ds, maps, args.spacing, args.out, results)
    with open(os.path.join(args.out, "paracrystal_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"figures + paracrystal_results.json -> {args.out}")


if __name__ == "__main__":
    main()
