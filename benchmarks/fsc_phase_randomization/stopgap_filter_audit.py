#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Are STOPGAP's reference half maps filtered? Audit against the filter the code applies.

STOPGAP's ``final_average.m`` writes each half map (``ref_A_<iter>``, ``ref_B_<iter>``) straight
after ``fourier_reweight_averages``, which computes

    ref = real(ifftn(fftn(ref .* cube_mask) .* wfilt .* lpf))
    lpf = calculate_3d_bandpass_filter(boxsize, floor(boxsize/2) - 4, 2, 0, 0)

i.e. a Gaussian roll-off low-pass at ``box/2 − 4`` Fourier pixels (sigma 2, truncated where it
falls below e^-2), times a ``hp_rad = 0`` "high-pass" whose value at radius 0 is 1. The
band-pass is ``lpf − hpf``, so the DC term (the map's mean) is set to zero. The full map
``ref_<iter>`` is in addition FOM-weighted (``apply_fom_weighting``: sqrt(2|FSC|/(1+|FSC|))).
Each particle is also low-passed during averaging by a hard sphere of radius ``box/2 − 1``
(``parallel_average.m``, "to prevent rotation artifacts").

This script builds that filter with the port (``stopgap_py.filters.bandpass.bandpass_3d``) and
compares it, shell by shell, with what the half maps actually contain:
  - the shell beyond which the filter is zero, vs the last shell that carries power;
  - the filter's DC gain, vs each map's DC term (its sum) and the sign agreement of the two
    halves' DC terms (opposite signs make relion_postprocess write an all-zero map).

Usage:
    python3 stopgap_filter_audit.py --set name=half1.mrc,half2.mrc [--set ...] --out <figdir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from stopgap_py.filters.bandpass import bandpass_3d       # noqa: E402


def to_np(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def read_map(path):
    with mrcfile.open(path, permissive=True) as m:
        return m.data.astype(np.float64), float(m.voxel_size.x)


def round_shells(n):
    k = np.fft.fftfreq(n) * n
    r = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    return np.floor(r + 0.5).astype(int)


def shell_mean(values, sh, n):
    cnt = np.bincount(sh.ravel(), minlength=n)
    return np.bincount(sh.ravel(), values.ravel(), minlength=n) / np.maximum(cnt, 1)


def audit(name, h1, h2):
    a, px = read_map(h1)
    b, _ = read_map(h2)
    n = a.shape[0]
    lp_rad = n // 2 - 4
    # already ifftshifted (numpy fftn order), exactly as final_average.m multiplies it in
    with np.errstate(divide="ignore", invalid="ignore"):     # hp_sigma = 0: (d - 0)/0 -> inf -> exp(-inf) = 0
        filt = to_np(bandpass_3d(n, lp_rad, 2, 0, 0)).astype(np.float64)
    sh = round_shells(n)
    ks = np.arange(0, n // 2 + 1)
    gain = shell_mean(filt, sh, n)[ks]
    gmin = np.array([filt[sh == k].min() for k in ks])
    gmx = np.array([filt[sh == k].max() for k in ks])
    nonzero = [int(k) for k in ks if gmx[k] > 0]
    P = []
    for v in (a, b):
        F = np.fft.fftn(v)
        P.append(shell_mean(np.abs(F) ** 2, sh, n)[ks])
    P = np.array(P)
    rel = P / P[:, 1:].max(axis=1, keepdims=True)
    last_power = [int(max(k for k in ks[1:] if rel[i, k] > 1e-8)) for i in range(2)]
    L = n * px
    dc = [float(a.sum()), float(b.sum())]
    # Where the profile actually ends: STOPGAP evaluates the Gaussian edge at INTEGER radii only
    # (sg_bandpass_filter_1d), zeroes values < e^-2 there, then pchip-interpolates that 1D profile
    # onto the 3D grid and thresholds at e^-2 again. The cut-off is where the interpolant drops below
    # e^-2, not where the continuous Gaussian does.
    from scipy.interpolate import PchipInterpolator
    from stopgap_py.filters.bandpass import bandpass_1d
    radius = int(np.ceil(n / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        prof = bandpass_1d(radius, lp_rad, 2, 0, 0)
    rr = np.linspace(0, radius, 200001)
    vals = PchipInterpolator(np.arange(radius + 1), prof, extrapolate=False)(rr)
    above = rr[(vals > np.exp(-2)) & (rr > 0)]
    cut_interp = float(above.max())
    cut_gauss = float(lp_rad + 2 * np.sqrt(2))                 # continuous Gaussian at e^-2
    rec = {
        "name": name, "box": n, "pixel_A": px,
        "profile_at_integer_radii": [float(x) for x in prof],
        "cutoff_radius_interpolated_px": cut_interp,
        "cutoff_radius_continuous_gaussian_px": cut_gauss,
        "final_average_lowpass": {"lp_rad_px": lp_rad, "lp_sigma_px": 2, "hp_rad": 0, "hp_sigma": 0},
        "filter_dc_gain": float(filt[0, 0, 0]),
        "filter_shell_mean_gain": gain.tolist(), "filter_shell_min": gmin.tolist(), "filter_shell_max": gmx.tolist(),
        "filter_last_nonzero_shell": max(nonzero), "filter_last_nonzero_A": float(L / max(nonzero)),
        "maps_last_shell_with_power": last_power,
        "maps_last_shell_with_power_A": [float(L / k) for k in last_power],
        "maps_power_rel": rel.tolist(),
        "dc_terms": dc, "dc_opposite_signs": bool(dc[0] * dc[1] < 0),
        "dc_relative_to_l1": [float(abs(x) / np.abs(v).sum()) for x, v in zip(dc, (a, b))],
        "particle_lowpass_sphere_radius_px": n // 2 - 1,
    }
    return rec, filt, sh


def figure(rec, out):
    n, px = rec["box"], rec["pixel_A"]
    ks = np.arange(0, n // 2 + 1)
    f = ks / (n * px)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(f, rec["filter_shell_mean_gain"], "o-", color="#2c3e50", label="STOPGAP final-average low-pass (mean gain per shell)")
    ax[0].fill_between(f, rec["filter_shell_min"], rec["filter_shell_max"], color="#2c3e50", alpha=0.15, label="min–max within shell")
    ax[0].axvline(rec["filter_last_nonzero_shell"] / (n * px), color="#c0392b", ls="--", lw=1,
                  label=f"filter zero beyond shell {rec['filter_last_nonzero_shell']} ({rec['filter_last_nonzero_A']:.1f} Å)")
    ax[0].set_xlabel("spatial frequency (1/Å)")
    ax[0].set_ylabel("filter gain")
    ax[0].set_title(f"lp_rad = box/2 − 4 = {rec['final_average_lowpass']['lp_rad_px']} px, σ = 2; DC gain = {rec['filter_dc_gain']:.0f}", fontsize=9)
    ax[0].legend(fontsize=7)
    rel = np.array(rec["maps_power_rel"])
    for i, c in enumerate(("#2980b9", "#e67e22")):
        ax[1].semilogy(f[1:], np.clip(rel[i, 1:], 1e-20, None), "o-", ms=3, color=c, label=f"half {i + 1}")
    ax[1].axvline(rec["filter_last_nonzero_shell"] / (n * px), color="#c0392b", ls="--", lw=1)
    ax[1].axhline(1e-8, color="grey", ls=":", lw=0.8)
    ax[1].set_xlabel("spatial frequency (1/Å)")
    ax[1].set_ylabel("shell power / max")
    ax[1].set_title(f"{rec['name']}: power vanishes beyond shell {rec['maps_last_shell_with_power']}; "
                    f"DC terms {rec['dc_terms'][0]:+.1e}, {rec['dc_terms'][1]:+.1e}", fontsize=9)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(out, f"stopgap_filter_{rec['name']}.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=half1.mrc,half2.mrc")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    recs = []
    for s in args.set:
        name, pair = s.split("=", 1)
        h1, h2 = pair.split(",")
        rec, _, _ = audit(name, h1, h2)
        rec["figure"] = figure(rec, args.out)
        recs.append(rec)
        print(f"{name}: filter zero beyond shell {rec['filter_last_nonzero_shell']} ({rec['filter_last_nonzero_A']:.1f} Å); "
              f"maps carry power to shell {rec['maps_last_shell_with_power']}; filter DC gain {rec['filter_dc_gain']:.0f}; "
              f"DC terms {rec['dc_terms'][0]:+.2e} {rec['dc_terms'][1]:+.2e} (opposite: {rec['dc_opposite_signs']})")
        print("   mean gain per shell 0..: " + " ".join(f"{g:.2f}" for g in rec["filter_shell_mean_gain"]))
        print(f"   cut-off radius: interpolated profile {rec['cutoff_radius_interpolated_px']:.3f} px "
              f"(continuous Gaussian would be {rec['cutoff_radius_continuous_gaussian_px']:.3f} px); "
              f"integer profile 12..16: " + " ".join(f"{x:.3f}" for x in rec["profile_at_integer_radii"][12:17]))
    with open(os.path.join(args.out, "stopgap_filter_audit.json"), "w") as fh:
        json.dump(recs, fh, indent=1)


if __name__ == "__main__":
    main()
