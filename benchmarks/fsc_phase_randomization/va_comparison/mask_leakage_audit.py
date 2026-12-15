#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Does the shared mask correlate the two half maps? Known-answer tests for mask-induced FSC.

A masked FSC multiplies both halves by the SAME mask m. In Fourier space that convolves each
half with M = FT(m), so correlated low-frequency content is smeared into higher shells, by a
reach set by the width of M (wide for a small sphere, with ringing for a hard edge). This
script separates what the mask creates from what the halves share, for every mask in
``va_mask_study.build_masks`` (cosine spheres R x W, the STOPGAP sphere, map-derived masks):

1. **Same mask, data independence.** One array multiplies both halves (as in RELION and the
   JS tool). Spheres take no data; for map-derived masks (built from the half-map average)
   it reports corr(m, half1 - half2), which should be ~0: a mask built from A + B is
   uncorrelated with the noise difference A - B when the halves have equal power.
2. **Null (known answer 0 everywhere).** Pairs of INDEPENDENT Gaussian noise volumes, coloured
   to each half's shell power and band-limited like the real halves, both multiplied by the
   mask. Any mean FSC away from 0 would mean the mask itself correlates the halves.
3. **Leakage (known answer 0 above an edge).** A shared signal with the measured cross-power,
   present ONLY in shells <= ``--edge`` (default 8), plus independent noise with the measured
   noise power in all band shells. The true FSC above the edge is exactly 0; whatever the
   masked FSC shows there is correlation smeared up by the mask. Reported as the "reach": the
   last shell of the contiguous run above the edge, within the band, where the masked mean FSC
   is still >= 0.143; shells past the band limit are reported separately. Shells below the edge
   show the reverse: low-FSC shells next to strong ones are filled in.
4. **Real halves.** The masked FSC at shells past the band limit (where both halves carry no
   power, so the FSC there can only be mask leakage), and the share of each shell's masked
   FSC that comes from content >= 3 shells lower (split each half at that shell, mask both
   parts, keep the low-low cross term).
5. **Mask spectrum.** The shell radius holding 90 % / 99 % of |M|^2: how far the mask spreads.
6. **Gaussian-filtered spheres** (``--gauss-sigmas-px``): the hard sphere of each radius
   convolved with a 3D Gaussian of sigma s (voxels), i.e. its spectrum multiplied by
   exp(-2 pi^2 s^2 k^2), run through the same tests beside the cosine-edged family. Each row
   also records the mean known-answer FSC over the shells where it is truly 0 (edge+1..band
   limit) and the mask's largest value on the box faces (a mask cut by the box wraps).

Usage:
    python3 mask_leakage_audit.py --set name=half1.mrc,half2.mrc [--set ...] --out <figdir>
        [--edge 8] [--draws 30] [--study-json va_mask_study.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scipy import ndimage                                        # noqa: E402
from va_mask_study import build_masks, cosine_sphere, read_map, _radius      # noqa: E402

THR = 0.143


def round_shells(n):
    return np.floor(_radius(n) + 0.5).astype(int)


class Shells:
    def __init__(self, n):
        self.n = n
        self.sh = round_shells(n)
        self.flat = self.sh.ravel()
        self.ks = np.arange(1, n // 2 + 1)

    def sums(self, v):
        return np.bincount(self.flat, v.ravel(), minlength=self.n + 2)[self.ks]

    def fsc_ft(self, A, B):
        return self.sums((A * np.conj(B)).real) / np.sqrt(self.sums(np.abs(A) ** 2) * self.sums(np.abs(B) ** 2))

    def fsc(self, a, b):
        return self.fsc_ft(np.fft.fftn(a), np.fft.fftn(b))

    def cut(self, F, kmax):
        """keep ROUND shells 1..kmax (DC removed, like STOPGAP's halves)."""
        return F * ((self.sh <= kmax) & (self.sh >= 1))


def spectra(S, a, b):
    A, B = np.fft.fftn(a), np.fft.fftn(b)
    cnt = S.sums(np.ones_like(a))
    P1, P2 = S.sums(np.abs(A) ** 2) / cnt, S.sums(np.abs(B) ** 2) / cnt
    X = S.sums((A * np.conj(B)).real) / cnt
    return P1, P2, X


def coloured(S, rng, power, kmax):
    """real Gaussian volume whose ROUND-shell mean power is `power` (index k-1), shells 1..kmax."""
    n = S.n
    F = np.fft.fftn(rng.standard_normal((n, n, n)))
    cnt = S.sums(np.ones((n, n, n)))
    p0 = S.sums(np.abs(F) ** 2) / cnt
    gain = np.zeros(n + 2)
    gain[S.ks] = np.sqrt(np.clip(power, 0, None) / np.maximum(p0, 1e-300))
    F = F * gain[np.clip(S.sh, 0, n + 1)]
    return S.cut(F, kmax)


def band_limit(P1, P2):
    rel = np.minimum(P1, P2) / max(P1.max(), P2.max())
    return int(np.max(np.nonzero(rel > 1e-8)[0]) + 1)


def mask_spread(S, m):
    M2 = np.abs(np.fft.fftn(m)) ** 2
    e = np.bincount(S.flat, M2.ravel(), minlength=S.n + 2)
    c = np.cumsum(e) / e.sum()
    return int(np.argmax(c >= 0.90)), int(np.argmax(c >= 0.99))


def reach(curve, edge, kmax):
    """last shell of the contiguous run above the edge (within the band, <= kmax) with FSC >= 0.143"""
    k = edge
    while k + 1 <= kmax and curve[k] >= THR:
        k += 1
    return k


def analyse(name, h1, h2, args, study):
    a, px = read_map(h1)
    b, _ = read_map(h2)
    n = a.shape[0]
    S = Shells(n)
    P1, P2, X = spectra(S, a, b)
    K = band_limit(P1, P2)
    edge = args.edge
    sig = np.where(S.ks <= edge, np.clip(X, 0, None), 0.0)
    noi1 = np.clip(P1 - np.clip(X, 0, None), 0, None)
    noi2 = np.clip(P2 - np.clip(X, 0, None), 0, None)
    true_leak = np.where(S.ks <= edge, sig / np.sqrt((sig + noi1) * (sig + noi2) + 1e-300), 0.0)

    rng = np.random.default_rng(args.seed)
    null_pairs, leak_pairs = [], []
    for _ in range(args.draws):
        null_pairs.append((coloured(S, rng, P1, K), coloured(S, rng, P2, K)))
        s = coloured(S, rng, sig, edge)
        leak_pairs.append((s + coloured(S, rng, noi1, K), s + coloured(S, rng, noi2, K)))
    to_real = lambda F: np.real(np.fft.ifftn(F))
    null_pairs = [(to_real(x), to_real(y)) for x, y in null_pairs]
    leak_pairs = [(to_real(x), to_real(y)) for x, y in leak_pairs]

    # sanity: the unmasked leakage surrogate reproduces its known FSC
    unm = np.mean([S.fsc(x, y) for x, y in leak_pairs], axis=0)

    A, B = np.fft.fftn(a), np.fft.fftn(b)
    st = {r["mask"]: r for r in (study or {}).get("masks", [])}
    rows = []
    masks = build_masks(n, px, 0.5 * (a + b))
    for R in (43.0, 57.0, 72.0, 86.0, 100.0):
        hard = cosine_sphere(n, px, R, 0.0)
        for sg in args.gauss_sigmas_px:
            masks.append((f"gsph_R{R:.0f}_G{sg:g}px", "gauss_sphere", {"radius_A": R, "sigma_px": sg},
                          ndimage.gaussian_filter(hard, sg, mode="constant")))
    for mname, kind, params, m in masks:
        d = (a - b)[m > 0]
        mc = m[m > 0]
        corr_md = float(np.corrcoef(mc, d)[0, 1]) if kind not in ("sphere", "stopgap", "gauss_sphere") and mc.std() > 0 else 0.0
        faces = float(max(
            np.abs(m[0]).max(), np.abs(m[-1]).max(), np.abs(m[:, 0]).max(), np.abs(m[:, -1]).max(),
            np.abs(m[:, :, 0]).max(), np.abs(m[:, :, -1]).max()))
        nul = np.array([S.fsc(m * x, m * y) for x, y in null_pairs])
        lk = np.array([S.fsc(m * x, m * y) for x, y in leak_pairs])
        real = S.fsc(m * a, m * b)
        # share of the real masked FSC at shell j from content >= 3 shells lower
        MA, MB = np.fft.fftn(m * a), np.fft.fftn(m * b)
        den = np.sqrt(S.sums(np.abs(MA) ** 2) * S.sums(np.abs(MB) ** 2))
        far = np.full(n // 2, np.nan)
        for j in S.ks:
            if j - 3 < 1:
                continue
            la = np.fft.fftn(m * to_real(S.cut(A, j - 3)))
            lb = np.fft.fftn(m * to_real(S.cut(B, j - 3)))
            far[j - 1] = S.sums((la * np.conj(lb)).real)[j - 1] / den[j - 1]
        s90, s99 = mask_spread(S, m)
        sr = st.get(mname, {}).get("curves", {})
        rows.append({
            "mask": mname, "kind": kind, "params": params,
            "fraction_inside": float((m > 0.5).mean()),
            "same_array_both_halves": True,
            "corr_mask_vs_half_difference": corr_md,
            "mask_spectrum_shell_90": s90, "mask_spectrum_shell_99": s99,
            "null_mean": nul.mean(0).tolist(), "null_sd": nul.std(0).tolist(),
            "null_max_abs_mean": float(np.max(np.abs(nul.mean(0)[:K]))),
            "leak_mean": lk.mean(0).tolist(), "leak_reach_shell": reach(lk.mean(0), edge, K),
            "leak_beyond_band": lk.mean(0)[K:].tolist(),
            "leak_in_band_mean": float(lk.mean(0)[edge:K].mean()),
            "dip_fill_mean_error": float(np.mean(lk.mean(0)[1:edge] - true_leak[1:edge])),
            "mask_on_box_faces": faces,
            "leak_dip_fill": {"true": true_leak[:edge].tolist(), "masked": lk.mean(0)[:edge].tolist()},
            "real_masked": real.tolist(),
            "real_far_share": far.tolist(),
            "real_beyond_band": real[K:].tolist(),
            "study_random": sr.get("random"), "study_corrected": sr.get("corrected"),
        })
    return {"name": name, "box": n, "pixel_A": px, "band_limit_shell": K, "edge_shell": edge,
            "draws": args.draws, "leak_true": true_leak.tolist(), "leak_unmasked_mean": unm.tolist(),
            "masks": rows}


def figure(rec, out):
    K, E, n = rec["band_limit_shell"], rec["edge_shell"], rec["box"]
    ks = np.arange(1, n // 2 + 1)
    sph = [r for r in rec["masks"] if r["kind"] == "sphere"]
    Rs = sorted({r["params"]["radius_A"] for r in sph})
    Ws = sorted({r["params"]["edge_A"] for r in sph})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(Rs)))
    for R, c in zip(Rs, cols):
        r = next(x for x in sph if x["params"] == {"radius_A": R, "edge_A": 6.0})
        ax[0].plot(ks, r["leak_mean"], "o-", ms=3, color=c, label=f"R {R:.0f} Å, 6 Å edge")
        ax[2].plot(ks, r["real_masked"], "o-", ms=3, color=c, label=f"R {R:.0f} Å")
        ax[2].plot(ks, r["real_far_share"], "--", lw=1, color=c)
    ax[0].plot(ks, rec["leak_true"], "k-", lw=2, label="true FSC (unmasked surrogate)")
    for a_ in (ax[0], ax[2]):
        a_.axhline(THR, color="grey", ls=":", lw=0.8)
        a_.axvline(E + 0.5, color="#c0392b", ls="--", lw=0.8)
        a_.axvline(K + 0.5, color="black", ls="--", lw=0.8)
        a_.set_xlabel("shell")
    ax[0].set_title(f"known answer: shared signal only in shells ≤ {E}; masked FSC above is leakage", fontsize=8)
    ax[0].set_ylabel("masked FSC (mean of draws)")
    ax[0].legend(fontsize=6)
    ax[2].set_title(f"{rec['name']} real halves: masked FSC (solid) and the part from ≥3 shells lower (dashed);\n"
                    f"band limit shell {K} (black)", fontsize=8)
    ax[2].legend(fontsize=6)
    img = np.array([[next(x for x in sph if x["params"] == {"radius_A": R, "edge_A": W})["leak_reach_shell"]
                     for W in Ws] for R in Rs])
    im = ax[1].imshow(img, origin="lower", cmap="magma", aspect="auto", vmin=E, vmax=K)
    for i in range(len(Rs)):
        for j in range(len(Ws)):
            ax[1].text(j, i, str(img[i, j]), ha="center", va="center", color="w" if img[i, j] < (E + K) / 2 else "k", fontsize=8)
    ax[1].set_xticks(range(len(Ws)), [f"{w:.0f}" for w in Ws])
    ax[1].set_yticks(range(len(Rs)), [f"{r:.0f}" for r in Rs])
    ax[1].set_xlabel("cosine edge (Å)")
    ax[1].set_ylabel("sphere radius (Å)")
    ax[1].set_title(f"leakage reach in band: last shell of the run ≥ 0.143 above the true edge {E} (max {K})", fontsize=8)
    fig.colorbar(im, ax=ax[1])
    fig.tight_layout()
    p = os.path.join(out, f"mask_leakage_{rec['name']}.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def figure_gauss(rec, out):
    K, E, n = rec["band_limit_shell"], rec["edge_shell"], rec["box"]
    ks = np.arange(1, n // 2 + 1)
    cos = [r for r in rec["masks"] if r["kind"] == "sphere"]
    gau = [r for r in rec["masks"] if r["kind"] == "gauss_sphere"]
    if not gau:
        return None
    Rs = sorted({r["params"]["radius_A"] for r in cos})
    Ws = sorted({r["params"]["edge_A"] for r in cos})
    Gs = sorted({r["params"]["sigma_px"] for r in gau})
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    vmax = max(r["leak_in_band_mean"] for r in cos + gau)
    for a_, fam, cols, key, lab in ((ax[0], cos, Ws, "edge_A", "cosine edge (Å)"),
                                    (ax[1], gau, Gs, "sigma_px", f"Gaussian σ (px; 1 px = {rec['pixel_A']:.2f} Å)")):
        img = np.array([[next(x for x in fam if x["params"]["radius_A"] == R and x["params"][key] == c)["leak_in_band_mean"]
                         for c in cols] for R in Rs])
        im = a_.imshow(img, origin="lower", cmap="magma", aspect="auto", vmin=0, vmax=vmax)
        for i in range(len(Rs)):
            for j in range(len(cols)):
                a_.text(j, i, f"{img[i, j]:.2f}", ha="center", va="center",
                        color="w" if img[i, j] < vmax / 2 else "k", fontsize=8)
        a_.set_xticks(range(len(cols)), [f"{c:g}" for c in cols])
        a_.set_yticks(range(len(Rs)), [f"{r:.0f}" for r in Rs])
        a_.set_xlabel(lab)
        a_.set_ylabel("sphere radius (Å)")
        a_.set_title(f"mean known-answer FSC, shells {E + 1}–{K} (true 0)", fontsize=8)
        fig.colorbar(im, ax=a_)
    for fam, mk, c in ((cos, "o", "#2980b9"), (gau, "s", "#e67e22")):
        ax[2].scatter([r["mask_spectrum_shell_99"] for r in fam], [r["leak_in_band_mean"] for r in fam],
                      marker=mk, color=c, s=18, label="cosine-edged" if fam is cos else "Gaussian-filtered")
    sg = [r for r in rec["masks"] if r["kind"] == "stopgap"]
    if sg:
        ax[2].scatter([sg[0]["mask_spectrum_shell_99"]], [sg[0]["leak_in_band_mean"]], marker="*", s=80,
                      color="k", label="STOPGAP sphere")
    ax[2].set_xlabel("shell holding 99 % of |FT(mask)|²")
    ax[2].set_ylabel(f"mean false FSC, shells {E + 1}–{K}")
    ax[2].legend(fontsize=7)
    ax[2].set_title("leakage tracks the mask's spectral width", fontsize=8)
    R0 = 72.0
    colg = plt.cm.plasma(np.linspace(0, 0.85, len(Gs)))
    for g, c in zip(Gs, colg):
        r = next(x for x in gau if x["params"] == {"radius_A": R0, "sigma_px": g})
        ax[3].plot(ks, r["leak_mean"], "o-", ms=3, color=c, label=f"σ {g:g} px")
    r = next(x for x in cos if x["params"] == {"radius_A": R0, "edge_A": 0.0})
    ax[3].plot(ks, r["leak_mean"], "--", color="grey", label="hard edge")
    ax[3].plot(ks, rec["leak_true"], "k-", lw=2, label="true FSC")
    ax[3].axhline(THR, color="grey", ls=":", lw=0.8)
    ax[3].axvline(E + 0.5, color="#c0392b", ls="--", lw=0.8)
    ax[3].axvline(K + 0.5, color="black", ls="--", lw=0.8)
    ax[3].set_xlabel("shell")
    ax[3].set_title(f"{rec['name']}: known answer, R {R0:.0f} Å, Gaussian-filtered", fontsize=8)
    ax[3].legend(fontsize=6)
    fig.tight_layout()
    p = os.path.join(out, f"mask_leakage_gauss_{rec['name']}.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def tables(recs):
    L = ["# Mask leakage audit", "",
         "Generated by `mask_leakage_audit.py`. Shells are ROUND shells of the box; 'beyond band' = shells past the "
         "last one where both halves carry power. One mask array multiplies both halves in every row.", ""]
    for rec in recs:
        K, E = rec["band_limit_shell"], rec["edge_shell"]
        unm = np.array(rec["leak_unmasked_mean"])
        L += [f"## {rec['name']} (box {rec['box']}, {rec['pixel_A']:.2f} Å/px; band limit shell {K}; {rec['draws']} draws)", "",
              f"Sanity: unmasked leakage surrogate above shell {E}: max |mean FSC| = {np.max(np.abs(unm[E:K])):.3f} (true 0).", "",
              "| mask | inside | corr(mask, A−B) | |M|² 90/99 % shell | null max |mean| | leakage reach (true edge "
              f"{E}, in band) | known-answer leak, shells {K + 1}..{rec['box'] // 2} | real masked FSC, shells {K + 1}..{rec['box'] // 2} | share from ≥3 shells lower, shells {K + 1}.. | "
              "study phase-rand. null, same shells | mean known-answer FSC, shells "
              f"{E + 1}..{K} (true 0) | dip fill (masked − true, shells 2..{E}) | mask on box faces |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rec["masks"]:
            sr = r["study_random"]
            srt = " ".join(f"{x:+.2f}" for x in sr[K:]) if sr else "–"
            far = np.array(r["real_far_share"])[K:]
            L.append(f"| {r['mask']} | {r['fraction_inside']:.3f} | {r['corr_mask_vs_half_difference']:+.3f} | "
                     f"{r['mask_spectrum_shell_90']}/{r['mask_spectrum_shell_99']} | {r['null_max_abs_mean']:.3f} | "
                     f"{r['leak_reach_shell']} | " + " ".join(f"{x:+.2f}" for x in r["leak_beyond_band"]) + " | "
                     + " ".join(f"{x:+.2f}" for x in r["real_beyond_band"]) + " | "
                     + " ".join(f"{x:+.2f}" for x in far) + f" | {srt} | {r['leak_in_band_mean']:+.3f} | "
                     f"{r['dip_fill_mean_error']:+.3f} | {r['mask_on_box_faces']:.3f} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=half1.mrc,half2.mrc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--edge", type=int, default=8, help="shared signal only in shells <= edge")
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gauss-sigmas-px", type=float, nargs="*", default=[0.5, 1.0, 1.5, 2.0, 3.0],
                    help="Gaussian-filtered sphere family: sigma in voxels (empty to skip)")
    ap.add_argument("--study-json", default=None, help="va_mask_study.json: adds its phase-randomised null")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    study = {}
    if args.study_json:
        study = {r["name"]: r for r in json.load(open(args.study_json))}
    recs = []
    for s in args.set:
        name, pair = s.split("=", 1)
        h1, h2 = pair.split(",")
        rec = analyse(name, h1, h2, args, study.get(name))
        rec["figure"] = figure(rec, args.out)
        rec["figure_gauss"] = figure_gauss(rec, args.out)
        recs.append(rec)
        print(f"{name}: band limit {rec['band_limit_shell']}; reach per sphere R (W=6): " +
              ", ".join(f"{r['params']['radius_A']:.0f}->{r['leak_reach_shell']}" for r in rec["masks"]
                        if r["kind"] == "sphere" and r["params"]["edge_A"] == 6.0))
    with open(os.path.join(args.out, "mask_leakage_audit.json"), "w") as fh:
        json.dump(recs, fh, indent=1)
    with open(os.path.join(args.out, "MASK_LEAKAGE_TABLES.md"), "w") as fh:
        fh.write(tables(recs))


if __name__ == "__main__":
    main()
