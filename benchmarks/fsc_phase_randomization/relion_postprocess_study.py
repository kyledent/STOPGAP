#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""relion_postprocess on STOPGAP half maps: its FSC, its output maps, and the flags that matter.

For each half-map set (``--set name=half1.mrc,half2.mrc``, repeatable) this runs
``relion_postprocess`` under a matrix of options and records three things:

1. **FSC.** RELION's unmasked, masked, phase-randomised and corrected curves from
   ``postprocess.star``. The unmasked curve is compared with our implementation (numpy ROUND
   shells, kx >= 0 half-space, the convention RELION also uses) and, when ``--va-json`` is
   given, with EMDB VA's curve from ``va_mask_study.json``.
2. **What it decided.** From stdout: the reported resolution, the randomisation point, the
   B-factor, the low-pass and every WARNING.
3. **What it wrote.** Statistics of ``postprocess.mrc`` / ``_masked.mrc``:
   - its fraction of exact zeros and any NaNs;
   - its std relative to the half-map average;
   - its correlation with that average;
   - the last Fourier shell it keeps (the shell beyond which all power is zero).

**The dark-output mechanism this tests.** RELION's FSC at shell 0 is the correlation of the two
DC terms, i.e. of one number per map, so it is +1 or −1. Half maps normalised to zero mean have
DC terms that are float round-off of random sign. When the two signs differ, FSC(0) = −1 and:
  - ``applyFscWeighting`` stops at shell 0 (first FSC < 1e-4) and zeroes every shell, so the
    output map is a constant (blank);
  - the resolution loop also breaks at shell 0, so the reported resolution is the initial
    999 Å.
Only the curve that is actually used matters. Masked runs use the masked FSC, whose FSC(0) is
the correlation of the masked sums, unless RELION rejects the mask (no ``--force_mask``) and
falls back to the unmasked curve. A ``dcfix`` variant adds the same constant to both halves
before running (``--dc-offset`` × the half-map std). This gives the two DC terms the same sign
without changing any other Fourier coefficient, which isolates the mechanism.

Usage:
    python3 relion_postprocess_study.py --set a=<h1>,<h2> [--set ...] --out <figdir> \\
        --work <scratch> [--relion relion_postprocess] [--mask-radius-A 86 --mask-edge-A 6] \\
        [--va-json <va_mask_study.json>]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import relion_fsc                                                     # noqa: E402  (STAR reader)

F = relion_fsc.FSC_FIELDS


def read_map(path):
    with mrcfile.open(path, permissive=True) as m:
        return m.data.astype(np.float64), float(m.voxel_size.x)


def write_map(path, vol, px):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(vol.astype(np.float32))
        m.voxel_size = px


def cosine_sphere(n, px, radius_A, edge_A):
    c = n // 2
    z, y, x = np.indices((n, n, n))
    d = np.sqrt((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2) * px
    m = (d <= radius_A).astype(float)
    e = (d > radius_A) & (d < radius_A + edge_A)
    m[e] = 0.5 * (1 + np.cos(np.pi * (d[e] - radius_A) / edge_A))
    return m


def fsc_round(a, b):
    """Unmasked FSC, ROUND shells over the kx >= 0 half-space (RELION's and our convention),
    shells 0..n/2 — including shell 0, the DC term, exactly as RELION evaluates it."""
    n = a.shape[0]
    A, B = np.fft.rfftn(a), np.fft.rfftn(b)
    kz = np.fft.fftfreq(n) * n
    kx = np.arange(n // 2 + 1)
    r = np.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    sh = np.floor(r + 0.5).astype(int).ravel()
    num = np.bincount(sh, (A * np.conj(B)).real.ravel())
    d1 = np.bincount(sh, (np.abs(A) ** 2).ravel())
    d2 = np.bincount(sh, (np.abs(B) ** 2).ravel())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (num / np.sqrt(d1 * d2))[: n // 2 + 1]


def last_shell_with_power(vol, rel=1e-6):
    """Highest ROUND shell whose mean |F|² exceeds ``rel`` × the largest non-DC shell."""
    n = vol.shape[0]
    Fv = np.fft.fftn(vol)
    k = np.fft.fftfreq(n) * n
    r = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    sh = np.floor(r + 0.5).astype(int).ravel()
    P = np.bincount(sh, (np.abs(Fv) ** 2).ravel()) / np.maximum(np.bincount(sh), 1)
    ref = P[1:n // 2 + 1].max()
    if ref <= 0:
        return 0
    keep = [s for s in range(1, n // 2 + 1) if P[s] > rel * ref]
    return max(keep) if keep else 0


def map_stats(path, avg):
    if not os.path.exists(path):
        return None
    v, _ = read_map(path)
    finite = np.isfinite(v)
    out = {"nan_or_inf": int((~finite).sum()), "mean": float(np.nanmean(v)),
           "std": float(np.nanstd(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
           "fraction_exact_zero": float((v == 0).mean()),
           "std_over_input_avg_std": float(np.nanstd(v) / avg.std())}
    if out["std"] > 0 and finite.all():
        out["corr_with_input_avg"] = float(np.corrcoef(v.ravel(), avg.ravel())[0, 1])
        out["last_shell_with_power"] = last_shell_with_power(v)
    else:
        out["corr_with_input_avg"] = None
        out["last_shell_with_power"] = 0
    return out


def parse_stdout(text):
    d = {"warnings": [], "final_resolution_A": None, "randomise_from_A": None,
         "bfactor": None, "low_pass_A": None, "fit_slope": None}
    for line in text.splitlines():
        t = line.strip()
        if "WARNING" in t:
            d["warnings"].append(t)
        if "FINAL RESOLUTION" in t:
            nums = [x for x in t.replace("(", " ").replace(")", " ").split()
                    if x.replace(".", "", 1).replace("-", "", 1).isdigit()]
            d["final_resolution_A"] = float(nums[0]) if nums else None
        if "randomize phases beyond" in t:
            d["randomise_from_A"] = float(t.split()[-2])
        if "apply b-factor of" in t:
            d["bfactor"] = float(t.split()[-1])
        if "filter frequency" in t:
            d["low_pass_A"] = float(t.split()[-1])
        if "slope of fit" in t:
            d["fit_slope"] = t.split()[-1]
    return d


RUNS = [
    # name, needs mask, extra args, use dc-fixed halves
    ("default_nomask", False, [], False),
    ("nomask_dcfix", False, [], True),
    ("nomask_skip_fsc_weighting", False, ["--skip_fsc_weighting"], False),
    ("nomask_skip_fsc_weighting_lowpass", False, ["--skip_fsc_weighting", "--low_pass", "-1"], False),
    ("nomask_auto_bfac", False, ["--auto_bfac"], False),
    ("nomask_auto_bfac_dcfix", False, ["--auto_bfac"], True),
    ("nomask_auto_bfac_lowres40_dcfix", False, ["--auto_bfac", "--autob_lowres", "40"], True),
    ("nomask_adhoc_bfac_m200_dcfix", False, ["--adhoc_bfac", "-200"], True),
    ("mask", True, [], False),
    ("mask_force", True, ["--force_mask"], False),
    ("mask_force_dcfix", True, ["--force_mask"], True),
    ("mask_force_skip_weighting_dcfix", True, ["--force_mask", "--skip_fsc_weighting"], True),
    ("auto_mask", False, ["--auto_mask"], False),
    ("auto_mask_dcfix", False, ["--auto_mask"], True),
]


def run_one(relion, h1, h2, px, root, mask, extra):
    cmd = [relion, "--i", h1, "--i2", h2, "--angpix", f"{px:.6f}", "--o", root] + extra
    if mask:
        cmd += ["--mask", mask]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr, cmd


def analyse(name, h1, h2, args):
    a, px = read_map(h1)
    b, _ = read_map(h2)
    n = a.shape[0]
    L = n * px
    wd = os.path.join(args.work, name)
    os.makedirs(wd, exist_ok=True)
    avg = 0.5 * (a + b)

    mask_path = os.path.join(wd, "mask.mrc")
    write_map(mask_path, cosine_sphere(n, px, args.mask_radius_A, args.mask_edge_A), px)
    off = args.dc_offset * avg.std()
    fx1, fx2 = os.path.join(wd, "dcfix_h1.mrc"), os.path.join(wd, "dcfix_h2.mrc")
    write_map(fx1, a + off, px)
    write_map(fx2, b + off, px)

    ours = fsc_round(a, b)
    rec = {"name": name, "box": n, "pixel_A": px,
           "dc": {"half1": float(a.sum()), "half2": float(b.sum()),
                  "fsc_shell0_ours": float(ours[0]) if np.isfinite(ours[0]) else None},
           "dc_offset_added": float(off), "mask": {"radius_A": args.mask_radius_A,
                                                    "edge_A": args.mask_edge_A}, "runs": []}
    for rname, needs_mask, extra, dcfix in RUNS:
        root = os.path.join(wd, rname, "postprocess")
        os.makedirs(os.path.dirname(root), exist_ok=True)
        i1, i2 = (fx1, fx2) if dcfix else (h1, h2)
        rc, out, cmd = run_one(args.relion, i1, i2, px, root, mask_path if needs_mask else None, extra)
        run = {"run": rname, "returncode": rc, "args": extra + (["--mask", "<sphere>"] if needs_mask else []),
               "dcfix": dcfix, **parse_stdout(out)}
        if rc != 0:
            run["error"] = out.strip().splitlines()[-3:]
        star = root + ".star"
        if os.path.exists(star):
            t = relion_fsc.read_star_fsc(star)
            run["curves"] = {k: t[F[k]].tolist() for k in ("unmasked", "masked", "random_masked", "corrected")
                             if F[k] in t}
            run["freq"] = t[F["resolution"]].tolist()
            used = np.array(run["curves"].get("corrected", run["curves"].get("unmasked")))
            run["fsc_used_shell0"] = float(used[0])
            ires = 0
            for i, v in enumerate(used):          # RELION's applyFscWeighting stopping rule
                if v < 1e-4:
                    break
                ires = i
            run["fsc_weighting_last_shell"] = ires
            run["fsc_weighting_last_shell_A"] = float(L / ires) if ires > 0 else None
            if not dcfix and "unmasked" in run["curves"]:
                ru = np.array(run["curves"]["unmasked"])
                m = min(len(ru), len(ours))
                fin = np.isfinite(ru[1:m]) & np.isfinite(ours[1:m])
                run["unmasked_vs_ours_max_shells_1_on"] = float(np.max(np.abs(ru[1:m] - ours[1:m])[fin]))
                run["unmasked_shell0_relion"] = float(ru[0])
        src_avg = 0.5 * (read_map(i1)[0] + read_map(i2)[0])
        run["postprocess_mrc"] = map_stats(root + ".mrc", src_avg)
        run["postprocess_masked_mrc"] = map_stats(root + "_masked.mrc", src_avg)
        rec["runs"].append(run)
        print(f"   {rname:36s} rc={rc} res={run['final_resolution_A']} B={run['bfactor']} "
              f"zero={None if not run['postprocess_mrc'] else run['postprocess_mrc']['fraction_exact_zero']:.2f}"
              if run["postprocess_mrc"] else f"   {rname:36s} rc={rc} (no map)")
    rec["ours_unmasked"] = [None if not np.isfinite(x) else float(x) for x in ours]
    return rec


def central_slice(path):
    if not path or not os.path.exists(path):
        return None
    v, _ = read_map(path)
    return v[v.shape[0] // 2]


def figure(rec, args, va):
    wd = os.path.join(args.work, rec["name"])
    n, px = rec["box"], rec["pixel_A"]
    show = ["default_nomask", "nomask_dcfix", "nomask_skip_fsc_weighting", "mask",
            "mask_force", "mask_force_dcfix", "auto_mask", "nomask_auto_bfac_lowres40_dcfix"]
    byname = {r["run"]: r for r in rec["runs"]}
    fig = plt.figure(figsize=(16, 7.5))
    gs = fig.add_gridspec(2, 6)
    ax = fig.add_subplot(gs[:, :2])
    f = np.arange(n // 2 + 1) / (n * px)
    ax.plot(f[1:], rec["ours_unmasked"][1:], "k-", lw=2, label="ours, unmasked (numpy)")
    d = byname.get("default_nomask", {})
    if d.get("curves"):
        ax.plot(np.array(d["freq"])[1:], np.array(d["curves"]["unmasked"])[1:], "o", color="#c0392b",
                ms=4, mfc="none", label="RELION unmasked")
    mf = byname.get("mask_force", {})
    if mf.get("curves", {}).get("corrected"):
        ax.plot(np.array(mf["freq"])[1:], np.array(mf["curves"]["corrected"])[1:], "-", color="#2980b9",
                label=f"RELION corrected, sphere R{args.mask_radius_A:g} (--force_mask)")
        ax.plot(np.array(mf["freq"])[1:], np.array(mf["curves"]["random_masked"])[1:], ":", color="#2980b9",
                label="RELION phase-randomised masked")
    if va:
        ax.plot(va["va_freq"], va["va_fsc"], "s-", color="#e67e22", ms=3, lw=0.8, alpha=0.8,
                label="EMDB VA (plotted at shell outer edge)")
    ax.axhline(0.143, color="grey", ls="-.", lw=0.8)
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(1 / 33.0, color="#27ae60", ls="--", lw=1)
    ax.set_xlabel("spatial frequency (1/Å)")
    ax.set_ylabel("FSC")
    ax.set_ylim(-0.3, 1.05)
    ax.legend(fontsize=7)
    dc = rec["dc"]
    ax.set_title(f"{rec['name']}: DC(h1)={dc['half1']:+.1e}, DC(h2)={dc['half2']:+.1e} → FSC(0)="
                 f"{d.get('unmasked_shell0_relion', float('nan')):+.0f}", fontsize=9)
    for j, rn in enumerate(show):
        r = byname.get(rn)
        a_ = fig.add_subplot(gs[j // 4, 2 + j % 4])
        sl = central_slice(os.path.join(wd, rn, "postprocess.mrc"))
        if sl is not None:
            a_.imshow(sl, cmap="gray", origin="lower")
        st = (r or {}).get("postprocess_mrc") or {}
        a_.set_title(f"{rn}\nres {r.get('final_resolution_A') if r else '—'} Å; "
                     f"zero {st.get('fraction_exact_zero', float('nan')):.2f}; "
                     f"std ×{st.get('std_over_input_avg_std', float('nan')):.2f}", fontsize=7)
        a_.set_xticks([])
        a_.set_yticks([])
    fig.suptitle("relion_postprocess on STOPGAP half maps: FSC, and the central slice of postprocess.mrc "
                 "per option set (grey scale per panel)", fontsize=10)
    fig.tight_layout()
    p = os.path.join(args.out, f"relion_postprocess_{rec['name']}.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def table(recs):
    L = ["# relion_postprocess on STOPGAP half maps", "",
         "Generated by `relion_postprocess_study.py`. 'zero' = fraction of voxels of postprocess.mrc "
         "that are exactly 0; 'std×' = its std over that of the half-map average; 'corr' = its "
         "correlation with the half-map average; 'kept to' = last Fourier shell with power; "
         "'weighting stops' = RELION's applyFscWeighting cut-off (first FSC < 1e-4 in the curve it uses).", ""]
    for r in recs:
        dc = r["dc"]
        L += [f"## {r['name']} ({r['box']}³, {r['pixel_A']:.2f} Å/px)", "",
              f"- DC terms: half1 {dc['half1']:+.3e}, half2 {dc['half2']:+.3e}; FSC at shell 0 (ours, same "
              f"convention): {dc['fsc_shell0_ours']}",
              f"- dcfix adds {r['dc_offset_added']:.4g} to both halves (changes only the DC term)",
              f"- mask: cosine sphere R {r['mask']['radius_A']:g} Å, edge {r['mask']['edge_A']:g} Å", ""]
        rr = [x for x in r["runs"] if "unmasked_vs_ours_max_shells_1_on" in x]
        if rr:
            L.append(f"- RELION unmasked vs ours (shells ≥ 1): max |Δ| {rr[0]['unmasked_vs_ours_max_shells_1_on']:.1e}; "
                     f"RELION FSC(0) = {rr[0]['unmasked_shell0_relion']:+.3f}")
            L.append("")
        L += ["| run | args | rc | FINAL RES (Å) | FSC(0) used | weighting stops (shell, Å) | B | low-pass | "
              "zero | std× | corr | kept to shell | warnings |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in r["runs"]:
            st = x.get("postprocess_mrc") or {}
            ws = x.get("fsc_weighting_last_shell")
            wsa = x.get("fsc_weighting_last_shell_A")
            warn = "; ".join(sorted({w.split(":", 1)[-1].strip()[:70] for w in x["warnings"]})) or "—"
            corr = st.get("corr_with_input_avg")
            L.append(
                f"| {x['run']} | `{' '.join(x['args'])}`{' +dcfix' if x['dcfix'] else ''} | {x['returncode']} | "
                f"{x['final_resolution_A']} | {x.get('fsc_used_shell0', float('nan')):+.2f} | "
                f"{ws} ({'—' if wsa is None else f'{wsa:.1f}'}) | {x['bfactor']} | {x['low_pass_A']} | "
                f"{st.get('fraction_exact_zero', float('nan')):.2f} | {st.get('std_over_input_avg_std', float('nan')):.2f} | "
                f"{'n/a' if corr is None else f'{corr:+.2f}'} | {st.get('last_shell_with_power', '—')} | {warn} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=half1.mrc,half2.mrc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--relion", default=shutil.which("relion_postprocess") or
                    os.path.join(os.environ.get("RELION_BIN", ""), "relion_postprocess"))
    ap.add_argument("--mask-radius-A", type=float, default=86.0)
    ap.add_argument("--mask-edge-A", type=float, default=6.0)
    ap.add_argument("--dc-offset", type=float, default=0.5, help="× half-map average std")
    ap.add_argument("--va-json", default=None, help="va_mask_study.json, to overlay VA's curve")
    args = ap.parse_args()
    if not (args.relion and os.path.exists(args.relion)):
        raise SystemExit("relion_postprocess not found (PATH or $RELION_BIN)")
    os.makedirs(args.out, exist_ok=True)
    va = {}
    if args.va_json and os.path.exists(args.va_json):
        for r in json.load(open(args.va_json)):
            va[r["name"]] = r["va_vs_ours"]["curves"]
    recs = []
    for s in args.set:
        name, pair = s.split("=", 1)
        h1, h2 = pair.split(",")
        print(f"== {name}")
        rec = analyse(name, h1, h2, args)
        rec["figure"] = figure(rec, args, va.get(name))
        recs.append(rec)
    with open(os.path.join(args.out, "relion_postprocess_study.json"), "w") as fh:
        json.dump(recs, fh, indent=1, default=float)
    with open(os.path.join(args.out, "RELION_POSTPROCESS_TABLES.md"), "w") as fh:
        fh.write(table(recs))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
