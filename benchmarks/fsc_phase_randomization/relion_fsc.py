#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Cross-check the STOPGAP FSC against RELION's own (``relion_postprocess``).

RELION implements the same Chen & Henderson mask correction, so it is an independent
third-party check on the whole analysis — and its source settles the boundary question:

* ``randomizePhasesBeyond`` (``src/fftw.cpp``) randomises where
  ``kp² + ip² + jp² >= index²`` — the **``>=``** convention, i.e. the one the STOPGAP patch
  introduces, not the shipped ``>``.
* ``Postprocessing::calculateFSCtrue`` (``src/postprocessing.cpp``) keeps the *uncorrected*
  masked FSC for every shell with ``i < randomize_at + 2``, with the comment
  *"29jan2015: let's move this 2 shells upwards, because of small artefacts near the
  resolution of randomisation!"* — RELION hit the same class of boundary artefact and
  guards **two extra shells**, which also covers the mask-leakage instability.
* RELION draws **fresh uniform phases** (``rnd_unif(0, 2π)``) instead of permuting the
  existing ones as STOPGAP does; both decorrelate, but only STOPGAP's preserves the phase
  distribution.

Two RELION CLI traps this script has to work around (both documented in
``stopgap_fsc/RELION_CLI_GUIDE.md``):

* ``--randomize_at_A`` is converted with ``(int)(box*angpix / value)``, i.e. **truncated to a
  shell**, and an exactly-on-the-boundary value falls to the shell *below* in floating point:
  asking for 38.1867 Å (= 229.12/6) randomised from **shell 5**. This script asks for
  ``extent/(k+0.5)`` so it lands on shell ``k``, and records what RELION reports back.
* ``_rlnFinalResolution`` is the **last shell still at or above 0.143**, quantised to a shell.
  The interpolated crossing is only printed to stdout, and only with ``--interpolate``.

Figure:
  fig13_relion_vs_stopgap.png    RELION's four curves vs STOPGAP's, per iteration

Usage:
    python3 relion_fsc.py [--maps <dir>] [--out <figdir>] [--work <scratch>] [--label native]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np

import fsc_core as fc
import study_config as scfg

# Found on PATH, or point RELION_BIN at the directory holding the relion_* executables.
RELION_POSTPROCESS = (shutil.which("relion_postprocess")
                      or os.path.join(os.environ.get("RELION_BIN", ""), "relion_postprocess"))
STOPGAP_CUTOFF = 6          # the recommended cutoff (radius in Fourier px)
SHIPPED_CUTOFF = 5
FSC_FIELDS = {
    "corrected": "_rlnFourierShellCorrelationCorrected",
    "unmasked": "_rlnFourierShellCorrelationUnmaskedMaps",
    "masked": "_rlnFourierShellCorrelationMaskedMaps",
    "random_masked": "_rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps",
    "resolution": "_rlnResolution",
    "angstrom": "_rlnAngstromResolution",
}


def read_star_fsc(path):
    """Minimal reader for the ``data_fsc`` loop of a postprocess.star."""
    cols, rows, in_fsc, in_loop = [], [], False, False
    with open(path) as fh:
        for line in fh:
            t = line.strip()
            if t.startswith("#"):            # RELION 5 writes '# version ...' comments
                continue
            if t.startswith("data_"):
                in_fsc, in_loop = (t == "data_fsc"), False
                continue
            if not in_fsc or not t:
                continue
            if t.startswith("loop_"):
                in_loop = True
                continue
            if in_loop and t.startswith("_rln"):
                cols.append(t.split()[0])
                continue
            if in_loop and not t.startswith("_"):
                rows.append([float(v) for v in t.split()])
    arr = np.array(rows, dtype=float)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def cutoff_A_for_shell(ds, k):
    """Value to pass to --randomize_at_A so RELION lands on shell ``k`` (see module docstring)."""
    return ds.extent_A / (k + 0.5)


def run_relion(ds, work, it, randomize_at_A=None, tag="default"):
    """Run relion_postprocess on one half-map pair; return the parsed FSC table."""
    out_root = os.path.join(work, f"relion_{ds.name}_{it}_{tag}")
    cmd = [RELION_POSTPROCESS,
           "--i", os.path.join(ds.mapdir, f"ref_A_{it}.mrc"),
           "--i2", os.path.join(ds.mapdir, f"ref_B_{it}.mrc"),
           "--mask", os.path.join(work, f"mask_{ds.name}.mrc"),
           "--angpix", f"{ds.pixelsize:.6f}",
           "--force_mask", "--interpolate", "--o", out_root]
    if randomize_at_A is not None:
        cmd += ["--randomize_at_A", f"{randomize_at_A:.4f}"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"relion_postprocess failed:\n{res.stdout}\n{res.stderr}")
    star = out_root + ".star"
    table = read_star_fsc(star)
    table["_stdout"] = res.stdout
    table["_randomise_from_A"] = next(
        (float(l.split()[-2]) for l in res.stdout.splitlines()
         if "randomize phases beyond" in l), None)
    # "  + FINAL RESOLUTION:              17.6246 (16.7792)"  <- shell-quantised (interpolated)
    fr = next((l for l in res.stdout.splitlines() if "FINAL RESOLUTION" in l), "")
    nums = [t for t in fr.replace("(", " ").replace(")", " ").split()
            if t.replace(".", "", 1).isdigit()]
    table["_final_resolution_A"] = float(nums[0]) if nums else float("nan")
    table["_final_resolution_interp_A"] = float(nums[1]) if len(nums) > 1 else float("nan")
    return table


def relion_resolution(table, thresh=0.143, field="corrected"):
    """Interpolated first crossing of the RELION corrected curve, in Å."""
    fsc = table[FSC_FIELDS[field]]
    res = table[FSC_FIELDS["resolution"]]          # 1/Å
    below = np.flatnonzero(fsc[2:] <= thresh)
    if below.size == 0:
        return np.nan
    i2 = below[0] + 2
    above = np.flatnonzero(fsc[:i2] >= thresh)
    if above.size == 0:
        return np.nan
    i1 = above[-1]
    if i1 == i2:
        return 1.0 / res[i1]
    f = (thresh - fsc[i1]) / (fsc[i2] - fsc[i1])
    return 1.0 / (res[i1] + f * (res[i2] - res[i1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--work", default="relion_work",
                    help="scratch directory for relion_postprocess output")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    if not os.path.exists(RELION_POSTPROCESS):
        raise SystemExit(f"relion_postprocess not found: {RELION_POSTPROCESS}")
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)

    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    mask = ds.mask()
    mask_path = os.path.join(args.work, f"mask_{ds.name}.mrc")
    with mrcfile.new(mask_path, overwrite=True) as m:
        m.set_data(mask.astype(np.float32))
        m.voxel_size = ds.pixelsize

    n = ds.signal_max_shell
    x = np.arange(1, n + 1) / ds.extent_A
    results = {"dataset": ds.describe(), "relion_binary": RELION_POSTPROCESS,
               "stopgap_cutoff": STOPGAP_CUTOFF,
               "stopgap_cutoff_A": ds.res_of_shell(STOPGAP_CUTOFF),
               "shipped_cutoff_A": ds.res_of_shell(SHIPPED_CUTOFF),
               "per_iteration": {}}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    for ax, it in zip(axes, ds.iters):
        rl_def = run_relion(ds, args.work, it, None, "default")
        rl_mat = run_relion(ds, args.work, it, cutoff_A_for_shell(ds, STOPGAP_CUTOFF), "shell6")
        rl_shp = run_relion(ds, args.work, it, cutoff_A_for_shell(ds, SHIPPED_CUTOFF), "shell5")
        sg = fc.fsc_phase_randomized(maps[(it, "A")], maps[(it, "B")], mask,
                                     STOPGAP_CUTOFF, args.repeats, "fixed", seed=1)
        sg_ship = fc.fsc_phase_randomized(maps[(it, "A")], maps[(it, "B")], mask,
                                          SHIPPED_CUTOFF, args.repeats, "stock", seed=1)
        xr = rl_mat[FSC_FIELDS["resolution"]]

        ax.plot(xr, rl_mat[FSC_FIELDS["masked"]], color="0.55", lw=1.0, ls=":",
                label="RELION: masked, uncorrected")
        ax.plot(xr, rl_mat[FSC_FIELDS["random_masked"]], color="#e08a1e", lw=1.2, ls="--",
                label="RELION: phase-randomised")
        ax.plot(xr, rl_mat[FSC_FIELDS["corrected"]], color="k", lw=2.2, marker="o", ms=4,
                label=f"RELION, cutoff shell {STOPGAP_CUTOFF} "
                      f"({rl_mat['_randomise_from_A']:.1f} Å)")
        ax.plot(xr, rl_shp[FSC_FIELDS["corrected"]], color="#2e7d32", lw=1.6, ls=(0, (4, 2)),
                label=f"RELION, cutoff shell {SHIPPED_CUTOFF} "
                      f"({rl_shp['_randomise_from_A']:.1f} Å) — same shell as shipped STOPGAP")
        ax.plot(xr, rl_def[FSC_FIELDS["corrected"]], color="#6a51a3", lw=1.4, ls="-.",
                label=f"RELION, its own default (FSC<0.8 → "
                      f"{rl_def['_randomise_from_A']:.0f} Å)")
        ax.plot(x, sg["corr_fsc"][:n], color="#1f6fb4", lw=2.0, marker="s", ms=4, ls="--",
                label=f"STOPGAP patched, cutoff {STOPGAP_CUTOFF}")
        ax.plot(x, sg_ship["corr_fsc"][:n], color="#c0392b", lw=1.6, marker="o", ms=3.5,
                alpha=0.85, label=f"STOPGAP shipped, cutoff {SHIPPED_CUTOFF}")

        for t in (0.5, 0.3, 0.143):
            ax.axhline(t, color="0.7", lw=0.8, ls="--")
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_xlim(0, (n + 0.4) / ds.extent_A)
        ax.set_ylim(-0.45, 1.05)
        ax.set_xlabel("spatial frequency (1/Å)")
        ax.grid(alpha=0.2)
        top = ax.secondary_xaxis("top", functions=(lambda f: f, lambda f: f))
        labels = [r for r in (200, 100, 50, 33, 25, 20, 16) if r >= ds.nyquist_A]
        top.set_xticks([1.0 / r for r in labels])
        top.set_xticklabels([str(r) for r in labels], fontsize=8)
        top.set_xlabel("resolution (Å)", fontsize=9)

        r_def = relion_resolution(rl_def)
        r_mat = relion_resolution(rl_mat)
        r_shp = relion_resolution(rl_shp)
        s_fix = fc.resolution_report(sg["corr_fsc"][:n], ds.box, ds.pixelsize)["res_first"]
        s_shp = fc.resolution_report(sg_ship["corr_fsc"][:n], ds.box, ds.pixelsize)["res_first"]
        ax.set_title(f"iteration {it}\n0.143 — RELION {r_mat:.1f} Å (shell 5: {r_shp:.1f} Å, "
                     f"its default: {r_def:.1f} Å);  STOPGAP patched {s_fix:.1f} Å, "
                     f"shipped {s_shp:.1f} Å", fontsize=9, pad=26)
        results["per_iteration"][str(it)] = {
            "relion_matched_res_0p143": float(r_mat),
            "relion_shell5_res_0p143": float(r_shp),
            "relion_default_res_0p143": float(r_def),
            "relion_randomise_from_A": {"shell6": rl_mat["_randomise_from_A"],
                                        "shell5": rl_shp["_randomise_from_A"],
                                        "default": rl_def["_randomise_from_A"]},
            "relion_final_resolution_star_A": {
                "shell6": rl_mat["_final_resolution_A"],
                "shell5": rl_shp["_final_resolution_A"]},
            "relion_final_resolution_interpolated_A": {
                "shell6": rl_mat["_final_resolution_interp_A"],
                "shell5": rl_shp["_final_resolution_interp_A"]},
            "stopgap_patched_res_0p143": float(s_fix),
            "stopgap_shipped_res_0p143": float(s_shp),
            "relion_corrected": rl_mat[FSC_FIELDS["corrected"]].tolist(),
            "relion_masked": rl_mat[FSC_FIELDS["masked"]].tolist(),
            "relion_random_masked": rl_mat[FSC_FIELDS["random_masked"]].tolist(),
            "relion_resolution_1_A": xr.tolist(),
            "stopgap_patched": sg["corr_fsc"][:n].tolist(),
            "stopgap_shipped": sg_ship["corr_fsc"][:n].tolist(),
        }
    axes[0].set_ylabel("Fourier shell correlation")
    axes[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("RELION's own mask-corrected FSC vs STOPGAP's — same maps, same mask "
                 f"({ds.name}: {ds.box}³ @ {ds.pixelsize:.3g} Å/px). RELION randomises with "
                 "'>=' and protects 2 extra shells", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(args.out, "fig13_relion_vs_stopgap.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(args.out, "relion_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"fig13 + relion_results.json -> {args.out}")


if __name__ == "__main__":
    main()
