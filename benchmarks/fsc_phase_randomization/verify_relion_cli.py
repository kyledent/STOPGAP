#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Verify the behaviours quoted in the RELION command-line guide, on synthetic maps.

The guide is meant to be shareable, so every number in it is measured here on a **synthetic**
half-map pair rather than on any real dataset. Two behaviours are checked:

1. ``--randomize_at_A`` is converted with ``(int)(box*angpix / value)``, so it is truncated to
   a shell and a value exactly on a shell boundary falls to the shell *below*. The fix is to
   pass ``box*angpix/(shell+0.5)``.
2. ``relion_image_handler --rescale_angpix`` rounds the rescaled box to an even number (so the
   achieved pixel size differs from the request) and ``--new_box`` crops/pads *after*
   rescaling, which dilutes the standard deviation without losing signal.

Usage:
    python3 verify_relion_cli.py [--relion <bin dir>] [--work <dir>] [--box 64] [--angpix 4.0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import mrcfile
import numpy as np


def synth_half_maps(box, angpix, work, seed=0):
    """A blob-plus-noise pair with a common signal, i.e. a plausible FSC that decays."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[np.arange(box) - box // 2] * 3, indexing="ij")
    r = np.sqrt(x * x + y * y + z * z)
    signal = np.exp(-(r ** 2) / (2 * (box / 10.0) ** 2)) * (1 + 0.4 * np.cos(2 * np.pi * r / 8))
    paths = []
    for half in ("A", "B"):
        noise = rng.normal(0, 0.35, (box,) * 3)
        # smooth the noise so it correlates over a few pixels (a decaying FSC, not white)
        f = np.fft.fftn(noise)
        kx, ky, kz = np.meshgrid(*[np.fft.fftfreq(box)] * 3, indexing="ij")
        f *= np.exp(-(kx ** 2 + ky ** 2 + kz ** 2) / (2 * 0.08 ** 2))
        vol = (signal + np.real(np.fft.ifftn(f))).astype(np.float32)
        p = os.path.join(work, f"synth_{half}.mrc")
        with mrcfile.new(p, overwrite=True) as m:
            m.set_data(vol)
            m.voxel_size = angpix
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--relion", default=os.environ.get("RELION_BIN", ""),
                    help="directory holding the relion_* executables "
                         "(default: $RELION_BIN, or PATH)")
    ap.add_argument("--work", default="relion_cli_verify")
    ap.add_argument("--box", type=int, default=64)
    ap.add_argument("--angpix", type=float, default=4.0)
    ap.add_argument("--shell", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.work, exist_ok=True)
    box, angpix = args.box, args.angpix
    extent = box * angpix
    a, b = synth_half_maps(box, angpix, args.work)

    mask = os.path.join(args.work, "mask.mrc")
    subprocess.run([os.path.join(args.relion, "relion_mask_create") if args.relion else "relion_mask_create", "--denovo",
                    "--box_size", str(box), "--outer_radius", str(box // 5),
                    "--width_soft_edge", "4", "--angpix", str(angpix), "--o", mask],
                   capture_output=True, text=True, check=True)

    out = {"box": box, "angpix": angpix, "extent_A": extent,
           "randomize_at_A": [], "rescale": []}

    # --- 1. the --randomize_at_A truncation --------------------------------------------
    k = args.shell
    for label, val in ((f"extent/{k} (on the boundary)", extent / k),
                       (f"extent/{k - 0.5}", extent / (k - 0.5)),
                       (f"extent/{k - 1} (on the boundary)", extent / (k - 1)),
                       (f"extent/{k + 0.5}  <- recommended", extent / (k + 0.5))):
        root = os.path.join(args.work, f"pp_{val:.4f}")
        res = subprocess.run(
            [os.path.join(args.relion, "relion_postprocess") if args.relion else "relion_postprocess", "--i", a, "--i2", b,
             "--mask", mask, "--angpix", str(angpix), "--randomize_at_A", f"{val:.4f}",
             "--interpolate", "--force_mask", "--o", root],
            capture_output=True, text=True)
        got = next((float(l.split()[-2]) for l in res.stdout.splitlines()
                    if "randomize phases beyond" in l), None)
        out["randomize_at_A"].append({
            "label": label, "passed_A": round(val, 4), "randomised_from_A": got,
            "shell": (round(extent / got, 3) if got else None)})
        print(f"  pass {val:9.4f} A ({label:28s}) -> randomise from {got} A "
              f"= shell {extent / got:.0f}" if got else "  (no line)")

    # --- 2. relion_image_handler --rescale_angpix ---------------------------------------
    for target_px, new_box in ((1.0, None), (1.1, None), (1.0, 320)):
        dst = os.path.join(args.work, f"rescaled_{target_px}_{new_box or 'auto'}.mrc")
        cmd = [os.path.join(args.relion, "relion_image_handler") if args.relion else "relion_image_handler", "--i", a,
               "--angpix", str(angpix), "--rescale_angpix", str(target_px), "--o", dst]
        if new_box:
            cmd += ["--new_box", str(new_box)]
        subprocess.run(cmd, capture_output=True, text=True)
        with mrcfile.open(a, permissive=True) as m:
            src_std = float(m.data.std())
        with mrcfile.open(dst, permissive=True) as m:
            n = int(m.data.shape[0])
            px = float(m.voxel_size.x)
            out["rescale"].append({"requested_px": target_px, "new_box": new_box,
                                   "box": n, "pixelsize_A": round(px, 5),
                                   "extent_A": round(n * px, 2),
                                   "std": round(float(m.data.std()), 5),
                                   "src_std": round(src_std, 5)})
        print(f"  rescale to {target_px} --new_box {new_box}: {n}^3 @ {px:.5f} A/px, "
              f"extent {n*px:.2f} A, "
              f"std {out['rescale'][-1]['std']} (source {src_std:.5f})")

    with open(os.path.join(args.work, "relion_cli_behaviour.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"-> {args.work}/relion_cli_behaviour.json")


if __name__ == "__main__":
    main()
