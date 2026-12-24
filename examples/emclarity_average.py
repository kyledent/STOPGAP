#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Validate STOPGAP-python averaging against an emClarity result, from real particles.

Reads an emClarity ``subTomoMeta`` (`.mat`), extracts subvolumes from the binned tomograms at the
stored positions, averages them with the stored orientations using STOPGAP-python's
gold-standard averaging, and compares the result to emClarity's own reference half-map. Because
the emClarity reference was built from the SAME poses, a correct pose-convention gives a HIGH
*direct* CC to that reference (no re-alignment needed) — so sweeping ``--transpose`` is the test
of the emClarity-matrix ↔ STOPGAP-Euler convention.

    STOPGAP_BACKEND=cupy python examples/emclarity_average.py \
        --mat .../subTomoMeta.mat --tomo-dir .../cache \
        --bin 4 --box 90 --ref .../REF_ODD.mrc --out .../emc_avg [--transpose] [--n 300]
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mat", required=True, help="emClarity subTomoMeta .mat")
    ap.add_argument("--tomo-dir", required=True, help="dir of binned tomograms (*_bin4.rec)")
    ap.add_argument("--cycle", default="cycle001")
    ap.add_argument("--geometry", default="Avg_geometry")
    ap.add_argument("--bin", type=int, default=4, help="tomogram sampling rate (positions / bin)")
    ap.add_argument("--box", type=int, default=90, help="extraction box (match the emClarity ref)")
    ap.add_argument("--transpose", action="store_true", help="use Rᵀ (invert) — the convention sweep")
    ap.add_argument("--symmetry", default="C1", help="point group for averaging")
    ap.add_argument("--wedge", action="store_true", help="missing-wedge weighting from the tilt geometry")
    ap.add_argument("--n", type=int, default=0, help="cap particles PER TOMOGRAM (0 = all) for a quick test")
    ap.add_argument("--ref", default=None, help="emClarity reference half-map to score direct CC against")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from stopgap_py import backend
    from stopgap_py.io.mrc import read_mrc, write_mrc
    from stopgap_py.io.emclarity import read_subtomometa, geometry_to_motl, read_tilt_angles
    from stopgap_py.filters.wedge import generate_wedge_slices
    from stopgap_py.extract.extract import extract_subtomo
    from stopgap_py.geom.symmetry import symmetrize_volume
    from stopgap_py.subtomo.driver import average_iteration
    from stopgap_py.filters.bandpass import bandpass_3d
    from stopgap_py.constants import MOTL_FIELDS
    xp, tn = backend.xp, backend.to_numpy
    os.makedirs(args.out, exist_ok=True)
    box = args.box
    print(backend.info())

    geom = read_subtomometa(args.mat, cycle=args.cycle, geometry=args.geometry)
    motl, tnums = geometry_to_motl(geom, transpose=args.transpose)
    print(f"loaded {len(motl['motl_idx'])} particles from {len(geom)} tomograms "
          f"(transpose={args.transpose})")

    # extract each particle from its tomogram; key subs by subtomo_num
    subs = {}
    kept = {f: [] for f in MOTL_FIELDS}
    for tomo in sorted(geom):
        hits = glob.glob(os.path.join(args.tomo_dir, f"{tomo}*bin{args.bin}*.rec")) \
            or glob.glob(os.path.join(args.tomo_dir, f"{tomo}*bin{args.bin}*"))
        if not hits:
            print(f"  ! no bin{args.bin} tomogram for {tomo} — skipping"); continue
        vol = read_mrc(hits[0], xp_out=True)
        idx = [i for i in range(len(motl["motl_idx"])) if int(motl["tomo_num"][i]) == tnums[tomo]]
        if args.n:
            idx = idx[:args.n]
        print(f"  {tomo}: {os.path.basename(hits[0])} shape {tuple(int(s) for s in vol.shape)}, "
              f"extracting {len(idx)} boxes")
        for i in idx:
            pos = np.array([motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i]]) / args.bin
            sub = extract_subtomo(vol, pos, box)
            sn = int(motl["subtomo_num"][i])
            subs[sn] = tn(sub)                     # keep on HOST; averaging streams one box→GPU at a time
            for f in MOTL_FIELDS:
                kept[f].append(motl[f][i])
        del vol
        if hasattr(backend, "free_pool"):
            backend.free_pool()                    # release the tomogram's GPU allocation
    kept = {f: np.array(kept[f], dtype=object if f == "halfset" else float) for f in MOTL_FIELDS}
    print(f"extracted {len(subs)} subvolumes @ {box}³ (bin{args.bin}, {4.716:.3f} Å/px nominal)")

    # gold-standard average with the emClarity poses (ones filters = no wedge weighting for a
    # first look; the emClarity poses already carry the alignment)
    ones = xp.ones((box,) * 3, dtype=backend.FLOAT)
    ax = xp.arange(box, dtype=backend.FLOAT) - box // 2
    X, Y, Z = xp.meshgrid(ax, ax, ax, indexing="ij")
    d = xp.sqrt(X * X + Y * Y + Z * Z)
    mask = (d < 0.45 * box).astype(backend.FLOAT)
    cube = (0.5 * (1 + xp.cos(np.pi * xp.clip(d / (box // 2), 0, 1)))).astype(backend.FLOAT)
    bpf = bandpass_3d(box, box // 3, 3, 1, 2)

    # missing-wedge weighting: build the wedge (centred layout) from the tilt geometry and pass
    # it as the reference filter, so accumulate_particle rotates it per-particle and the Wiener
    # reweight compensates the unsampled cone. All series here share the tilt scheme → one wedge.
    rfilt = ones
    if args.wedge:
        tilts_by_tomo = read_tilt_angles(args.mat)
        tilts = tilts_by_tomo[sorted(tilts_by_tomo)[0]]
        rfilt = generate_wedge_slices(box, list(tilts), shift=False)["bin_wedge"]
        print(f"wedge from {len(tilts)} tilts [{min(tilts):.0f}, {max(tilts):.0f}]°")

    t = time.perf_counter()
    avg = average_iteration(kept, subs, mask, ones, rfilt, ones, cube, bpf,
                            fthresh=1000.0, symmetry=args.symmetry)
    print(f"averaged in {time.perf_counter() - t:.0f}s  (counts {avg['counts']})")

    for k in ("ref_A", "ref_B", "fom"):                    # average_iteration returns them unsymmetrised
        avg[k] = symmetrize_volume(avg[k], args.symmetry)
    tag = "T" if args.transpose else "D"
    write_mrc(os.path.join(args.out, f"emc_avg_{tag}_fom.mrc"), avg["fom"])
    write_mrc(os.path.join(args.out, f"emc_avg_{tag}_A.mrc"), avg["ref_A"])
    write_mrc(os.path.join(args.out, f"emc_avg_{tag}_B.mrc"), avg["ref_B"])

    def cc(a, b):
        a = tn(a).ravel() - tn(a).mean(); b = tn(b).ravel() - tn(b).mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    line = (f"[avg {tag}] A/B CC = {cc(avg['ref_A'], avg['ref_B']):.3f}  "
            f"FSC[:5] = {np.round(avg['fsc'][:5], 2)}")
    if args.ref:
        ref = read_mrc(args.ref)
        if tn(ref).shape == tuple(box for _ in range(3)):
            line += f"  DIRECT CC vs emClarity REF = {cc(avg['fom'], ref):+.3f}"
        else:
            line += f"  (ref shape {tn(ref).shape} != {box}³ — skip direct CC)"
    print(line)
    print(f"outputs in {args.out}  (render emc_avg_{tag}_fom.mrc)")


if __name__ == "__main__":
    main()
