#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Q-5 identity check: RELION import vs emClarity import of the SAME particles.

A RELION particle set converted from an emClarity snapshot (one row per emClarity particle, named
``<tomogram>/<id>``) is read twice: through ``stopgap_py.io.relion`` (STAR) and through
``stopgap_py.io.emclarity`` (the snapshot geometry it was converted from). Both readers must give the
same STOPGAP pose to rounding, and the same position once the emClarity sub-region frame
(``p = offset + floor(size/2) + 1 − shift``) is applied.

This tests the Euler and position code of the RELION reader against an independent path; it cannot
test the emClarity-matrix = RELION-A identity, which is a reconstruction fact (the converted poses
refine in RELION; the transposed ones do not). ``examples/relion_average.py`` tests the whole chain.

    python examples/relion_cycle0_check.py --mat snapshot.mat --geometry cycle000.geometry \
        --particles particles.star --tomograms tomograms.star [--pixel-size 1.179] [--report out.md]
"""
from __future__ import annotations

import argparse
import math

import numpy as np


def geodesic_deg(R1, R2):
    """Rotation angle between R1 and R2, well conditioned near 0.

    ``‖R1 − R2‖_F = 2√2 sin(θ/2)`` for rotations. The usual ``acos((tr(R1ᵀR2) − 1)/2)`` is not
    usable here: emClarity's stored matrices are orthonormal only to ~1e-6, and acos turns a 1e-6
    error in the trace into ~0.05° (it reports 0.054° between an emClarity matrix and itself).
    """
    d = float(np.linalg.norm(np.asarray(R1) - np.asarray(R2)))
    return math.degrees(2.0 * math.asin(min(1.0, d / (2.0 * math.sqrt(2.0)))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mat", required=True)
    ap.add_argument("--cycle", default="cycle000")
    ap.add_argument("--geometry", default="geometry")
    ap.add_argument("--particles", required=True)
    ap.add_argument("--tomograms", required=True)
    ap.add_argument("--pixel-size", type=float, default=None, help="default: from data_optics")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    from stopgap_py.geom.euler import euler2matrix
    from stopgap_py.io import emclarity as emc
    from stopgap_py.io import relion as rl

    parts, optics = rl.read_particles(a.particles)
    px = a.pixel_size or float(optics["rlnTomoTiltSeriesPixelSize"][0])
    sizes = rl.read_tomogram_sizes(a.tomograms)
    motl_r, _ = rl.particles_to_motl(parts, px, sizes)
    motl_t, _ = rl.particles_to_motl(parts, px, sizes, transpose=True)
    names = rl.particle_names(parts)

    geom = emc.read_subtomometa(a.mat, cycle=a.cycle, geometry=a.geometry)
    recon = emc.read_recon_geometry(a.mat)
    rows = {(t, int(r[3])): r for t, arr in geom.items() for r in arr}

    ang, ang_t, dpos, missing = [], [], [], 0
    for i, key in enumerate(names):
        r = rows.get((key[0], int(key[1])))
        if r is None:
            missing += 1
            continue
        R_emc = emc.rotation_matrix(r)                       # emClarity's matrix (= STOPGAP's, validated)
        R_rel = euler2matrix(motl_r["phi"][i], motl_r["psi"][i], motl_r["the"][i])
        R_tr = euler2matrix(motl_t["phi"][i], motl_t["psi"][i], motl_t["the"][i])
        ang.append(geodesic_deg(R_emc, R_rel))
        ang_t.append(geodesic_deg(R_emc, R_tr))
        size, shift = recon[key[0]]
        orig = np.array([motl_r["orig_x"][i], motl_r["orig_y"][i], motl_r["orig_z"][i]])
        # motl orig = offset + size/2 + 1; emClarity p = offset + floor(size/2) + 1 - shift
        p = orig - size / 2.0 + np.floor(size / 2.0) - shift
        dpos.append(p - r[emc.POSITION])
    ang, ang_t, dpos = np.array(ang), np.array(ang_t), np.array(dpos)

    n_emc = sum(len(v) for v in geom.values())
    lines = [
        "# Q-5 cycle-0 identity check: RELION reader vs emClarity reader",
        "",
        f"- particles: {len(names)} in the STAR, {n_emc} active in `{a.cycle}.{a.geometry}`, "
        f"{len(ang)} matched by `<tomogram>/<id>`, {missing} unmatched",
        f"- pixel size {px} Å",
        f"- rotation, RELION reader vs emClarity matrix: max {ang.max():.2e}°, "
        f"median {np.median(ang):.2e}°",
        f"- rotation, RELION reader TRANSPOSED (negative control): median {np.median(ang_t):.1f}°, "
        f"min {ang_t.min():.1f}°",
        f"- position, |RELION − emClarity| per axis: max {np.abs(dpos).max(axis=0).round(4).tolist()} px, "
        f"mean {dpos.mean(axis=0).round(4).tolist()} px",
    ]
    ok = ang.max() < 0.01 and np.abs(dpos).max() < 0.01 and missing == 0
    lines += ["", f"**{'PASS' if ok else 'FAIL'}** (rotation < 0.01°, position < 0.01 px, all matched)"]
    text = "\n".join(lines)
    print(text)
    if a.report:
        with open(a.report, "w") as fh:
            fh.write(text + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
