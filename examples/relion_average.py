#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Q-5 end-to-end: average RELION-refined poses with STOPGAP-python and compare to RELION's map.

The particles of a RELION 5 refinement whose input was converted from an emClarity snapshot are
read with ``stopgap_py.io.relion`` (pose → STOPGAP Euler via ``matrix2euler(A)``), placed in the
snapshot's own reconstructions (emClarity's sub-region frame, ``p = offset + floor(size/2) + 1 −
shift``, plus a per-tomogram frame constant), cut from the bin-1 tomograms by the streaming
extractor, Fourier-cropped to ``--bin``, and averaged by STOPGAP-python's gold-standard averaging
with RELION's own half-sets. The half maps are scored as the RELION run was scored: the FSC inside
a soft sphere (radius ``--mask-radius`` Å, raised-cosine edge ``--edge`` Å outward), first 0.143
crossing; plus the phase-randomised masked FSC. Against RELION, each half is compared with RELION's
OPPOSITE half (no particle in common, given RELION's own half-sets): every downward crossing of the
cross-FSC is listed, so a one-shell dip is not mistaken for the resolution, and the correlation is
taken after a low-pass (``--cc-lowpass`` Å), because unfiltered half maps are dominated by noise.
Those two rows need both maps in one frame; ``--relion-halves`` maps must be on the output grid.

Extraction happens ONCE at integer centres; every variant is a pose or Fourier-shift change on the
same boxes, so the controls cost an average each, not a pass over the tomograms:
  main     — the convention under test (``A``), frame constant applied
  T        — ``Aᵀ`` (negative control for the rotation convention)
  noframe  — frame constant removed
  x±1/y±1/z±1 — 1 px (bin 1) shifted controls: a frame error of a pixel must show as a loss

The tomograms must be the ones the poses belong to: a reconstruction made after a later tilt-series
refinement (or with local alignments the poses never saw) displaces particles by pixels and costs
resolution without any other symptom.

    STOPGAP_BACKEND=cupy python examples/relion_average.py --star run_data.star \
        --tomograms tomograms.star --mat snapshot.mat --tomo-dir <cache> \
        --frame-csv poses_emclarity_framefix.csv --relion-halves h1.mrc,h2.mrc --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time

import numpy as np

VARIANTS = {
    "main": ((0, 0, 0), False), "T": ((0, 0, 0), True), "noframe": (None, False),
    "x+1": ((1, 0, 0), False), "x-1": ((-1, 0, 0), False),
    "y+1": ((0, 1, 0), False), "y-1": ((0, -1, 0), False),
    "z+1": ((0, 0, 1), False), "z-1": ((0, 0, -1), False),
}


def parse_variant(name):
    """``VARIANTS`` entry, or ``dX_Y_Z``: an extra offset in bin-1 px (e.g. ``d0.5_0.5_0``)."""
    if name in VARIANTS:
        return VARIANTS[name]
    if name.startswith("d") and name.count("_") == 2:
        return tuple(float(v) for v in name[1:].split("_")), False
    raise ValueError(f"unknown variant {name!r}")


def parse_configs(text, variants):
    """``ss2+ft20:main,x+1;noexp`` → ``[(name, options, variants)]``.

    Options: ``ssN`` supersampling, ``ftN`` Fourier-weight dynamic range, ``noexp`` CTF^2 weight without
    exposure, ``wedge`` binary wedge even with --ctf-star. ``base`` changes nothing.
    """
    out = []
    for item in (text or "base").split(";"):
        name, _, vs = item.partition(":")
        opt = {"ss": 1.0, "ft": 1000.0, "weight": "default"}
        for o in name.split("+"):
            if o in ("noexp", "wedge"):
                opt["weight"] = o
            elif o[:2] in ("ss", "ft") and o[2:]:
                opt[o[:2]] = float(o[2:])
            elif o != "base":
                raise ValueError(f"unknown averaging option {o!r}")
        vs = (vs or variants).split(",")
        for v in vs:
            parse_variant(v)
        out.append((name, opt, vs))
    return out


class Float32View(dict):
    """Boxes stored in a compact dtype, handed to the averaging as float32."""

    def __getitem__(self, k):
        return dict.__getitem__(self, k).astype(np.float32)


def soft_sphere(n, radius_px, edge_px):
    c = n // 2
    x, y, z = np.indices((n, n, n)) - c
    r = np.sqrt(x * x + y * y + z * z)
    m = np.clip((radius_px + edge_px - r) / edge_px, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * m)).astype(np.float32)


def shell_fsc(a, b):
    """FSC per integer shell (rint radius of the centred transform), shells 0..n//2."""
    n = a.shape[0]
    fa, fb = np.fft.fftshift(np.fft.fftn(a)), np.fft.fftshift(np.fft.fftn(b))
    x, y, z = np.indices(a.shape) - n // 2
    sh = np.rint(np.sqrt(x * x + y * y + z * z)).astype(int).ravel()
    num = np.bincount(sh, (fa * np.conj(fb)).real.ravel())
    da = np.bincount(sh, (np.abs(fa) ** 2).ravel())
    db = np.bincount(sh, (np.abs(fb) ** 2).ravel())
    f = num / np.sqrt(np.maximum(da * db, 1e-30))
    return f[: n // 2 + 1]


def first_below(f, thr, n, px):
    for k in range(1, len(f)):
        if f[k] < thr:
            return n * px / k
    return 2 * px


def downward_crossings(f, thr, n, px):
    """Resolution (Å) of every shell where the curve goes from >= thr to < thr."""
    return [n * px / k for k in range(1, len(f)) if f[k] < thr <= f[k - 1]]


def lowpass(v, res, px):
    """Raised-cosine low-pass centred on ``res`` Å, two shells wide each side."""
    n = v.shape[0]
    k = np.fft.fftfreq(n) * n
    r = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    t = np.clip((r - (n * px / res - 2)) / 4, 0, 1)
    return np.fft.ifftn(np.fft.fftn(v) * (0.5 + 0.5 * np.cos(np.pi * t))).real.astype(np.float32)


def place(p, tomo_bin, out_bin):
    """1-based bin-1 positions → (integer box centre, remainder), tomogram px, and the crop factor."""
    if out_bin % tomo_bin:
        raise ValueError("--bin must be a multiple of --tomo-bin")
    q = np.asarray(p, float) / tomo_bin
    centre = np.floor(q).astype(np.int64)
    return centre, q - centre, out_bin // tomo_bin


def checkpoint_key(path, centres, box_in, box_out, dtype):
    """Identity of one tomogram's boxes: the file (name, size, mtime), the centres and the geometry."""
    st = os.stat(path)
    h = hashlib.sha256(np.ascontiguousarray(centres, dtype=np.int64).tobytes())
    h.update(repr((os.path.abspath(path), st.st_size, st.st_mtime_ns, box_in, box_out,
                   np.dtype(dtype).name)).encode())
    return h.hexdigest()[:16]


def save_boxes(fname, boxes):
    """Write atomically: a killed run leaves a .part file, never a short checkpoint."""
    part = f"{fname}.part"
    with open(part, "wb") as fh:
        np.save(fh, np.stack([np.asarray(b) for b in boxes]))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, fname)


def cc(a, b, m):
    a = (a - (a * m).sum() / m.sum()) * m
    b = (b - (b * m).sum() / m.sum()) * m
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def frame_from_csv(path, keys, p_noframe):
    """Per-tomogram constant (their emClarity-frame position − ours without a frame) + its spread."""
    theirs = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            theirs[(row["tomogram"], int(row["col4_id"]))] = np.array(
                [float(row["col11_x"]), float(row["col12_y"]), float(row["col13_z"])])
    diffs = {}
    for k, p in zip(keys, p_noframe):
        if (k[0], int(k[1])) in theirs:
            diffs.setdefault(k[0], []).append(theirs[(k[0], int(k[1]))] - p)
    out, spread = {}, {}
    for t, d in diffs.items():
        d = np.array(d)
        out[t] = np.median(d, axis=0)
        spread[t] = float(np.abs(d - out[t]).max())
    return out, spread


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--star", help="RELION run_data.star (refined) or particles.star")
    src.add_argument("--emc", metavar="CYCLE.GEOMETRY",
                     help="emClarity poses instead, e.g. cycle004.Avg_geometry of --mat: positions are "
                     "already in the snapshot's frame and halves come from its column 7")
    ap.add_argument("--tomograms", help="tomograms.star (rlnTomoSize*), with --star")
    ap.add_argument("--pixel-size", type=float, default=None,
                    help="tilt-series pixel size, Å (default: the STAR's data_optics; required with --emc)")
    ap.add_argument("--mat", required=True, help="the emClarity snapshot the RELION set came from")
    ap.add_argument("--tomo-dir", default=None, help="dir of the snapshot's bin-1 reconstructions")
    ap.add_argument("--tomo-pattern", default="{tomo}_bin1.rec")
    ap.add_argument("--bin", type=int, default=2, help="binning of the average (output pixel = px * bin)")
    ap.add_argument("--tomo-bin", type=int, default=1,
                    help="binning of the tomograms read (emClarity cache <ts>_1_bin<N>.rec). Positions map "
                    "as p / tomo_bin, emClarity's own convention (BH_isWindowValid: window on floor, shift = "
                    "the remainder); boxes are Fourier-cropped by bin / tomo_bin")
    ap.add_argument("--box", type=int, default=128, help="output box (at --bin)")
    ap.add_argument("--frame-csv", default=None, help="poses already on emClarity's frame (constant only)")
    ap.add_argument("--frame-json", default=None, help="{tomogram: [dx, dy, dz]} bin-1 px")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--configs", default=None, metavar="C[:V,..][;C..]",
                    help="average the same boxes with several settings, e.g. 'base;ss2:main;ft20:main,x+1' "
                    "(see parse_configs)")
    ap.add_argument("--symmetry", default="C6")
    ap.add_argument("--mask-radius", type=float, default=110.0, help="Å")
    ap.add_argument("--edge", type=float, default=20.0, help="Å")
    ap.add_argument("--relion-halves", default=None, help="h1.mrc,h2.mrc of the RELION run (same grid)")
    ap.add_argument("--n", type=int, default=0, help="cap particles per tomogram (tests)")
    ap.add_argument("--store-dtype", choices=("float32", "float16"), default="float32",
                    help="host storage of the extracted boxes (float16 halves memory; boxes are "
                    "converted back to float32 before any arithmetic)")
    ap.add_argument("--window", type=int, default=None, help="planes held by the extractor "
                    "(default box*bin + 128; minimum box*bin)")
    ap.add_argument("--checkpoint", default=None, metavar="DIR",
                    help="keep each tomogram's boxes here and reuse them if the run is repeated "
                    "(same file, positions and box); needs room for all boxes; not deleted")
    ap.add_argument("--ctf-star", default=None, metavar="TOMOGRAMS.STAR",
                    help="weight the average by CTF^2 and exposure per tomogram, from this file's per-tilt "
                    "defocus and pre-exposure. Needed for emClarity's 'ctf 3d' tomograms, whose tilts are "
                    "CTF-multiplied; without it only the binary wedge is divided out")
    ap.add_argument("--plan-only", action="store_true", help="mapping + frame report, no extraction")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cc-lowpass", type=float, default=15.0, help="low-pass before the correlation, Å")
    a = ap.parse_args()
    if a.bin % a.tomo_bin:
        ap.error("--bin must be a multiple of --tomo-bin")
    try:
        configs = parse_configs(a.configs, a.variants)
    except ValueError as e:
        ap.error(str(e))
    if any(o["weight"] == "noexp" for _, o, _ in configs) and not a.ctf_star:
        ap.error("noexp needs --ctf-star")
    os.makedirs(a.out, exist_ok=True)
    rep = []

    def say(s=""):
        print(s, flush=True)
        rep.append(s)

    from stopgap_py.io import emclarity as emc
    from stopgap_py.io import relion as rl

    if a.star:
        if not a.tomograms:
            ap.error("--star needs --tomograms")
        parts, optics = rl.read_particles(a.star)
        px = a.pixel_size or float(optics["rlnTomoTiltSeriesPixelSize"][0])
        sizes = rl.read_tomogram_sizes(a.tomograms)
        recon = emc.read_recon_geometry(a.mat)
        keys = rl.particle_names(parts)
        motl, tnums = rl.particles_to_motl(parts, px, sizes)
        motl_T, _ = rl.particles_to_motl(parts, px, sizes, transpose=True)
        tomos = parts["rlnTomoName"]
        source = os.path.basename(a.star)
    else:
        if not a.pixel_size:
            ap.error("--emc needs --pixel-size")
        px = a.pixel_size
        cycle, _, gname = a.emc.partition(".")
        geom = emc.read_subtomometa(a.mat, cycle=cycle, geometry=gname or "Avg_geometry")
        motl, tnums = emc.geometry_to_motl(geom)
        motl_T, _ = emc.geometry_to_motl(geom, transpose=True)
        rows = [(t, r) for t in sorted(geom) for r in geom[t]]   # geometry_to_motl's order
        tomos = [t for t, _ in rows]
        keys = [(t, int(r[3])) for t, r in rows]
        source = f"{os.path.basename(a.mat)}:{a.emc}"
    n = len(tomos)
    if a.n:
        keep, seen = [], {}
        for i, t in enumerate(tomos):
            seen[t] = seen.get(t, 0) + 1
            if seen[t] <= a.n:
                keep.append(i)
    else:
        keep = list(range(n))

    # emClarity sub-region frame, bin-1 px, 1-based, no frame constant
    p0 = np.empty((n, 3))
    for i, t in enumerate(tomos):
        orig = np.array([motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i]])
        if a.star:
            size = np.asarray(sizes[t]); rsize, shift = recon[t]
            p0[i] = orig - size / 2.0 + np.floor(rsize / 2.0) - shift
        else:
            p0[i] = orig                                   # columns 11-13 as stored
    frame = {t: np.zeros(3) for t in set(tomos)}
    say(f"# STOPGAP-python average of `{source}` ({n} particles, {len(set(tomos))} tomograms)")
    say("")
    say(f"- pixel size {px} Å; extraction bin {a.bin}, box {a.box} → {px * a.bin:.3f} Å/px; symmetry {a.symmetry}")
    if a.frame_csv:
        frame, spread = frame_from_csv(a.frame_csv, keys, p0)
        say(f"- frame constant from `{os.path.basename(a.frame_csv)}` (theirs − ours, bin-1 px; max deviation within tomogram):")
        for t in sorted(frame):
            say(f"  - {t}: {np.round(frame[t], 4).tolist()} (± {spread[t]:.2e})")
    if a.frame_json:
        with open(a.frame_json) as fh:
            frame = {t: np.asarray(v, float) for t, v in json.load(fh).items()}
        say(f"- frame constant from `{a.frame_json}`: {{{', '.join(f'{t}: {np.round(v, 3).tolist()}' for t, v in sorted(frame.items()))}}}")
    if a.plan_only:
        open(os.path.join(a.out, "report.md"), "w").write("\n".join(rep) + "\n")
        return

    from stopgap_py import backend
    from stopgap_py.extract.stream import extract_streamed
    from stopgap_py.filters.ctf import generate_ctf2_weight
    from stopgap_py.filters.edge import cube_mask
    from stopgap_py.filters.wedge import generate_wedge_slices
    from stopgap_py.geom.symmetry import symmetrize_volume
    from stopgap_py.io.mrc import read_mrc, write_mrc
    from stopgap_py.subtomo.driver import average_iteration
    from stopgap_py.subtomo.fsc import phase_randomized_fsc
    xp, tn = backend.xp, backend.to_numpy
    say(f"- backend: {backend.info()}")

    p = np.array([p0[i] + frame[t] for i, t in enumerate(tomos)])
    centre, resid, crop = place(p, a.tomo_bin, a.bin)       # tomogram px
    box_in = a.box * crop

    tilts = emc.read_tilt_angles(a.mat)
    tl = tilts[sorted(tilts)[0]]
    B = a.box
    ones = xp.ones((B,) * 3, dtype=backend.FLOAT)
    weights = {"wedge": generate_wedge_slices(B, list(tl), shift=False)["bin_wedge"]}
    weights["default"] = weights["wedge"]
    cube = cube_mask(B, 3)
    apix = px * a.bin
    if a.ctf_star:
        # tomograms of CTF-multiplied, exposure-filtered tilts: divide the average by CTF^2 * exposure
        num = {t: int(motl["tomo_num"][i]) for i, t in enumerate(tomos)}
        weights["default"], weights["noexp"] = {}, {}
        for t in sorted(num):
            k = rl.read_tilt_ctf(a.ctf_star, t)
            for w, dose in (("default", k["exposure"]), ("noexp", 0 * k["exposure"])):
                if w == "default" or any(o["weight"] == w for _, o, _ in configs):
                    weights[w][num[t]] = generate_ctf2_weight(B, k["tilt"], k["defocus_um"], dose, apix,
                                                              k["amp"], k["cs"], k["voltage"])
            say(f"- CTF² weight for {t}: {len(k['tilt'])} tilts, mean defocus {np.mean(k['defocus_um']):.2f} µm")
    mask_np = soft_sphere(B, a.mask_radius / apix, a.edge / apix)
    mask = xp.asarray(mask_np)

    def score(mv, subs_, opt):
        avg = average_iteration(mv, subs_, mask, ones, weights[opt["weight"]], ones, cube, ones,
                                fthresh=opt["ft"], symmetry=a.symmetry, supersample=opt["ss"])
        for h in ("ref_A", "ref_B"):                       # average_iteration returns them unsymmetrised
            avg[h] = symmetrize_volume(avg[h], a.symmetry)
        hA, hB = tn(avg["ref_A"]), tn(avg["ref_B"])
        f = shell_fsc(hA * mask_np, hB * mask_np)
        k8 = next((k for k in range(1, len(f)) if f[k] < 0.8), 5)
        try:
            prc = np.asarray(tn(phase_randomized_fsc(avg["ref_A"], avg["ref_B"], mask, max(k8, 5),
                                                     n_repeats=5)[0]))
            pr143 = f"{first_below(prc, 0.143, B, apix):.1f} Å"
        except Exception as e:                            # keep the table even if this fails
            pr143 = f"n/a ({type(e).__name__}: {e})"
        return avg, hA, hB, f, pr143

    # pre-flight: the whole averaging + scoring path on 4 synthetic boxes, before any tomogram I/O
    rng = np.random.default_rng(0)
    fake = {k + 1: rng.standard_normal((B,) * 3).astype(np.float32) for k in range(4)}
    mv = {f: np.asarray(motl[f])[:4] for f in motl}
    mv["subtomo_num"] = np.arange(1, 5, dtype=float)
    mv["halfset"] = np.array(["A", "B", "A", "B"], dtype=object)
    for _, opt, _ in configs:
        pr = score(mv, fake, opt)[-1]
    say(f"- pre-flight on synthetic boxes OK (phase-randomised FSC: {pr})")
    del fake
    backend.free_pool()

    subs, t0 = Float32View(), time.perf_counter()
    say(f"- boxes stored as {a.store_dtype}; extractor window {a.window or box_in + 128} planes")
    for t in sorted(set(tomos)):
        idx = [i for i in keep if tomos[i] == t]
        path = os.path.join(a.tomo_dir, a.tomo_pattern.format(tomo=t))
        say(f"- extracting {len(idx)} boxes {box_in}³ → {a.box}³ from `{os.path.basename(path)}`")
        ck = None
        if a.checkpoint:
            os.makedirs(a.checkpoint, exist_ok=True)
            ck = os.path.join(a.checkpoint, f"{t}_{checkpoint_key(path, centre[idx], box_in, a.box, a.store_dtype)}.npy")
        if ck and os.path.exists(ck):
            boxes = np.load(ck)
            say(f"  - reused `{os.path.basename(ck)}`")
        else:
            boxes = extract_streamed(path, centre[idx], box_in, a.box, window=a.window, log=print,
                                     out_dtype=np.dtype(a.store_dtype))
            if ck:
                save_boxes(ck, boxes)
        for i, b in zip(idx, boxes):
            subs[i + 1] = b
        backend.free_pool()
    say(f"- extraction {time.perf_counter() - t0:.0f} s")

    rel = None
    if a.relion_halves:
        h1, h2 = (read_mrc(f) for f in a.relion_halves.split(","))
        rel = (tn(h1), tn(h2))
        rel_lp = tuple(lowpass(h, a.cc_lowpass, apix) for h in rel)
        f_rel = shell_fsc(rel[0] * mask_np, rel[1] * mask_np)
        say(f"- RELION halves, this FSC: 0.143 at {first_below(f_rel, 0.143, B, apix):.1f} Å, "
            f"0.5 at {first_below(f_rel, 0.5, B, apix):.1f} Å")
    say("")
    say("| variant | N (A/B) | FSC 0.5 | FSC 0.143 | phase-rand. 0.143 "
        f"| CC with RELION's opposite half, {a.cc_lowpass:g} Å low-pass (A, B) "
        "| cross-FSC with it, all 0.5 crossings (A; B) | all 0.143 crossings (A; B) | s |")
    say("|---|---|---|---|---|---|---|---|---|")
    results = {}
    for v, vname, opt in ((x if c == "base" else f"{c}:{x}", x, o) for c, o, xs in configs for x in xs):
        delta, transpose = parse_variant(vname)
        src = motl_T if transpose else motl
        mv = {f: np.asarray(src[f])[keep] for f in src}
        dd = np.array([-frame[tomos[i]] if delta is None else np.asarray(delta, float) for i in keep])
        sh = resid[keep] / crop + dd / a.bin                # output px; controls are in bin-1 px
        mv["x_shift"], mv["y_shift"], mv["z_shift"] = sh[:, 0], sh[:, 1], sh[:, 2]
        mv["subtomo_num"] = np.array([i + 1 for i in keep], dtype=float)
        t1 = time.perf_counter()
        try:
            avg, hA, hB, f, pr143 = score(mv, subs, opt)
        except Exception as e:
            say(f"| {v} | FAILED: {type(e).__name__}: {e} |")
            continue
        write_mrc(os.path.join(a.out, f"avg_{v.replace(':', '_')}_half1.mrc"), avg["ref_A"], pixel_size=apix)
        write_mrc(os.path.join(a.out, f"avg_{v.replace(':', '_')}_half2.mrc"), avg["ref_B"], pixel_size=apix)
        line = (f"| {v} | {avg['counts']['A']}/{avg['counts']['B']} | {first_below(f, 0.5, B, apix):.1f} Å "
                f"| {first_below(f, 0.143, B, apix):.1f} Å | {pr143} ")
        cross = {}
        if rel is not None:
            xf = {h: shell_fsc(mine * mask_np, rel[o] * mask_np) for h, mine, o in (("A", hA, 1), ("B", hB, 0))}
            ccs = [cc(lowpass(mine, a.cc_lowpass, apix), rel_lp[o], mask_np) for mine, o in ((hA, 1), (hB, 0))]
            cols = ["; ".join(", ".join(f"{x:.1f}" for x in downward_crossings(xf[h], thr, B, apix)) or "none"
                              for h in "AB") for thr in (0.5, 0.143)]
            line += f"| {ccs[0]:+.3f}, {ccs[1]:+.3f} | {cols[0]} Å | {cols[1]} Å "
            cross = {"cross_fsc": {h: xf[h].tolist() for h in xf}, "cc_opposite_half": ccs}
        else:
            line += "| – | – | – "
        line += f"| {time.perf_counter() - t1:.0f} |"
        say(line)
        results[v] = {"fsc": f.tolist(), "counts": avg["counts"], **cross}
        backend.free_pool()
    doc = {"apix": apix, "box": B, "variants": results}
    if rel is not None:
        doc["relion_fsc"] = f_rel.tolist()
        first = next(iter(results), None)
        if first:
            say("")
            say(f"Per shell, `{first}` (Å: own half-map FSC / RELION's / cross A / cross B):")
            say("")
            xa, xb = (results[first]["cross_fsc"][h] for h in "AB")
            say(", ".join(f"{B * apix / k:.1f}: {results[first]['fsc'][k]:.3f} / {f_rel[k]:.3f} / {xa[k]:.3f} / {xb[k]:.3f}"
                          for k in range(1, B // 2 + 1)))
    with open(os.path.join(a.out, "fsc.json"), "w") as fh:
        json.dump(doc, fh)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
