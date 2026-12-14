#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""EMDB VA vs our half-map FSC, and which masks (if any) remove an early FSC dip.

For every half-map set (``--set name=half1.mrc,half2.mrc``, repeatable) this script:

1. **VA vs ours, unmasked.** It runs EMDB Validation Analysis (``va_fsc.py``: VA's own
   ``new_fsc`` + ``FSCChecks`` + ``fsc_assessment``) and our implementation (``ours_fsc.mjs``:
   the browser JS in Node). Then it compares the 0.143, ½-bit, 3σ and 0.5 crossings, the largest
   per-shell difference, and the shape flags.
   To *attribute* the differences, it recomputes the unmasked FSC in numpy under both shell
   conventions:
     - VA's: shell i = radii (i, i+1] voxels, plotted at its outer edge (i+1)/L;
     - ours/RELION's: shell k = ROUND(radius) = k, plotted at its centre k/L.
   Each numpy curve should match its implementation to rounding, which isolates the binning
   from everything else.
2. **Signal per shell.** Unmasked P, S = <Re A·B*>, N = P − S and SSNR = S/N, per ROUND shell.
   This answers whether the dip is a real gap in signal (which no mask can create) or a
   denominator effect.
3. **Masking series**, run through ours *and* RELION ``relion_postprocess`` (when found):
     - cosine-edged spheres, radius × edge;
     - the STOPGAP Gaussian-taper sphere this study uses;
     - map-derived masks (low-pass, threshold, dilate, soft edge), alone and cut to a sphere.
   For each mask it records:
     - the corrected 0.143 crossing (first and sustained);
     - the masked-uncorrected crossing;
     - whether the dip survives;
     - the phase-randomised masked curve at the dip shells, and whether those shells were
       corrected at all;
     - our mask flags.
4. **VA on masked half maps.** It records what VA would report if mask-multiplied half maps
   were deposited, to show what that would and would not change.

Figures and tables go to ``--out``; masks and masked maps go to ``--work``. The maps never
leave the machine.

Usage (run with a Python that can import VA; see va_fsc.py):
    python3 va_mask_study.py --va-src <va sdist dir> --js-root <emdb-predep-web> \\
        --set setA=<a1.mrc>,<a2.mrc> --set setB=<b1.mrc>,<b2.mrc> \\
        --out <figdir> --work <scratch> [--spacing 33] [--relion relion_postprocess]
"""
from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))                       # benchmarks/fsc_phase_randomization
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python"))  # stopgap_py

import va_fsc                                                      # noqa: E402
from stopgap_py.geom.masks import sphere as sg_sphere              # noqa: E402

THRESH = (0.143, 0.5)
F_STAR = {"resolution": "_rlnResolution", "corrected": "_rlnFourierShellCorrelationCorrected"}


# ----------------------------------------------------------------------------- I/O

def read_map(path):
    with mrcfile.open(path, permissive=True) as m:
        return m.data.astype(np.float64), float(m.voxel_size.x)


def write_map(path, vol, px):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(vol.astype(np.float32))
        m.voxel_size = px


# ----------------------------------------------------------------------------- FSC in numpy

def _radius(n):
    k = np.fft.fftfreq(n) * n
    kz, ky, kx = np.meshgrid(k, k, k, indexing="ij")
    return np.sqrt(kz ** 2 + ky ** 2 + kx ** 2)


def _half_space(n, space):
    """Boolean selection of Fourier voxels (numpy fftn order, array axes z, y, x).

    'full'   : every voxel (the textbook FSC).
    'rfft_x' : kx >= 0 incl. the kx = -n/2 Nyquist plane, as numpy rfftn / RELION's half-complex
               transform / our JS: the kx = 0 plane enters with both Hermitian partners, i.e.
               double weight relative to the rest.
    'va_y'   : VA new_fsc. generate_shell takes the octant of non-negative indices about the
               fftshift origin and apply_3d_symmetry mirrors it on array axes 0 and 2 only, so
               it is the half-space ky >= 0 (array axis 1), with the ky = 0 plane double-weighted
               and the -n/2 planes of axes 0 and 2 never visited.
    """
    k = (np.fft.fftfreq(n) * n).astype(int)
    kz, ky, kx = np.meshgrid(k, k, k, indexing="ij")
    if space == "full":
        return np.ones((n, n, n), bool)
    if space == "rfft_x":
        return (kx >= 0) | (kx == -n // 2)
    if space == "va_y":
        sel = (ky >= 0)
        if n % 2 == 0:
            sel &= (kz != -n // 2) & (kx != -n // 2) & (ky != n // 2)   # ky = +n/2 is index -n/2 too
        return sel
    raise ValueError(space)


def fsc_numpy(a, b, binning, space="full"):
    """Unmasked FSC under a chosen shell binning and Fourier half-space.

    binning 'round': shell k = ROUND(r), k = 1..n/2, plotted at k/L (ours, RELION).
    binning 'va'   : shell i = (i, i+1], i = 0..n/2-1, plotted at (i+1)/L (VA new_fsc).
    """
    n = a.shape[0]
    A, B = np.fft.fftn(a), np.fft.fftn(b)
    r = _radius(n)
    if binning == "round":
        sh = np.floor(r + 0.5).astype(int)
        ks = np.arange(1, n // 2 + 1)
    else:
        # VA evaluates the radius as sqrt(sqrt(d0² + d1²)² + d2²) (generate_shell), so a voxel at
        # an exact integer radius can come out a hair above it and land in the NEXT shell, e.g.
        # offset (-2, 2, -1) -> 3.0000000000000004 -> shell (3, 4]. Reproduce that rounding.
        k = np.fft.fftfreq(n) * n
        k0, k1, k2 = np.meshgrid(k, k, k, indexing="ij")
        rva = np.sqrt(np.sqrt(k0 ** 2 + k1 ** 2) ** 2 + k2 ** 2)
        sh = np.ceil(rva).astype(int) - 1           # (i, i+1] -> i ; r = 0 -> -1 (excluded)
        ks = np.arange(0, n // 2)
    use = (sh >= 0) & _half_space(n, space)
    num = np.bincount(sh[use], (A * np.conj(B)).real[use], minlength=n + 2)
    d1 = np.bincount(sh[use], (np.abs(A) ** 2)[use], minlength=n + 2)
    d2 = np.bincount(sh[use], (np.abs(B) ** 2)[use], minlength=n + 2)
    fsc = num[ks] / np.sqrt(d1[ks] * d2[ks])
    pos = ks if binning == "round" else ks + 1
    return pos, fsc


def shell_power(a, b):
    """Per ROUND shell: P (mean power of the halves), S (cross-power), N = P - S, voxel count."""
    n = a.shape[0]
    A, B = np.fft.fftn(a), np.fft.fftn(b)
    sh = np.floor(_radius(n) + 0.5).astype(int).ravel()
    cnt = np.bincount(sh, minlength=n)
    P = np.bincount(sh, (0.5 * (np.abs(A) ** 2 + np.abs(B) ** 2)).ravel(), minlength=n) / np.maximum(cnt, 1)
    S = np.bincount(sh, (A * np.conj(B)).real.ravel(), minlength=n) / np.maximum(cnt, 1)
    ks = np.arange(1, n // 2 + 1)
    return {"shell": ks.tolist(), "count": cnt[ks].tolist(), "P": P[ks].tolist(),
            "S": S[ks].tolist(), "N": (P[ks] - S[ks]).tolist()}


def dip_band_null(a, b, mask, shells, nrep=20, seed=0):
    """Mask-induced FSC in the dip shells.

    Randomise the phases of ONLY the given ROUND shells, independently in each half (fresh
    uniform phases with Hermitian symmetry, taken from the transform of real white noise),
    keep every other shell (the lowest shell and the lattice shells) untouched, apply the
    mask, and measure the FSC in those shells. Any correlation there is injected by the mask
    from the neighbouring, unrandomised shells. The standard correction cannot test this,
    because it protects the shells just above its randomisation point, and those are exactly
    the dip shells here.

    Returns (masked FSC of the real maps, mean null, null SD), per shell in ``shells``.
    """
    n = a.shape[0]
    sh = np.floor(_radius(n) + 0.5).astype(int)
    sel = np.isin(sh, shells)
    rng = np.random.default_rng(seed)
    A, B = np.fft.fftn(a), np.fft.fftn(b)

    def shell_fsc(x, y):
        X, Y = np.fft.fftn(x), np.fft.fftn(y)
        out = []
        for k in shells:
            s = sh == k
            out.append(float((X[s] * np.conj(Y[s])).real.sum() /
                             np.sqrt((np.abs(X[s]) ** 2).sum() * (np.abs(Y[s]) ** 2).sum())))
        return np.array(out)

    real = shell_fsc(a * mask, b * mask)
    nulls = []
    for _ in range(nrep):
        pa = np.exp(1j * np.angle(np.fft.fftn(rng.standard_normal(a.shape))))
        pb = np.exp(1j * np.angle(np.fft.fftn(rng.standard_normal(a.shape))))
        Ar, Br = A.copy(), B.copy()
        Ar[sel] = np.abs(A[sel]) * pa[sel]
        Br[sel] = np.abs(B[sel]) * pb[sel]
        nulls.append(shell_fsc(np.real(np.fft.ifftn(Ar)) * mask, np.real(np.fft.ifftn(Br)) * mask))
    nulls = np.array(nulls)
    return real, nulls.mean(0), nulls.std(0)


# ----------------------------------------------------------------------------- crossings

def first_crossing(freq, fsc, thr):
    """Interpolated first downward crossing (1/Å), skipping the origin; None if none."""
    freq, fsc = np.asarray(freq, float), np.asarray(fsc, float)
    thr = np.broadcast_to(np.asarray(thr, float), fsc.shape)
    for k in range(1, len(fsc)):
        if fsc[k] < thr[k] and fsc[k - 1] >= thr[k - 1]:
            d0, d1 = fsc[k - 1] - thr[k - 1], fsc[k] - thr[k]
            return freq[k - 1] + d0 * (freq[k] - freq[k - 1]) / (d0 - d1)
    if fsc[0] < thr[0]:
        return freq[0]
    return None


def sustained_crossing(freq, fsc, thr=0.143):
    """Crossing after which the curve never again reaches ``thr`` (1/Å); None if never."""
    fsc = np.asarray(fsc, float)
    above = np.flatnonzero(fsc >= thr)
    if above.size == 0:
        return freq[0]
    k = above[-1]
    if k == len(fsc) - 1:
        return None
    d0, d1 = fsc[k] - thr, fsc[k + 1] - thr
    return freq[k] + d0 * (freq[k + 1] - freq[k]) / (d0 - d1)


def inv(x):
    return None if x is None or x <= 0 else 1.0 / x


def seedtxt(v):
    if not v:
        return "—"
    f = [x for x in v if x is not None]
    nn = len(v) - len(f)
    return (f"{min(f):.1f}–{max(f):.1f} (n={len(v)}" + (f", {nn} none" if nn else "") + ")") if f else f"none (n={len(v)})"


def fmtA(x):
    return "none" if x is None else f"{x:.1f}"


# ----------------------------------------------------------------------------- VA's thresholds

def va_neff(i, asym=1.0):
    nvox = (4.0 / 3.0) * np.pi * ((i + 1) ** 3 - i ** 3)
    return max(nvox * (1.5 * 0.66) ** 2 / (2 * asym), 1.0)


def halfbit_for_shell(i):        # VA shell index i (0-based), our shell k = i + 1
    r = np.sqrt(va_neff(i))
    return (0.2071 + 1.9102 / r) / (1.2071 + 0.9102 / r)


def threesig_for_shell(i):
    return 3.0 / (np.sqrt(va_neff(i)) + 2.0)


# ----------------------------------------------------------------------------- masks

def cosine_sphere(n, px, radius_A, edge_A):
    c = n // 2
    z, y, x = np.indices((n, n, n))
    d = np.sqrt((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2) * px
    m = (d <= radius_A).astype(float)
    if edge_A > 0:
        e = (d > radius_A) & (d < radius_A + edge_A)
        m[e] = 0.5 * (1 + np.cos(np.pi * (d[e] - radius_A) / edge_A))
    return m


def soft_from_binary(binary, px, edge_A):
    if edge_A <= 0:
        return binary.astype(float)
    dist = ndimage.distance_transform_edt(~binary) * px
    m = np.where(binary, 1.0, 0.0)
    e = (~binary) & (dist < edge_A)
    m[e] = 0.5 * (1 + np.cos(np.pi * dist[e] / edge_A))
    return m


def protein_sign(vol):
    """+1 if protein is bright, -1 if dark (sign of the skewness of the density)."""
    d = vol - vol.mean()
    return 1.0 if np.mean(d ** 3) >= 0 else -1.0


def lowpass(vol, px, res_A):
    n = vol.shape[0]
    f = np.fft.fftfreq(n, d=px)
    fz, fy, fx = np.meshgrid(f, f, f, indexing="ij")
    r = np.sqrt(fz ** 2 + fy ** 2 + fx ** 2)
    g = np.exp(-0.5 * (r * res_A) ** 2 / (0.5 ** 2))        # ~e^-2 at 1/res_A
    return np.real(np.fft.ifftn(np.fft.fftn(vol) * g))


def map_mask(avg, px, lp_A, nsigma, dilate_px, edge_A, within=None):
    v = protein_sign(avg) * lowpass(avg, px, lp_A)
    binary = v > v.mean() + nsigma * v.std()
    if dilate_px:
        binary = ndimage.binary_dilation(binary, iterations=dilate_px)
    m = soft_from_binary(binary, px, edge_A)
    if within is not None:
        m = m * within
    return m


def build_masks(n, px, avg):
    """(name, kind, params, mask) for the series."""
    out = []
    box_r = n // 2 * px
    for R in (43.0, 57.0, 72.0, 86.0, 100.0):
        for W in (0.0, 3.0, 6.0, 9.0, 12.0):
            if R + W > box_r + 1e-6 and W > 0:
                pass                                   # kept: reaching the box face is a finding
            out.append((f"sph_R{R:.0f}_W{W:.0f}", "sphere", {"radius_A": R, "edge_A": W},
                        cosine_sphere(n, px, R, W)))
    sg = sg_sphere(n, 6.0, 2.0)
    sg = sg.get() if hasattr(sg, "get") else np.asarray(sg)          # CuPy backend -> NumPy
    out.append(("sg_sphere_r6px_s2px", "stopgap", {"radius_px": 6, "sigma_px": 2}, sg))
    big = cosine_sphere(n, px, 72.0, 12.0)
    for lp in (20.0, 40.0):
        for ns in (1.0, 2.0):
            for edge in (7.0, 14.0):
                p = {"lowpass_A": lp, "nsigma": ns, "dilate_px": 1, "edge_A": edge}
                out.append((f"map_lp{lp:.0f}_t{ns:.0f}_e{edge:.0f}", "map", p,
                            map_mask(avg, px, lp, ns, 1, edge)))
                out.append((f"map_lp{lp:.0f}_t{ns:.0f}_e{edge:.0f}_inR72", "map∩sphere",
                            dict(p, within="sph_R72_W12"), map_mask(avg, px, lp, ns, 1, edge, big)))
    return out


# ----------------------------------------------------------------------------- runners

DIP_DRAWS = None   # set from --dip-draws


def run_ours(js_root, h1, h2, out_json, mask=None):
    cmd = ["node", os.path.join(HERE, "ours_fsc.mjs"), "--js-root", js_root,
           "--half1", h1, "--half2", h2, "--out", out_json]
    if DIP_DRAWS:
        cmd += ["--dip-draws", str(DIP_DRAWS)]
    if mask:
        cmd += ["--mask", mask]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    with open(out_json) as fh:
        return json.load(fh)


def run_relion(relion, h1, h2, mask, px, root):
    if not relion:
        return None
    cmd = [relion, "--i", h1, "--i2", h2, "--mask", mask, "--angpix", f"{px:.6f}",
           "--force_mask", "--o", root]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": (r.stdout + r.stderr)[-400:]}
    import relion_fsc
    t = relion_fsc.read_star_fsc(root + ".star")
    F = relion_fsc.FSC_FIELDS
    rand_from = next((float(l.split()[-2]) for l in r.stdout.splitlines()
                      if "randomize phases beyond" in l), None)
    return {"freq": t[F["resolution"]].tolist(), "corrected": t[F["corrected"]].tolist(),
            "masked": t[F["masked"]].tolist(), "unmasked": t[F["unmasked"]].tolist(),
            "random": t[F["random_masked"]].tolist(), "randomise_from_A": rand_from}


def relion_seed_sweep(args, h1, h2, mask, px, wd, mname):
    """RELION's corrected first 0.143 crossing for --random_seed 1..N (masks in --seed-masks only):
    the spread a single phase-randomisation draw leaves in the reported resolution."""
    if not args.relion or mname not in args.seed_masks:
        return None
    out = []
    for seed in range(1, args.relion_seeds + 1):
        root = os.path.join(wd, f"relion_{mname}_seed{seed}")
        r = subprocess.run([args.relion, "--i", h1, "--i2", h2, "--mask", mask, "--angpix", f"{px:.6f}",
                            "--force_mask", "--random_seed", str(seed), "--o", root],
                           capture_output=True, text=True)
        if r.returncode != 0:
            continue
        import relion_fsc
        t = relion_fsc.read_star_fsc(root + ".star")
        rf = np.array(t[F_STAR["resolution"]])[1:]
        rc = np.array(t[F_STAR["corrected"]])[1:]
        out.append(inv(first_crossing(rf, rc, 0.143)))
    return out


# ----------------------------------------------------------------------------- analysis

def dip_shells(freq, fsc, lattice_f):
    """Shells (1-based ROUND index) below the lattice shell where fsc < 0.143."""
    return [k + 1 for k, (f, v) in enumerate(zip(freq, fsc)) if f < lattice_f * 0.97 and v < 0.143]


def analyse_set(name, h1, h2, args, lattice_f):
    a, px = read_map(h1)
    b, _ = read_map(h2)
    n = a.shape[0]
    L = n * px
    wd = os.path.join(args.work, name)
    os.makedirs(os.path.join(wd, "masks"), exist_ok=True)
    rec = {"name": name, "half1": os.path.basename(h1), "half2": os.path.basename(h2),
           "box": n, "pixel_A": px, "lattice_A": args.spacing}

    # 1. VA vs ours
    va = va_fsc.run_va(args.va_src, h1, h2)
    ours = run_ours(args.js_root, h1, h2, os.path.join(wd, "ours_unmasked.json"))
    va_f = np.array(va["curves"]["level"])
    va_c = np.array(va["curves"]["fsc"])
    our_f = np.array(ours["freq"])
    our_c = np.array(ours["curves"]["unmasked"])
    # Attribution chain, one change at a time from VA to ours (numpy, float64):
    #   va_np        VA bins (i,i+1] at (i+1)/L, half-space ky>=0, first-5 <=0 -> 1   (= VA)
    #   va_unforced  ... without the <=0 -> 1 rule
    #   va_rfft      ... and with our half-space kx>=0 instead of VA's ky>=0
    #   round_rfft   ... and with ROUND bins at k/L                                    (= ours)
    def va_curve(space, force):
        _, c = fsc_numpy(a, b, "va", space)
        c = np.concatenate([[1.0], c])                               # VA prepends the origin
        forced = [i for i in range(5) if c[i] <= 0]
        if force:
            c[forced] = 1.0
        return c, forced
    va_np, va_forced = va_curve("va_y", True)
    va_raw, _ = va_curve("va_y", False)
    va_rfft, _ = va_curve("rfft_x", False)
    _, np_round = fsc_numpy(a, b, "round", "rfft_x")
    # Fourier band that carries any power: shells beyond a hard low-pass are round-off only.
    sp0 = shell_power(a, b)
    Pn = np.array(sp0["P"]) / max(sp0["P"])
    band = [k for k, p in zip(sp0["shell"], Pn) if p > 1e-10]       # amplitude > 1e-5 of peak
    k_band = max(band)
    inband = np.arange(len(our_c)) < k_band                          # our index k-1 <-> shell k
    chain = {}
    for lab, fr, cu in (("VA (actual)", va_f, va_c), ("numpy: VA bins, VA half-space, VA <=0->1", va_f, va_np),
                        ("numpy: VA bins, VA half-space", va_f, va_raw),
                        ("numpy: VA bins, our half-space (kx>=0)", va_f, va_rfft),
                        ("numpy: ROUND bins, our half-space (= ours)", our_f, np_round),
                        ("ours (actual)", our_f, our_c)):
        chain[lab] = {"0.143_A": inv(first_crossing(fr, cu, 0.143)),
                      "0.5_A": inv(first_crossing(fr, cu, 0.5)),
                      "sustained_0.143_A": inv(sustained_crossing(fr, cu))}
    # VA's own shell membership vs the full sphere (VA drops/misplaces boundary voxels)
    from va.validationanalysis import ValidationAnalysis
    _o = ValidationAnalysis.__new__(ValidationAnalysis)
    zz, yy, xx = np.indices((n, n, n))
    dd = np.sqrt((zz - n // 2) ** 2 + (yy - n // 2) ** 2 + (xx - n // 2) ** 2)
    census = []
    for i in range(n // 2):
        got = {tuple(v) for v in _o.generate_shell(i, i + 1, (n, n, n))}
        half = {tuple(v) for v in np.argwhere((dd > i) & (dd <= i + 1) & (yy >= n // 2) & (zz > 0) & (xx > 0))}
        census.append({"shell": f"({i},{i + 1}]", "va": len(got), "exact_half_space": len(half),
                       "va_extra": len(got - half), "va_missing": len(half - got)})

    hb_ours = np.array([halfbit_for_shell(k - 1) for k in range(1, len(our_c) + 1)])
    ts_ours = np.array([threesig_for_shell(k - 1) for k in range(1, len(our_c) + 1)])
    crossings = {}
    for lab, thr_o, key in (("0.143", 0.143, "0.143"), ("0.5", 0.5, "0.5"),
                            ("half-bit", hb_ours, "halfbit"), ("3-sigma", ts_ours, "threesig")):
        vx = va["intersections"][key]["x"]
        crossings[lab] = {"va_A": inv(vx), "ours_A": inv(first_crossing(our_f, our_c, thr_o)),
                          "ours_summary_A": ours["summary"].get(
                              {"0.143": "res_0143", "0.5": "res_05", "half-bit": "res_halfbit",
                               "3-sigma": "res_threesigma"}[lab])}
    # VA rounds its levels to 4 dp: pair each of our points with the VA level within 1e-4
    oi = [k for k, f in enumerate(our_f) if np.min(np.abs(va_f - f)) < 1e-4]
    vi = [int(np.argmin(np.abs(va_f - our_f[k]))) for k in oi]
    common = our_f[oi]
    keep = [j for j, k in enumerate(oi) if inband[k]]
    diff_plot = np.abs(va_c[vi] - our_c[oi])[keep]
    common = common[keep]
    va_in = np.array([f <= k_band / L + 1e-9 for f in va_f])
    rec["va_vs_ours"] = {
        "va_version": va["va_version"],
        "crossings": crossings,
        "sustained_0143_A": {"va": inv(sustained_crossing(va_f, va_c)),
                             "ours": inv(sustained_crossing(our_f, our_c))},
        "band_limit_shell": int(k_band),
        "band_limit_A": float(L / k_band),
        "max_abs_diff_same_frequency": float(diff_plot.max()),
        "max_abs_diff_at_A": float(1 / common[int(np.argmax(diff_plot))]),
        "numpy_round_vs_ours_max_inband": float(np.max(np.abs(np_round - our_c)[inband])),
        "numpy_round_vs_ours_max_beyond_band": float(np.max(np.abs(np_round - our_c)[~inband])),
        "numpy_va_vs_va_max_inband": float(np.max(np.abs(va_np - va_c)[va_in])),
        "numpy_va_vs_va_median_inband": float(np.median(np.abs(va_np - va_c)[va_in])),
        "attribution_chain": chain,
        "va_shell_census": census,
        "ours_last_value_beyond_band": float(our_c[-1]),
        "va_last_value_beyond_band": float(va_c[-1]),
        "va_points_forced_to_1": [{"index": i, "freq": float(va_f[i]), "raw": float(va_raw[i])}
                                  for i in va_forced],
        "va_checks": va["checks"]["FSC"],
        "va_assessment": va["assessment"]["FSC_issue"]["message"],
        "ours_shape": ours["unmasked_shape"],
        "ours_findings": [f["check"] for f in ours["findings"]],
        "curves": {"va_freq": va_f.tolist(), "va_fsc": va_c.tolist(),
                   "va_fsc_unforced": va_raw.tolist(),
                   "ours_freq": our_f.tolist(), "ours_fsc": our_c.tolist()},
    }

    # Randomisation boundary, ours (JS) vs RELION, for the shell s where unmasked FSC < 0.8.
    #   old JS rule (before the peer fix): ROUND(r) > s (r >= s + 0.5); corrected only for shells > s + 2
    #   RELION : randomise r² >= s²       (r >= s);       corrected for shells >= s + 2
    below = [k + 1 for k, v in enumerate(our_c) if v < 0.8]
    if below:
        s = below[0]
        rr = _radius(n)
        shr = np.floor(rr + 0.5).astype(int)
        per = []
        for k in range(max(1, s - 1), min(n // 2, s + 3) + 1):
            in_k = shr == k
            per.append({"shell": k, "voxels": int(in_k.sum()),
                        "randomised_ours": int((in_k & (shr > s)).sum()),
                        "randomised_relion": int((in_k & (rr >= s)).sum())})
        # black-box: the peer JS's randomizePacked, counted per shell (only if it exposes beyondShell)
        jsc = os.path.join(wd, "js_randomisation_check.json")
        r_ = subprocess.run(["node", os.path.join(HERE, "verify_randomisation.mjs"), "--js-root", args.js_root,
                             "--n", str(n), "--shell", str(s), "--out", jsc], capture_output=True, text=True)
        if r_.returncode == 0:
            with open(jsc) as fh:
                cj = json.load(fh)
            for p_ in per:
                p_["randomised_js_measured"] = int(cj["changed"].get(str(p_["shell"]), 0))
        rec["randomisation_boundary"] = {
            "shell_unmasked_below_0.8": s, "per_shell": per,
            "first_corrected_shell_ours": s + 3, "first_corrected_shell_relion": s + 2,
            "first_corrected_A_ours": float(L / (s + 3)), "first_corrected_A_relion": float(L / (s + 2))}

    # 2. signal per shell
    sp = shell_power(a, b)
    S, N = np.array(sp["S"]), np.array(sp["N"])
    sp["SSNR"] = (S / np.where(N > 0, N, np.nan)).tolist()
    sp["freq"] = (np.array(sp["shell"]) / L).tolist()
    rec["signal"] = sp
    rec["dip_shells_unmasked"] = dip_shells(our_f, our_c, lattice_f)

    # 3./4. masking series
    lat_k0 = int(round(lattice_f * L))
    band0 = list(range(2, lat_k0 - 1))
    u_real, u_null, u_sd = dip_band_null(a, b, np.ones_like(a), band0)
    rec["dip_band_unmasked"] = {"shells": band0, "fsc": u_real.tolist(), "null": u_null.tolist(),
                                "null_sd": u_sd.tolist()}
    rows = []
    for mname, kind, params, m in build_masks(n, px, 0.5 * (a + b)):
        mp = os.path.join(wd, "masks", mname + ".mrc")
        write_map(mp, m, px)
        o = run_ours(args.js_root, h1, h2, os.path.join(wd, f"ours_{mname}.json"), mp)
        # headline: the peer's dip-tested curve when it provides one (>= 99953e2), else RELION-style
        corr = np.array(o["curves"].get("tested") or o["curves"]["corrected"])
        corr_relion_style = np.array(o["curves"]["corrected"])
        masked = np.array(o["curves"]["masked"])
        rand = np.array(o["curves"].get("random") or [np.nan] * len(corr))
        rs = o["randShell"]
        dips = dip_shells(our_f, corr, lattice_f)
        rl = run_relion(args.relion, h1, h2, mp, px, os.path.join(wd, f"relion_{mname}"))
        rl_first = rl_dips = None
        if rl and "corrected" in rl:
            rf, rc = np.array(rl["freq"])[1:], np.array(rl["corrected"])[1:]
            rl_first = inv(first_crossing(rf, rc, 0.143))
            rl_dips = dip_shells(rf, rc, lattice_f)
        # VA on mask-multiplied half maps (what a masked deposition would show)
        m1, m2 = os.path.join(wd, "masked_h1.mrc"), os.path.join(wd, "masked_h2.mrc")
        write_map(m1, a * m, px)
        write_map(m2, b * m, px)
        vam = va_fsc.run_va(args.va_src, m1, m2)
        lat_k = int(round(lattice_f * L))
        band = list(range(2, lat_k - 1))                    # shells between shell 1 and the lattice flank
        mreal, mnull, msd = dip_band_null(a, b, m, band)
        mcorr = (mreal - mnull) / (1 - mnull)
        # The peer's own dip test (>= 0356991): its band (parsed from the label), its averaged null,
        # its tested values and testability, against a 20-draw null of ours on exactly that band.
        peer = None
        mm = re.search(r"dip shells (\d+)-(\d+) tested", o.get("label") or "")
        if mm:
            jb = list(range(int(mm.group(1)), int(mm.group(2)) + 1))
            _, my_null, my_sd = dip_band_null(a, b, m, jb)
            jm = np.array(o["curves"]["masked"])
            jn = np.array(o["curves"]["dipNull"])
            jt = np.array(o["curves"]["tested"])
            my_t = (jm[[k - 1 for k in jb]] - my_null) / (1 - my_null)
            peer = {"band": jb, "js_null": [float(jn[k - 1]) for k in jb],
                    "js_tested": [float(jt[k - 1]) for k in jb],
                    "ref20_null": my_null.tolist(), "ref20_null_sd": my_sd.tolist(),
                    "ref20_tested": my_t.tolist(),
                    "dip_testable": o["summary"].get("dip_testable"), "js_dip": o["summary"].get("dip")}
        rows.append({
            "peer_dip_test": peer,
            "dip_band_shells": band,
            "dip_band_masked": mreal.tolist(), "dip_band_null": mnull.tolist(),
            "dip_band_null_sd": msd.tolist(), "dip_band_corrected": mcorr.tolist(),
            "dip_gone_after_band_null": bool(np.all(mcorr >= 0.143)),
            "mask": mname, "kind": kind, "params": params,
            "fraction_inside": o["mask"]["fraction_inside"],
            "randShell": rs,
            "corrected_first_0143_A": inv(first_crossing(our_f, corr, 0.143)),
            "relion_style_corrected_first_0143_A": inv(first_crossing(our_f, corr_relion_style, 0.143)),
            "js_summary_res_0143_A": o["summary"].get("res_0143"),
            "js_dip": o["summary"].get("dip"), "js_dip_relion_curve": o["summary"].get("dip_relion_curve"),
            "relion_seed_sweep_first_0143_A": relion_seed_sweep(args, h1, h2, mp, px, wd, mname),
            "corrected_sustained_0143_A": inv(sustained_crossing(our_f, corr)),
            "masked_uncorrected_first_0143_A": inv(first_crossing(our_f, masked, 0.143)),
            "dip_shells_corrected": dips,
            "dip_gone": len(dips) == 0,
            "dip_shells_left_uncorrected": [k for k in rec["dip_shells_unmasked"]
                                            if rs is None or k <= rs + 2],
            "random_at_unmasked_dip_shells": {str(k): float(rand[k - 1])
                                              for k in rec["dip_shells_unmasked"]},
            "random_at_lattice_shell": float(rand[lat_k - 1]) if lat_k - 1 < len(rand) else None,
            "max_abs_random_below_sustained": float(np.nanmax(np.abs(
                rand[[k for k in range(len(rand)) if rs and k + 1 > rs and
                      (inv(sustained_crossing(our_f, corr)) is None or
                       our_f[k] <= 1 / inv(sustained_crossing(our_f, corr)))]]
            ))) if rs and np.isfinite(rand).any() else None,
            "flags": [f["check"] for f in o["findings"]],
            "relion_corrected_first_0143_A": rl_first,
            "relion_dip_shells": rl_dips,
            "relion_randomise_from_A": rl.get("randomise_from_A") if rl else None,
            "va_on_masked_halves_0143_A": inv(vam["intersections"]["0.143"]["x"]),
            "va_on_masked_halves_assessment": vam["assessment"]["FSC_issue"]["message"],
            "curves": {"corrected": corr.tolist(), "masked": masked.tolist(),
                       "random": [None if not np.isfinite(x) else float(x) for x in rand],
                       "relion_corrected": (rl or {}).get("corrected"),
                       "relion_random": (rl or {}).get("random")},
        })
    rec["masks"] = rows

    # 5. the peer tool's spherical radius search (same radii, 6 Å edge), box and density centres
    sph = {r["params"]["radius_A"]: r for r in rows if r["kind"] == "sphere" and r["params"]["edge_A"] == 6.0}
    radii = sorted(sph)
    rec["mask_search"] = {}
    for centre in ("box", "density"):
        js = os.path.join(wd, f"mask_search_{centre}.json")
        subprocess.run(["node", os.path.join(HERE, "mask_search.mjs"), "--js-root", args.js_root,
                        "--half1", h1, "--half2", h2, "--radii", ",".join(f"{x:g}" for x in radii),
                        "--edge", "6", "--center", centre, "--out", js], check=True, capture_output=True)
        with open(js) as fh:
            ms = json.load(fh)
        out_rows = []
        for row in ms["rows"]:
            mine = sph.get(row["radius"])
            out_rows.append({
                "radius_A": row["radius"], "fraction_inside": row.get("fraction_inside"),
                "first_0143_A": row.get("res_0143"), "last_0143_A": row.get("res_0143_last"),
                "dip": row.get("dip"), "dip_testable": row.get("dip_testable"), "flags": row.get("flags"),
                "max_abs_diff_vs_study_sphere": (float(np.max(np.abs(np.array(row.get("tested") or row["corrected"]) -
                                                 np.array(mine["curves"]["corrected"]))))
                                                 if (mine and centre == "box") else None),
                "dip_gone_after_band_null_study": mine["dip_gone_after_band_null"] if mine else None})
        rec["mask_search"][centre] = {"center": ms["center"], "unmasked": {
            "first_0143_A": ms["unmasked"].get("res_0143"), "last_0143_A": ms["unmasked"].get("res_0143_last"),
            "dip": ms["unmasked"].get("dip")}, "rows": out_rows}
    return rec


# ----------------------------------------------------------------------------- figures

def fig_compare(rec, out, lattice_f):
    c = rec["va_vs_ours"]["curves"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    a.plot(c["va_freq"], c["va_fsc"], "o-", color="#c0392b", label="EMDB VA (shell (i,i+1] at outer edge)")
    forced = rec["va_vs_ours"]["va_points_forced_to_1"]
    for p in forced:
        a.plot(p["freq"], p["raw"], "x", color="#c0392b", ms=9)
        a.annotate(f"VA forces {p['raw']:.2f} → 1", (p["freq"], p["raw"]), xytext=(6, -12),
                   textcoords="offset points", fontsize=8, color="#c0392b")
    a.plot(c["ours_freq"], c["ours_fsc"], "s-", color="#2c3e50", ms=4,
           label="ours, unmasked (ROUND shell k at k/L)")
    for t, ls in ((0.143, "-."), (0.5, ":")):
        a.axhline(t, color="grey", ls=ls, lw=0.8)
    a.axvline(lattice_f, color="#27ae60", lw=1, ls="--")
    a.text(lattice_f, 1.02, f"{1/lattice_f:.0f} Å lattice", color="#27ae60", fontsize=8, ha="center")
    a.set_xlabel("spatial frequency (1/Å)")
    a.set_ylabel("FSC")
    a.set_ylim(-0.2, 1.08)
    a.legend(fontsize=7, loc="upper right")
    a.set_title(f"{rec['name']}: unmasked half-map FSC", fontsize=10)

    s = rec["signal"]
    b = ax[1]
    f = np.array(s["freq"])
    b.semilogy(f, np.array(s["P"]), "-", color="#7f8c8d", label="P  total power / half")
    b.semilogy(f, np.clip(np.array(s["S"]), 1e-12, None), "o-", color="#2c3e50", ms=3, label="S  cross-power (signal)")
    b.semilogy(f, np.clip(np.array(s["N"]), 1e-12, None), "s--", color="#c0392b", ms=3, label="N  = P − S (noise)")
    b.axvline(lattice_f, color="#27ae60", lw=1, ls="--")
    for k in rec["dip_shells_unmasked"]:
        b.axvspan((k - 0.5) / (rec["box"] * rec["pixel_A"]), (k + 0.5) / (rec["box"] * rec["pixel_A"]),
                  color="#f39c12", alpha=0.15, lw=0)
    b.set_xlabel("spatial frequency (1/Å)")
    b.set_ylabel("mean power per voxel")
    b.legend(fontsize=7)
    b.set_title("signal and noise per shell (shaded: shells below 0.143 before the lattice)", fontsize=9)
    fig.tight_layout()
    p = os.path.join(out, f"va_vs_ours_{rec['name']}.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_masks(rec, out, lattice_f):
    f = np.array(rec["va_vs_ours"]["curves"]["ours_freq"])
    pick = ["sph_R43_W6", "sph_R72_W6", "sph_R100_W12", "sg_sphere_r6px_s2px",
            "map_lp20_t1_e7", "map_lp40_t1_e14_inR72"]
    byname = {r["mask"]: r for r in rec["masks"]}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(f, rec["va_vs_ours"]["curves"]["ours_fsc"], "k-", lw=2, label="unmasked")
    for i, nm in enumerate(pick):
        if nm in byname:
            ax[0].plot(f, byname[nm]["curves"]["corrected"], "-", lw=1.2, color=plt.cm.viridis(i / len(pick)), label=nm)
            r = [np.nan if v is None else v for v in byname[nm]["curves"]["random"]]
            ax[1].plot(f, r, "-", lw=1.2, color=plt.cm.viridis(i / len(pick)), label=nm)
    for a_ in ax[:2]:
        a_.axhline(0.143, color="grey", ls="-.", lw=0.8)
        a_.axhline(0, color="grey", lw=0.5)
        a_.axvline(lattice_f, color="#27ae60", ls="--", lw=1)
        a_.set_xlabel("spatial frequency (1/Å)")
    ax[0].set_ylabel("FSC")
    ax[0].set_title("ours: masked, phase-randomisation corrected", fontsize=10)
    ax[0].legend(fontsize=6.5)
    ax[1].set_title("ours: phase-randomised masked FSC (should be ~0)", fontsize=10)
    ax[1].set_ylim(-0.3, 1.05)
    # heat map: sustained corrected 0.143 vs radius x edge, marking dip survival
    R = sorted({r["params"]["radius_A"] for r in rec["masks"] if r["kind"] == "sphere"})
    W = sorted({r["params"]["edge_A"] for r in rec["masks"] if r["kind"] == "sphere"})
    Z = np.full((len(R), len(W)), np.nan)
    for r in rec["masks"]:
        if r["kind"] == "sphere":
            i, j = R.index(r["params"]["radius_A"]), W.index(r["params"]["edge_A"])
            Z[i, j] = r["corrected_first_0143_A"] or np.nan
            mark = "" if r["dip_gone"] else "dip"
            lab = "never\n< 0.143" if np.isnan(Z[i, j]) else f"{Z[i, j]:.0f}\n{mark}"
            ax[2].text(j, i, lab, ha="center", va="center", fontsize=7,
                       color="k" if np.isnan(Z[i, j]) else "w")
    im = ax[2].imshow(Z, origin="lower", cmap="magma_r", aspect="auto")
    ax[2].set_xticks(range(len(W)), [f"{w:.0f}" for w in W])
    ax[2].set_yticks(range(len(R)), [f"{r:.0f}" for r in R])
    ax[2].set_xlabel("cosine edge (Å)")
    ax[2].set_ylabel("sphere radius (Å)")
    ax[2].set_title("first corrected 0.143 crossing (Å)", fontsize=10)
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.suptitle(rec["name"], fontsize=11)
    fig.tight_layout()
    p = os.path.join(out, f"mask_series_{rec['name']}.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- tables

def tables_md(recs):
    L = ["# EMDB VA vs ours, and the masking series", "",
         "Generated by `va_mask_study.py`; numbers in Å unless stated. 'first' = the first "
         "downward 0.143 crossing (what VA and ours report); 'sustained' = the crossing after "
         "which the curve never comes back above 0.143.", ""]
    for r in recs:
        v = r["va_vs_ours"]
        L += [f"## {r['name']} ({r['half1']}, {r['half2']}; {r['box']}³ at {r['pixel_A']:.2f} Å/px)", "",
              "### Unmasked: VA vs ours", "",
              "| threshold | VA | ours | ours (summary) |", "|---|---|---|---|"]
        for k, c in v["crossings"].items():
            L.append(f"| {k} | {fmtA(c['va_A'])} | {fmtA(c['ours_A'])} | {fmtA(c['ours_summary_A'])} |")
        L += ["", f"- sustained 0.143: VA {fmtA(v['sustained_0143_A']['va'])}, ours "
                  f"{fmtA(v['sustained_0143_A']['ours'])}",
              f"- band limit: power vanishes beyond shell {v['band_limit_shell']} ({v['band_limit_A']:.1f} Å); "
              f"the last points are round-off (VA ends at {v['va_last_value_beyond_band']:+.4f}, ours at "
              f"{v['ours_last_value_beyond_band']:+.4f})",
              f"- largest |VA − ours| at the same plotted frequency, inside the band: "
              f"{v['max_abs_diff_same_frequency']:.3f} (at {v['max_abs_diff_at_A']:.1f} Å)",
              f"- reproduction: numpy (ROUND, kx≥0) vs ours max {v['numpy_round_vs_ours_max_inband']:.1e} in band "
              f"({v['numpy_round_vs_ours_max_beyond_band']:.1e} beyond: float32 staging of round-off); numpy "
              f"(VA bins, ky≥0, ≤0→1) vs VA median {v['numpy_va_vs_va_median_inband']:.0e}, max "
              f"{v['numpy_va_vs_va_max_inband']:.0e} in band (VA rounds to 4 dp and drops a few boundary voxels)",
              "", "Attribution, one change at a time from VA to ours:", "",
              "| curve | first 0.143 | 0.5 | sustained 0.143 |", "|---|---|---|---|"]
        for lab, c in v["attribution_chain"].items():
            L.append(f"| {lab} | {fmtA(c['0.143_A'])} | {fmtA(c['0.5_A'])} | {fmtA(c['sustained_0.143_A'])} |")
        bad = [c for c in v["va_shell_census"] if c["va_extra"] or c["va_missing"]]
        L += ["", "VA shell census (generate_shell vs the exact half-space ky ≥ 0): " + (", ".join(
            f"{c['shell']} +{c['va_extra']}/−{c['va_missing']}" for c in bad) or "exact"), ""]
        L += [
              f"- VA points forced to 1: " + (", ".join(
                  f"index {p['index']} ({1/p['freq']:.0f} Å, raw {p['raw']:.3f})"
                  for p in v["va_points_forced_to_1"]) or "none"),
              f"- VA shape metrics: {v['va_checks']} → {v['va_assessment']}",
              f"- ours shape metrics: " + ", ".join(f"{k}={x:.3g}" for k, x in v["ours_shape"].items())
              + f" → {v['ours_findings']}",
              f"- unmasked shells below 0.143 before the lattice shell: {r['dip_shells_unmasked']}", ""]
        rb = r.get("randomisation_boundary")
        if rb:
            L += [f"Randomisation boundary (unmasked FSC first < 0.8 at shell {rb['shell_unmasked_below_0.8']}): "
                  f"ours corrects from shell {rb['first_corrected_shell_ours']} ({rb['first_corrected_A_ours']:.1f} Å), "
                  f"RELION from shell {rb['first_corrected_shell_relion']} ({rb['first_corrected_A_relion']:.1f} Å).", "",
                  "| shell | voxels | randomised (old JS rule) | randomised (RELION rule) | randomised by the JS under test (measured) |",
                  "|---|---|---|---|---|"]
            L += [f"| {p['shell']} | {p['voxels']} | {p['randomised_ours']} | {p['randomised_relion']} | "
                  f"{p.get('randomised_js_measured', 'n/a')} |" for p in rb["per_shell"]]
            L.append("")
        sg = r["signal"]
        L += ["Signal per shell (unmasked; S = cross-power, N = P − S):", "",
              "| shell | Å | voxels | S/P | SSNR = S/N |", "|---|---|---|---|---|"]
        for k, cnt, P_, S_, ssnr in zip(sg["shell"], sg["count"], sg["P"], sg["S"], sg["SSNR"]):
            if k <= r["va_vs_ours"]["band_limit_shell"]:
                L.append(f"| {k} | {r['box'] * r['pixel_A'] / k:.1f} | {cnt} | {S_ / P_:+.3f} | "
                         f"{'n/a' if ssnr is None or not np.isfinite(ssnr) else f'{ssnr:.2f}'} |")
        L += ["",
              "### Masking series (ours; RELION alongside)", "",
              "Columns: 'first corr.' uses the JS headline (dip-tested where available); 'RELION-style' its "
              "RELION-corrected curve; 'RELION seeds' = RELION's first crossing over --random_seed 1..N.", "",
              "| mask | inside | rand. from shell | first corr. 0.143 | RELION-style | RELION seeds (min–max) | sustained | masked uncorr. | dip shells left | dip shells never corrected | rand. FSC at dip shells | RELION first | RELION dip shells | VA on masked halves | flags |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in r["masks"]:
            rd = ", ".join(f"{k}:{x:+.2f}" for k, x in m["random_at_unmasked_dip_shells"].items())
            L.append(
                f"| {m['mask']} | {m['fraction_inside']:.2f} | {m['randShell']} | "
                f"{fmtA(m['corrected_first_0143_A'])} | {fmtA(m['relion_style_corrected_first_0143_A'])} | "
                f"{seedtxt(m['relion_seed_sweep_first_0143_A'])} | {fmtA(m['corrected_sustained_0143_A'])} | "
                f"{fmtA(m['masked_uncorrected_first_0143_A'])} | {m['dip_shells_corrected'] or '—'} | "
                f"{m['dip_shells_left_uncorrected'] or '—'} | {rd} | {fmtA(m['relion_corrected_first_0143_A'])} | "
                f"{m['relion_dip_shells'] if m['relion_dip_shells'] is not None else 'n/a'} | "
                f"{fmtA(m['va_on_masked_halves_0143_A'])} | "
                f"{', '.join(x.split('/')[-1] for x in m['flags'] if x.startswith('mask/')) or '—'} |")
        du = r["dip_band_unmasked"]
        L += ["", "### Dip-band null: is the recovery in the dip shells injected by the mask?", "",
              f"Only shells {du['shells']} are phase-randomised (independently per half, 20 draws); "
              "the lowest shell and the lattice shells are kept; then the mask is applied. "
              "'null' = mean FSC of the randomised pair in each shell (what the mask injects); "
              "'corr.' = (masked − null)/(1 − null). Unmasked: FSC "
              + ", ".join(f"s{k} {x:+.2f}" for k, x in zip(du["shells"], du["fsc"]))
              + "; null " + ", ".join(f"s{k} {x:+.2f}±{sd:.2f}" for k, x, sd in zip(du["shells"], du["null"], du["null_sd"])), "",
              "| mask | masked FSC | null (mask-injected) | corrected | dip gone after null |",
              "|---|---|---|---|---|"]
        for m in r["masks"]:
            sk = m["dip_band_shells"]
            L.append(f"| {m['mask']} | " + " ".join(f"{x:+.2f}" for x in m["dip_band_masked"]) + " | "
                     + " ".join(f"{x:+.2f}" for x in m["dip_band_null"]) + " | "
                     + " ".join(f"{x:+.2f}" for x in m["dip_band_corrected"]) + " | "
                     + ("yes" if m["dip_gone_after_band_null"] else "no") + " |")
        pr = [m for m in r["masks"] if m.get("peer_dip_test")]
        if pr:
            L += ["### Peer dip test (its band, averaged null, testability) vs a 20-draw reference null on the same band", "",
                  f"Peer null draws: {DIP_DRAWS or 'JS default'}.", "",
                  "| mask | band | testable | dip | null: peer | null: 20-draw mean ± sd | tested: peer | tested: 20-draw | max |Δnull|/sd |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for m in pr:
                q = m["peer_dip_test"]
                z = max(abs(x - y) / max(sd, 1e-6) for x, y, sd in zip(q["js_null"], q["ref20_null"], q["ref20_null_sd"]))
                L.append(f"| {m['mask']} | {q['band']} | {q['dip_testable']} | {q['js_dip']} | "
                         + " ".join(f"{x:+.2f}" for x in q["js_null"]) + " | "
                         + " ".join(f"{x:+.2f}±{sd:.2f}" for x, sd in zip(q["ref20_null"], q["ref20_null_sd"])) + " | "
                         + " ".join(f"{x:+.2f}" for x in q["js_tested"]) + " | "
                         + " ".join(f"{x:+.2f}" for x in q["ref20_tested"]) + f" | {z:.1f} |")
            nt = sum(1 for m in pr if m["peer_dip_test"]["dip_testable"] is False)
            L += ["", f"Untestable: {nt}/{len(pr)} masks; dip_hidden: "
                  f"{sum('mask/dip_hidden' in m['flags'] for m in r['masks'])}; dip_untestable flag: "
                  f"{sum('mask/dip_untestable' in m['flags'] for m in r['masks'])}.", ""]
        for centre, ms in r.get("mask_search", {}).items():
            u = ms["unmasked"]
            L += [f"### Peer radius search (emdb-predep-web maskSearch, centre = {centre} {ms['center']}, 6 Å edge)", "",
                  f"Unmasked: first {fmtA(u['first_0143_A'])}, last {fmtA(u['last_0143_A'])}, dip = {u['dip']}", "",
                  "| radius | inside | first 0.143 | last 0.143 | dip (tool) | testable | dip gone after band null (study) | flags | max |Δ| vs study sphere |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for x in ms["rows"]:
                d = x["max_abs_diff_vs_study_sphere"]
                L.append(f"| {x['radius_A']:g} | {x['fraction_inside']:.2f} | {fmtA(x['first_0143_A'])} | "
                         f"{fmtA(x['last_0143_A'])} | {x['dip']} | {x.get('dip_testable')} | {x['dip_gone_after_band_null_study']} | "
                         f"{', '.join(x['flags']) or '—'} | {'n/a' if d is None else f'{d:.1e}'} |")
            L.append("")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--va-src", required=True)
    ap.add_argument("--js-root", required=True)
    ap.add_argument("--set", action="append", required=True, help="name=half1.mrc,half2.mrc")
    ap.add_argument("--out", required=True, help="figures + tables")
    ap.add_argument("--work", required=True, help="scratch: masks, per-run JSON (stays local)")
    ap.add_argument("--spacing", type=float, default=33.0, help="lattice repeat (Å)")
    ap.add_argument("--dip-draws", type=int, default=None,
                    help="draws for the JS dip-band null (default: the JS default)")
    ap.add_argument("--relion-seeds", type=int, default=10,
                    help="RELION --random_seed sweep length for --seed-masks")
    ap.add_argument("--seed-masks", nargs="*", default=["sph_R86_W0", "sph_R86_W6"],
                    help="masks to run the RELION seed sweep on")
    ap.add_argument("--relion", default=shutil.which("relion_postprocess") or
                    os.path.join(os.environ.get("RELION_BIN", ""), "relion_postprocess"))
    args = ap.parse_args()
    global DIP_DRAWS
    DIP_DRAWS = args.dip_draws
    args.va_src = os.path.abspath(args.va_src)
    if not (args.relion and os.path.exists(args.relion)):
        print("relion_postprocess not found: RELION columns will be n/a")
        args.relion = None
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    lattice_f = 1.0 / args.spacing
    recs = []
    for s in args.set:
        name, pair = s.split("=", 1)
        h1, h2 = pair.split(",")
        print(f"== {name}")
        rec = analyse_set(name, h1, h2, args, lattice_f)
        rec["figures"] = [fig_compare(rec, args.out, lattice_f), fig_masks(rec, args.out, lattice_f)]
        recs.append(rec)
        v = rec["va_vs_ours"]["crossings"]["0.143"]
        print(f"   0.143: VA {fmtA(v['va_A'])} Å, ours {fmtA(v['ours_A'])} Å; "
              f"dip shells {rec['dip_shells_unmasked']}; {len(rec['masks'])} masks")
    with open(os.path.join(args.out, "va_mask_study.json"), "w") as fh:
        json.dump(recs, fh, indent=1, default=float)
    with open(os.path.join(args.out, "VA_MASK_STUDY_TABLES.md"), "w") as fh:
        fh.write(tables_md(recs))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
