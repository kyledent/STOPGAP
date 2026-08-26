#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Resample (interpolate) half-maps onto a finer grid, e.g. a coarse binning -> ~1 Å/px.

Two methods, deliberately both available because they differ in a way that matters here:

``fourier`` (default)
    Band-limited (sinc) interpolation — ``scipy.signal.resample`` along each axis, i.e.
    zero-padding in Fourier space. **Exact**: it adds no information and changes no measured
    Fourier coefficient, so every FSC number over the measured band is preserved. Everything
    beyond the original Nyquist is *exactly zero*.

``spline``
    Cubic-spline interpolation in real space (``scipy.ndimage.map_coordinates``). This is what
    most "rescale the map" tools do. It is *not* exact: the spline kernel damps the measured
    band slightly and leaks a little energy above the original Nyquist, so the FSC does move.

The box is snapped to a **5-smooth** (regular) FFT size by default, because a prime box makes
every downstream FFT several times slower (a 229³ box is prime: 1.7 s per FFT against
0.76 s at 240³).

Usage:
    python3 resample.py --maps <src> --out <dst> [--target-px 1.0] [--method fourier|spline]
"""
from __future__ import annotations

import argparse
import json
import os

import mrcfile
import numpy as np

def map_names(mapdir):
    """Every ``ref_*.mrc`` in the directory, half-maps first (iterations are discovered)."""
    names = sorted(f[:-4] for f in os.listdir(mapdir)
                   if f.startswith("ref_") and f.endswith(".mrc"))
    if not names:
        raise SystemExit(f"no ref_*.mrc found in {mapdir}")
    return sorted(names, key=lambda n: ("_A_" not in n and "_B_" not in n, n))


def next_regular(n):
    """Smallest 5-smooth integer >= n (fast FFT size); also keep it even."""
    def is_regular(m):
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        return m == 1
    m = int(np.ceil(n))
    if m % 2:
        m += 1
    while not is_regular(m):
        m += 2
    return m


def fourier_resample(vol, new_box):
    """Band-limited resampling: separable ``scipy.signal.resample`` on each axis."""
    from scipy.signal import resample
    out = vol
    for axis in range(3):
        out = resample(out, new_box, axis=axis)
    return np.real(out)


def spline_resample(vol, new_box, order=3):
    """Cubic-spline real-space interpolation onto the new grid (same physical extent)."""
    from scipy.ndimage import map_coordinates
    n = vol.shape[0]
    scale = n / new_box
    # sample the new grid at the same physical positions (cell-centred convention)
    g = (np.arange(new_box) + 0.5) * scale - 0.5
    coords = np.meshgrid(g, g, g, indexing="ij")
    return map_coordinates(vol, np.array(coords), order=order, mode="grid-constant", cval=0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", required=True, help="output directory for the resampled maps")
    ap.add_argument("--target-px", type=float, default=1.0, help="target Å/px (default 1.0)")
    ap.add_argument("--box", type=int, default=None, help="force an output box size")
    ap.add_argument("--method", choices=("fourier", "spline"), default="fourier")
    ap.add_argument("--exact", action="store_true",
                    help="do not snap the box to a fast FFT size")
    args = ap.parse_args()

    names = map_names(args.maps)
    src = os.path.join(args.maps, names[0] + ".mrc")
    with mrcfile.open(src, permissive=True) as m:
        box0 = int(m.data.shape[0])
        px0 = float(m.voxel_size.x)
    extent = box0 * px0

    if args.box:
        box1 = int(args.box)
    else:
        want = extent / args.target_px
        box1 = int(round(want)) if args.exact else next_regular(want)
    px1 = extent / box1
    os.makedirs(args.out, exist_ok=True)
    print(f"{box0}³ @ {px0:.4f} Å/px  ->  {box1}³ @ {px1:.4f} Å/px "
          f"(extent {extent:.2f} Å preserved, method={args.method})")

    stats = {}
    for name in names:
        path = os.path.join(args.maps, name + ".mrc")
        if not os.path.exists(path):
            continue
        with mrcfile.open(path, permissive=True) as m:
            v = m.data.astype(np.float64)
        out = (fourier_resample(v, box1) if args.method == "fourier"
               else spline_resample(v, box1))
        dst = os.path.join(args.out, name + ".mrc")
        with mrcfile.new(dst, overwrite=True) as m:
            m.set_data(out.astype(np.float32))
            m.voxel_size = px1
        stats[name] = {"min": float(out.min()), "max": float(out.max()),
                       "mean": float(out.mean()), "std": float(out.std()),
                       "src_std": float(v.std())}
        print(f"  {name}: std {v.std():.5f} -> {out.std():.5f}")

    prov = {
        "source_maps": os.path.abspath(args.maps),
        "source_box": box0, "source_pixelsize_A": px0,
        "box": box1, "pixelsize_A": px1, "extent_A": extent,
        "method": args.method,
        "note": ("fourier = band-limited sinc interpolation (adds no information; every "
                 "measured Fourier coefficient is unchanged and everything beyond the "
                 "original Nyquist is exactly zero). spline = cubic real-space "
                 "interpolation (damps the measured band slightly and leaks above Nyquist)."),
        "stats": stats,
    }
    with open(os.path.join(args.out, "resample_provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
