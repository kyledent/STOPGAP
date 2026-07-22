# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Tube / helical power spectrum — port of the per-particle loop of tps_parallel_ps.m.

Per particle: bring the subtomogram into the reference frame (**cubic** rotation), swap X/Z
(`permute [3 2 1]`, the handedness/tube-axis orientation), build a bandpass-filtered copy,
mask both, then for each Z-slice pad it into a ``tube_edge`` frame, polar-unwrap it
(:func:`stopgap_py.geom.polar.cart2polar`), azimuthally centre it, and accumulate the
amplitude of the 2D FFT of each (boxsize x azimuth) plane. The accumulated spectrum reveals
helical layer-lines.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..geom.polar import cart2polar
from ..geom.rotate import rotate_cubic
from ..geom.shift import shift_vol


def _znorm(v, xp):
    return (v - v.mean()) / v.std(ddof=1)


def tube_geometry(tube_radius, boxsize):
    """Padding geometry for the polar unwrap. Returns (tube_edge, r, a, s1,e1,s2,e2)
    with 1-based inclusive MATLAB ranges."""
    tube_edge = int(2 * tube_radius + boxsize)
    r = tube_edge // 2
    a = tube_edge * 2
    s1 = tube_edge - boxsize + 1
    e1 = tube_edge
    s2 = (tube_edge - boxsize) // 2 + 1
    e2 = s2 + boxsize - 1
    return tube_edge, r, a, s1, e1, s2, e2


def accumulate_tps_particle(subtomo, shift, euler, bpf, mask, tube_radius, boxsize):
    """Per-particle contribution → (amp_unfilt, amp_filt), each ``(boxsize, a, r)``."""
    xp = backend.xp
    subtomo = xp.asarray(subtomo, dtype=backend.FLOAT)
    bpf = xp.asarray(bpf, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    x, y, z = (float(v) for v in shift)
    phi, psi, the = (float(v) for v in euler)

    sub = rotate_cubic(shift_vol(subtomo, [-x, -y, -z]), [-psi, -phi, -the])
    sub = _znorm(sub, xp)
    sub = xp.transpose(sub, (2, 1, 0))                       # permute [3 2 1] (X<->Z)
    filt = xp.real(xp.fft.ifftn(xp.fft.fftn(sub) * bpf))
    filt = _znorm(filt, xp)
    sub = sub * mask
    filt = filt * mask

    tube_edge, r, a, s1, e1, s2, e2 = tube_geometry(tube_radius, boxsize)
    out = []
    for vol in (sub, filt):
        unwrap = xp.zeros((r, a, boxsize), dtype=backend.FLOAT)
        for k in range(boxsize):
            tube_slice = xp.zeros((tube_edge, tube_edge), dtype=backend.FLOAT)
            tube_slice[s1 - 1:e1, s2 - 1:e2] = vol[:, :, k]
            pol = cart2polar(tube_slice)                    # (r, a)
            unwrap[:, :, k] = xp.roll(pol, a // 2, axis=1)  # azimuthal centre
        unwrap = xp.transpose(unwrap, (2, 1, 0))            # (boxsize, a, r)
        amp = xp.zeros((boxsize, a, r), dtype=backend.FLOAT)
        for k in range(r):
            amp[:, :, k] = xp.abs(xp.fft.ifftshift(xp.fft.fft2(unwrap[:, :, k])))
        out.append(amp.astype(backend.FLOAT))
    return out[0], out[1]
