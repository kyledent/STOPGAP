# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Cartesian → polar resampling — port of tom_cart2polar.m (2D).

Bilinearly resamples a 2D image onto a polar grid (``nradius x nphi``) centred at the
image centre. Used by the tube power-spectrum subprogram to unwrap each Z-slice before
the azimuthal FFT.

    nradius = max(nx, ny) / 2 ;  nphi = 4 * nradius
    r, phi  = ndgrid(0:nradius-1, 0 : 2pi/nphi : 2pi - 2pi/nphi)
    px = r*cos(phi) + nradius (+1) ;  py = r*sin(phi) + nradius (+1)   # centre
    pol = bilinear(I, px, py)
"""
from __future__ import annotations

import numpy as np

from .. import backend


def cart2polar(image):
    """Resample a 2D ``image`` to polar coordinates. ``tom_cart2polar.m``.

    Returns a ``(nradius, nphi)`` array on the active backend. Assumes the polar grid
    stays within the image (as the MATLAB source does; valid for even dims).
    """
    xp = backend.xp
    I = xp.asarray(image, dtype=backend.FLOAT)
    if I.ndim != 2:
        raise ValueError("cart2polar expects a 2D image (use cart2sph for 3D)")
    nx, ny = int(I.shape[0]), int(I.shape[1])
    nradius = max(nx, ny) // 2
    nphi = 4 * nradius

    r = xp.arange(nradius, dtype=backend.FLOAT)[:, None]
    phi = (xp.arange(nphi, dtype=backend.FLOAT) * (2 * np.pi / nphi))[None, :]
    # 0-based centre = nradius (MATLAB nradius+1 in 1-based)
    px = r * xp.cos(phi) + nradius
    py = r * xp.sin(phi) + nradius

    fpx = xp.floor(px).astype(xp.int64)
    fpy = xp.floor(py).astype(xp.int64)
    cpx = xp.ceil(px).astype(xp.int64)
    cpy = xp.ceil(py).astype(xp.int64)
    tx = px - fpx
    ty = py - fpy

    fpx = xp.clip(fpx, 0, nx - 1); cpx = xp.clip(cpx, 0, nx - 1)
    fpy = xp.clip(fpy, 0, ny - 1); cpy = xp.clip(cpy, 0, ny - 1)

    pol = ((1 - tx) * (1 - ty) * I[fpx, fpy]
           + tx * (1 - ty) * I[cpx, fpy]
           + (1 - tx) * ty * I[fpx, cpy]
           + tx * ty * I[cpx, cpy])
    return pol.astype(backend.FLOAT)
