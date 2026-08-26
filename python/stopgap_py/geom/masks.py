# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Real-space masks. Faithful port of ``sg_sphere.m``.

Setup-time arrays, so float64 by default to match MATLAB double exactly; cast at the
point of use for the fp32 pipeline.
"""
from __future__ import annotations

import numpy as np

from .. import backend


def sphere(dims, radius, sigma=0.0, center=None, dtype=np.float64):
    """Sphere of ``radius`` voxels with a Gaussian taper. ``sg_sphere(dims,radius,sigma,center)``.

    Inside ``radius`` the mask is 1. Outside, when ``sigma != 0``, it falls off as

        ``exp(-((d - radius) / sigma)**2)``

    — note there is **no factor of 2** in the exponent, so ``sigma`` is not the usual
    Gaussian standard deviation — truncated to 0 below ``exp(-2)``. The soft edge therefore
    reaches zero at ``radius + sqrt(2)*sigma`` (e.g. r=6, sigma=2 -> 8.83 px), which is
    wider than "a fall-off of ``sigma`` px" suggests.

    ``dims`` may be a scalar (cubic) or a 3-sequence. ``center`` defaults to MATLAB's
    ``floor(dims/2)+1``, i.e. 0-based ``dims//2``.
    """
    xp = backend.xp
    dims = np.atleast_1d(np.asarray(dims, dtype=int))
    if dims.size == 1:
        dims = np.repeat(dims, 3)
    if dims.size != 3:
        raise ValueError("sphere: dims must be a scalar or 3 values")
    if center is None:
        center = dims // 2
    center = np.asarray(center, dtype=np.float64)

    axes = [xp.arange(int(d), dtype=dtype) - float(c) for d, c in zip(dims, center)]
    x, y, z = xp.meshgrid(*axes, indexing="ij")
    dist = xp.sqrt(x * x + y * y + z * z)

    out = (dist <= radius).astype(dtype)
    if sigma != 0:
        idx = dist > radius
        out[idx] = xp.exp(-(((dist[idx] - radius) / sigma) ** 2))
        out[out < np.exp(-2.0)] = 0
    return out
