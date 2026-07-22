# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Sub-voxel peak location — faithful port of find_subpixel_peak.m.

Integer argmax (optionally within a mask), then a 3x3 Hessian quadratic refinement
(``H d = -g``); the refinement is rejected (fall back to the integer peak) if any
component of ``d`` exceeds 1 in magnitude, or if the peak is on the volume border.

Returns ``(coord, intensity)`` with **0-based** ``coord`` (the MATLAB function returns
1-based; add 1 to compare).
"""
from __future__ import annotations

import numpy as np

from .. import backend


def find_subpixel_peak(vol, mask=None):
    """0-based subpixel peak coordinate and interpolated intensity."""
    v = backend.to_numpy(vol).astype(np.float64)
    if mask is not None:
        v = v * backend.to_numpy(mask).astype(np.float64)

    idx = int(np.argmax(v))
    x, y, z = np.unravel_index(idx, v.shape)
    peak = v[x, y, z]

    nx, ny, nz = v.shape
    if not (0 < x < nx - 1 and 0 < y < ny - 1 and 0 < z < nz - 1):
        return np.array([x, y, z], dtype=float), float(peak)   # border -> integer peak

    dx = (v[x + 1, y, z] - v[x - 1, y, z]) / 2
    dy = (v[x, y + 1, z] - v[x, y - 1, z]) / 2
    dz = (v[x, y, z + 1] - v[x, y, z - 1]) / 2
    dxx = v[x + 1, y, z] + v[x - 1, y, z] - 2 * peak
    dyy = v[x, y + 1, z] + v[x, y - 1, z] - 2 * peak
    dzz = v[x, y, z + 1] + v[x, y, z - 1] - 2 * peak
    dxy = (v[x + 1, y + 1, z] + v[x - 1, y - 1, z]
           - v[x + 1, y - 1, z] - v[x - 1, y + 1, z]) / 4
    dxz = (v[x + 1, y, z + 1] + v[x - 1, y, z - 1]
           - v[x + 1, y, z - 1] - v[x - 1, y, z + 1]) / 4
    dyz = (v[x, y + 1, z + 1] + v[x, y - 1, z - 1]
           - v[x, y - 1, z + 1] - v[x, y + 1, z - 1]) / 4

    aa = np.array([[dxx, dxy, dxz], [dxy, dyy, dyz], [dxz, dyz, dzz]], dtype=np.float64)
    bb = np.array([-dx, -dy, -dz], dtype=np.float64)
    try:
        det = np.linalg.solve(aa, bb)
    except np.linalg.LinAlgError:
        return np.array([x, y, z], dtype=float), float(peak)

    dtx, dty, dtz = det
    if abs(dtx) > 1 or abs(dty) > 1 or abs(dtz) > 1:
        return np.array([x, y, z], dtype=float), float(peak)

    intensity = (peak + dx * dtx + dy * dty + dz * dtz
                 + dxx * dtx ** 2 / 2 + dyy * dty ** 2 / 2 + dzz * dtz ** 2 / 2
                 + dtx * dty * dxy + dtx * dtz * dxz + dty * dtz * dyz)
    return np.array([x + dtx, y + dty, z + dtz], dtype=float), float(intensity)
