# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Volume rotation — faithful port of ``tom_rotatec.c`` (trilinear, the STOPGAP default).

STOPGAP rotates volumes via the TOM C mex ``tom_rotatec`` (``sg_rotate_vol`` →
``sg_rotate_linear``). This reproduces its exact semantics so a rotated template/mask
matches the MATLAB oracle:

- **Euler → matrix** via the cardinal-angle exact-trig table (:func:`euler2matrix_tom`).
- **Pull / backward map**: for each output voxel ``p`` (0-based), sample the input at
  ``r = c + Rᵀ·(p − c)`` (``rm`` columns multiply ``p−c`` in the C code) — i.e. the
  output is the input rotated by ``R = euler2matrix(phi,psi,the)``.
- **Center** ``c = floor(dims/2)`` (0-based; ``sg_rotate_linear`` does ``floor(dims/2)+1 − 1``).
- **Hard bounds**: if *any* of ``r_x, r_y, r_z`` lies outside ``[0, dim−1]`` the whole
  output voxel is 0 (a *hard* cutoff — NOT the soft edge-blend that
  ``scipy/cupyx map_coordinates(mode='constant')`` would give, which is why this is a
  bespoke gather rather than a library call).
- **Border rule**: at ``floor == dim−1`` the ``+1`` neighbour is treated as 0; because
  the bounds check forces the fractional weight to 0 there, clamping the ``+1`` index is
  numerically identical and avoids out-of-range gathers.
- **fp32** throughout (input cast to single, as ``sg_rotate_linear`` does).

Axis convention: ``vol`` is indexed ``[x, y, z]`` with x = axis 0 (matching MATLAB's
column-major ``size(vol) = [sx sy sz]`` and the C flat index ``x + y·sx + z·sx·sy``).
A ``.mat`` volume from ``scipy.io.loadmat`` already has this layout.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from .euler import euler2matrix_tom


def rotate_vol(vol, eulers, center=None, mode: str = "linear"):
    """Rotate ``vol`` by ZXZ Euler angles ``eulers = (phi, psi, the)`` in degrees.

    Faithful to ``sg_rotate_vol(vol, eulers, center, 'linear')``. ``center`` is 0-based;
    default ``floor(dims/2)``. Returns an fp32 array on the active backend.
    """
    if mode != "linear":
        raise NotImplementedError(
            "only 'linear' (trilinear) is ported; 'cubic' is a later rung (Q-3)"
        )
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    if vol.ndim != 3:
        raise ValueError("rotate_vol expects a 3D volume")
    sx, sy, sz = (int(s) for s in vol.shape)

    phi, psi, the = (float(e) for e in eulers)
    rm = euler2matrix_tom(phi, psi, the)  # 3x3 float64, rm[row][col] as in the C code

    if center is None:
        cx, cy, cz = (s // 2 for s in (sx, sy, sz))  # floor(dims/2), 0-based
    else:
        cx, cy, cz = (float(c) for c in center)

    # Output voxel coordinate grid (0-based), centred.
    ix = xp.arange(sx, dtype=backend.FLOAT)
    iy = xp.arange(sy, dtype=backend.FLOAT)
    iz = xp.arange(sz, dtype=backend.FLOAT)
    pi, pj, pk = xp.meshgrid(ix - cx, iy - cy, iz - cz, indexing="ij")

    # Pull map: r = c + Rᵀ·(p − c).  r_x uses column 0 of rm (rm00,rm10,rm20), etc.
    m = rm.astype(np.float32)
    rx = cx + m[0, 0] * pi + m[1, 0] * pj + m[2, 0] * pk
    ry = cy + m[0, 1] * pi + m[1, 1] * pj + m[2, 1] * pk
    rz = cz + m[0, 2] * pi + m[1, 2] * pj + m[2, 2] * pk

    # Hard bounds: whole voxel is 0 if any axis leaves [0, dim-1].
    valid = (
        (rx >= 0) & (rx <= sx - 1)
        & (ry >= 0) & (ry <= sy - 1)
        & (rz >= 0) & (rz <= sz - 1)
    )

    # Clamp sample coords so the gather never goes out of range; invalid voxels are
    # masked to 0 at the end, so their (garbage) interpolant is harmless.
    rxc = xp.clip(rx, 0, sx - 1)
    ryc = xp.clip(ry, 0, sy - 1)
    rzc = xp.clip(rz, 0, sz - 1)

    fx = xp.floor(rxc).astype(xp.int64)
    fy = xp.floor(ryc).astype(xp.int64)
    fz = xp.floor(rzc).astype(xp.int64)
    vx2 = rxc - fx
    vy2 = ryc - fy
    vz2 = rzc - fz
    vx1, vy1, vz1 = 1.0 - vx2, 1.0 - vy2, 1.0 - vz2

    fx1 = xp.minimum(fx + 1, sx - 1)  # border: +1 clamped (weight is 0 there)
    fy1 = xp.minimum(fy + 1, sy - 1)
    fz1 = xp.minimum(fz + 1, sz - 1)

    v000 = vol[fx, fy, fz]
    v100 = vol[fx1, fy, fz]
    v010 = vol[fx, fy1, fz]
    v110 = vol[fx1, fy1, fz]
    v001 = vol[fx, fy, fz1]
    v101 = vol[fx1, fy, fz1]
    v011 = vol[fx, fy1, fz1]
    v111 = vol[fx1, fy1, fz1]

    # Trilinear, in the C code's operation order (x, then y, then z).
    aa = v000 * vx1 + v100 * vx2
    bb = v010 * vx1 + v110 * vx2
    cc = v001 * vx1 + v101 * vx2
    dd = v011 * vx1 + v111 * vx2
    out = (aa * vy1 + bb * vy2) * vz1 + (cc * vy1 + dd * vy2) * vz2

    out = xp.where(valid, out, xp.asarray(0, dtype=backend.FLOAT))
    return out.astype(backend.FLOAT)


def rotate_2d(img, angle_deg, center=None):
    """Rotate a 2D image by ``angle_deg`` (degrees). Faithful to ``tom_rotate_mod``.

    The 2D path of ``tom_rotatec`` uses **plain trig** (no cardinal-angle table — that is
    3D-only), center ``floor(size/2)`` (0-based), a bilinear R^T pull-map, and hard
    out-of-bounds → 0. ``R = [[cos, -sin], [sin, cos]]``.
    """
    xp = backend.xp
    img = xp.asarray(img, dtype=backend.FLOAT)
    if img.ndim != 2:
        raise ValueError("rotate_2d expects a 2D image")
    sx, sy = int(img.shape[0]), int(img.shape[1])

    phi = np.radians(float(angle_deg))
    c, s = np.float32(np.cos(phi)), np.float32(np.sin(phi))
    cx, cy = (sx // 2, sy // 2) if center is None else (float(center[0]), float(center[1]))

    ix = xp.arange(sx, dtype=backend.FLOAT)
    iy = xp.arange(sy, dtype=backend.FLOAT)
    pi, pj = xp.meshgrid(ix - cx, iy - cy, indexing="ij")

    # r = c + R^T (p - c): r_x = cx + cos*pi + sin*pj ; r_y = cy - sin*pi + cos*pj
    rx = cx + c * pi + s * pj
    ry = cy - s * pi + c * pj
    valid = (rx >= 0) & (rx <= sx - 1) & (ry >= 0) & (ry <= sy - 1)

    rxc = xp.clip(rx, 0, sx - 1)
    ryc = xp.clip(ry, 0, sy - 1)
    fx = xp.floor(rxc).astype(xp.int64)
    fy = xp.floor(ryc).astype(xp.int64)
    vx2 = rxc - fx
    vy2 = ryc - fy
    fx1 = xp.minimum(fx + 1, sx - 1)
    fy1 = xp.minimum(fy + 1, sy - 1)

    v00 = img[fx, fy]
    v10 = img[fx1, fy]
    v01 = img[fx, fy1]
    v11 = img[fx1, fy1]
    aa = v00 + (v10 - v00) * vx2
    bb = v01 + (v11 - v01) * vx2
    out = aa + (bb - aa) * vy2

    out = xp.where(valid, out, xp.asarray(0, dtype=backend.FLOAT))
    return out.astype(backend.FLOAT)
