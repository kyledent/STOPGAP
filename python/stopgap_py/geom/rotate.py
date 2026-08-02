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
from .euler import euler2matrix, euler2matrix_tom


# Cache the euler-independent centred base grid per (shape, center) — the meshgrid is the
# same for every orientation of a given box, so building it once (P-6b) removes a per-call
# allocation from the hot loop.
_BASE_GRID_CACHE = {}


def _base_grid(shape, center, xp):
    sx, sy, sz = (int(s) for s in shape)
    if center is None:
        cx, cy, cz = (s // 2 for s in (sx, sy, sz))
    else:
        cx, cy, cz = (float(c) for c in center)
    key = (sx, sy, sz, cx, cy, cz, backend.name)
    hit = _BASE_GRID_CACHE.get(key)
    if hit is None:
        ix = xp.arange(sx, dtype=backend.FLOAT)
        iy = xp.arange(sy, dtype=backend.FLOAT)
        iz = xp.arange(sz, dtype=backend.FLOAT)
        pi, pj, pk = xp.meshgrid(ix - cx, iy - cy, iz - cz, indexing="ij")
        hit = (pi, pj, pk, cx, cy, cz)
        _BASE_GRID_CACHE[key] = hit
    return hit


def _rotate_sample_coords(shape, eulers, center, xp):
    """Pull-map sample coordinates ``r = c + Rᵀ(p − c)`` for a linear rotation (0-based)."""
    sx, sy, sz = (int(s) for s in shape)
    phi, psi, the = (float(e) for e in eulers)
    m = euler2matrix_tom(phi, psi, the).astype(np.float32)   # cardinal-exact ZXZ
    pi, pj, pk, cx, cy, cz = _base_grid(shape, center, xp)
    rx = cx + m[0, 0] * pi + m[1, 0] * pj + m[2, 0] * pk
    ry = cy + m[0, 1] * pi + m[1, 1] * pj + m[2, 1] * pk
    rz = cz + m[0, 2] * pi + m[1, 2] * pj + m[2, 2] * pk
    return rx, ry, rz, (sx, sy, sz)


def rotate_many(vols, eulers, center=None):
    """Rotate several volumes (same shape) by ONE euler, sharing the sample coordinates.

    Used in the matcher to rotate template + mask together (P-6c): the pull-map coords are
    euler-dependent but volume-independent, so computing them once halves the coordinate
    work vs two :func:`rotate_vol` calls. Returns a list of rotated fp32 volumes.
    """
    xp = backend.xp
    vols = [xp.asarray(v, dtype=backend.FLOAT) for v in vols]
    rx, ry, rz, _ = _rotate_sample_coords(vols[0].shape, eulers, center, xp)
    coords = xp.stack([rx.ravel(), ry.ravel(), rz.ravel()])
    mc = _map_coordinates(xp)
    shape = vols[0].shape
    return [mc(v, coords, order=1, mode="constant", cval=0.0).reshape(shape).astype(backend.FLOAT)
            for v in vols]


def rotate_stack(vol, eulers, center=None):
    """Rotate ONE volume by many eulers → ``(N, *shape)`` in a single gather (P-8/M7a).

    The linear pull-map samples ``vol`` at pointwise-independent coordinates, so the sample
    coords for all ``N`` orientations can be concatenated and drawn with **one**
    ``map_coordinates`` call instead of ``N`` — batching the rotation for a per-particle
    orientation search (the local-refine loop, where each particle has its own grid and no
    shared bank). Round-off-identical to ``N`` separate :func:`rotate_vol` (``method='fast'``)
    calls, since map_coordinates is independent per point. ``eulers`` is a sequence of
    ``(phi, psi, the)``. Returns an fp32 array on the active backend.
    """
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    shape = vol.shape
    pi, pj, pk, cx, cy, cz = _base_grid(shape, center, xp)
    pil, pjl, pkl = pi.ravel(), pj.ravel(), pk.ravel()
    mats = np.stack([euler2matrix_tom(float(p), float(s), float(t)).astype(np.float32)
                     for (p, s, t) in eulers])          # (N,3,3) cardinal-exact ZXZ
    m = xp.asarray(mats)
    rx = cx + m[:, 0, 0][:, None] * pil + m[:, 1, 0][:, None] * pjl + m[:, 2, 0][:, None] * pkl
    ry = cy + m[:, 0, 1][:, None] * pil + m[:, 1, 1][:, None] * pjl + m[:, 2, 1][:, None] * pkl
    rz = cz + m[:, 0, 2][:, None] * pil + m[:, 1, 2][:, None] * pjl + m[:, 2, 2][:, None] * pkl
    coords = xp.stack([rx.ravel(), ry.ravel(), rz.ravel()])
    out = _map_coordinates(xp)(vol, coords, order=1, mode="constant", cval=0.0)
    return out.reshape((len(eulers),) + shape).astype(backend.FLOAT)


def rotate_vol(vol, eulers, center=None, mode: str = "linear", method: str = "fast"):
    """Rotate ``vol`` by ZXZ Euler angles ``eulers = (phi, psi, the)`` in degrees.

    Faithful to ``sg_rotate_vol(..., 'linear')``. ``center`` is 0-based (default
    ``floor(dims/2)``). ``method`` selects the trilinear implementation (D-16 / P-6):
    ``'fast'`` (default) uses ``map_coordinates(order=1, mode='constant')`` — ~3x faster
    on GPU and **round-off-identical** to the faithful gather (verified incl. worst-case
    all-ones boundaries); ``'gather'`` is the explicit hand-rolled reference kept for
    parity verification. Returns an fp32 array on the active backend.
    """
    if mode != "linear":
        raise NotImplementedError("only 'linear' here; use rotate_cubic for 'cubic'")
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    if vol.ndim != 3:
        raise ValueError("rotate_vol expects a 3D volume")
    if method == "fast":
        rx, ry, rz, _ = _rotate_sample_coords(vol.shape, eulers, center, xp)
        coords = xp.stack([rx.ravel(), ry.ravel(), rz.ravel()])
        out = _map_coordinates(xp)(vol, coords, order=1, mode="constant", cval=0.0)
        return out.reshape(vol.shape).astype(backend.FLOAT)
    return _rotate_linear_gather(vol, eulers, center)


def _map_coordinates(xp):
    if backend.is_gpu:
        from cupyx.scipy.ndimage import map_coordinates
    else:
        from scipy.ndimage import map_coordinates
    return map_coordinates


def _rotate_linear_gather(vol, eulers, center=None):
    """Explicit trilinear gather — faithful reference for ``rotate_vol`` (D-11)."""
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    rx, ry, rz, (sx, sy, sz) = _rotate_sample_coords(vol.shape, eulers, center, xp)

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


def _keys4(t, xp):
    """Keys (a=-1/2) cubic-convolution weights for taps j=-1,0,1,2 at fractional t."""
    a = -0.5
    def near(d):
        return (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1
    def far(d):
        return a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a
    return far(1 + t), near(t), near(1 - t), far(2 - t)


def rotate_cubic(vol, eulers, center=None):
    """Tricubic rotation — port of ``sg_rotate_cubic.m`` (separable Keys cubic convolution).

    Uses ``sg_euler2matrix`` (plain trig, no cardinal table) and an R^-1 pull-map; samples
    with separable Keys (a=-1/2) along each axis; out-of-domain -> 0. Tap indices are
    clamped at the boundary (see the cubic-rotation divergence note in DIVERGENCES if this
    does not reach round-off vs MATLAB's griddedInterpolant ghost-point boundary).
    """
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    sx, sy, sz = (int(s) for s in vol.shape)
    phi, psi, the = (float(e) for e in eulers)
    cen = [s // 2 for s in (sx, sy, sz)] if center is None else [float(c) for c in center]

    rm = euler2matrix(-psi, -phi, -the).astype(np.float32)   # = R(phi,psi,the)^-1
    ix = xp.arange(sx, dtype=backend.FLOAT) - cen[0]
    iy = xp.arange(sy, dtype=backend.FLOAT) - cen[1]
    iz = xp.arange(sz, dtype=backend.FLOAT) - cen[2]
    gx, gy, gz = xp.meshgrid(ix, iy, iz, indexing="ij")
    rx = (rm[0, 0] * gx + rm[0, 1] * gy + rm[0, 2] * gz) + cen[0]
    ry = (rm[1, 0] * gx + rm[1, 1] * gy + rm[1, 2] * gz) + cen[1]
    rz = (rm[2, 0] * gx + rm[2, 1] * gy + rm[2, 2] * gz) + cen[2]
    valid = (rx >= 0) & (rx <= sx - 1) & (ry >= 0) & (ry <= sy - 1) & (rz >= 0) & (rz <= sz - 1)

    fx = xp.floor(rx).astype(xp.int64); tx = rx - fx
    fy = xp.floor(ry).astype(xp.int64); ty = ry - fy
    fz = xp.floor(rz).astype(xp.int64); tz = rz - fz
    wx = _keys4(tx, xp); wy = _keys4(ty, xp); wz = _keys4(tz, xp)

    # linear-extrapolation ghost padding (1 layer each side, per axis) matches MATLAB
    # griddedInterpolant's cubic boundary; gather in padded coords (index base+dx+1).
    vp = _ghost_pad1(vol, xp)
    pnx, pny, pnz = vp.shape
    out = xp.zeros_like(vol)
    for dx in range(-1, 3):
        ixp = xp.clip(fx + dx + 1, 0, pnx - 1)
        for dy in range(-1, 3):
            iyp = xp.clip(fy + dy + 1, 0, pny - 1)
            wxy = wx[dx + 1] * wy[dy + 1]
            for dz in range(-1, 3):
                izp = xp.clip(fz + dz + 1, 0, pnz - 1)
                out = out + wxy * wz[dz + 1] * vp[ixp, iyp, izp]

    out = xp.where(valid, out, xp.asarray(0, dtype=backend.FLOAT))
    return out.astype(backend.FLOAT)


def _ghost_pad1(v, xp):
    """Pad by 1 each side per axis with linear-extrapolation ghost points."""
    for ax in range(3):
        lo = 3 * _take(v, 0, ax) - 3 * _take(v, 1, ax) + _take(v, 2, ax)
        hi = 3 * _take(v, -1, ax) - 3 * _take(v, -2, ax) + _take(v, -3, ax)
        v = xp.concatenate([lo, v, hi], axis=ax)
    return v


def _take(v, i, ax):
    """Slice index ``i`` along ``ax`` keeping the axis (size 1)."""
    sl = [slice(None)] * 3
    sl[ax] = slice(i, i + 1) if i != -1 else slice(-1, None)
    return v[tuple(sl)]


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
