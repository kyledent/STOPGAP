# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""GPU-batched template matching (performance path, decision D-16).

Same result as the serial :func:`stopgap_py.tm.matcher.match_tile` (the oracle-validated
faithful reference), but the whole per-orientation chain is batched along a leading axis:
the **rotation** (one :func:`stopgap_py.geom.rotate.rotate_stack` gather for the whole
chunk — the M7a lever that made this a real win, cf. P-3/P-6/P-8), the filter+pad+mask
normalisation, the FLCF FFTs, and the voxel argmax over orientations. See
``STOPGAP/PERFORMANCE.md`` (P-3 → P-9).

Equivalence: the running ``crop_best > s_map`` max keeps the *first* orientation to reach a
value; ``argmax`` over the stacked scores returns the first occurrence, so the orientation
map matches the serial path (ties resolve the same way). The batched masked normalisation
(:func:`normalize_under_mask_stack`) reorders the fp32 masked reductions, so ``s_map`` is
equal within fp32 round-off (not bit-exact); ``o_map`` is identical except at genuine
fp-ties (0 mismatches on planted-template data).
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import EXP_MINUS_2
from ..geom.rotate import rotate_stack
from ..score.flcf import normalize_under_mask_stack


def calculate_flcf_batched(mref, mask, conj_target, conj_target2):
    """Batched FLCF: ``mref``/``mask`` are ``(M, nx, ny, nz)``; returns ``(M, nx, ny, nz)``.

    Identical maths to :func:`stopgap_py.score.flcf.calculate_flcf`, vectorized over the
    leading batch axis; the single-tile target terms broadcast.
    """
    xp = backend.xp
    axes = (-3, -2, -1)
    box = mref.shape[-3:]
    n_pix = mask.reshape(mask.shape[0], -1).sum(axis=1).reshape(-1, 1, 1, 1)

    ft_ref = xp.fft.fftn(mref, axes=axes)
    ft_mask = xp.fft.fftn(mask, axes=axes)
    ct = conj_target[None]
    ct2 = conj_target2[None]
    numerator = xp.real(xp.fft.ifftn(ft_ref * ct, axes=axes))
    sigma_a = xp.real(xp.fft.ifftn(ft_mask * ct2, axes=axes)) / n_pix
    sigma_b = (xp.real(xp.fft.ifftn(ft_mask * ct, axes=axes)) / n_pix) ** 2
    denom = n_pix * xp.sqrt((sigma_a - sigma_b).astype(backend.COMPLEX))
    cc = xp.real(numerator / denom)

    cen = tuple(b // 2 + 1 for b in box)
    cc = cc[:, ::-1, ::-1, ::-1]
    cc = xp.roll(cc, cen, axis=axes)
    return cc.astype(backend.FLOAT)


def _pad_stack(vols, tilesize):
    """Centre-pad a stack ``(M, *box)`` into ``(M, *tilesize)`` — batched :func:`pad_volume`."""
    xp = backend.xp
    m = vols.shape[0]
    vs = vols.shape[1:]
    out = xp.zeros((m,) + tuple(int(s) for s in tilesize), dtype=backend.FLOAT)
    s = [int(np.ceil((tilesize[i] - vs[i]) / 2)) for i in range(3)]
    out[:, s[0]:s[0] + vs[0], s[1]:s[1] + vs[1], s[2]:s[2] + vs[2]] = vols
    return out


def match_tile_batched(conj_tile, conj_tile2, template, mask, tmpl_filt, angles,
                       tilesize, crop, batch=32):
    """GPU-batched equivalent of :func:`stopgap_py.tm.matcher.match_tile`.

    Orientations are processed in chunks of ``batch`` (bounds memory); within a chunk the
    rotation, filter, pad, mask-normalisation and FLCF are all batched over the leading
    orientation axis. Returns the same ``(s_map, o_map)`` as the serial path (``s_map``
    within fp32; ``o_map`` first-occurrence-identical).
    """
    xp = backend.xp
    template = xp.asarray(template, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    tmpl_filt = xp.asarray(tmpl_filt, dtype=backend.FLOAT)
    if np.isscalar(tilesize):
        tilesize = (int(tilesize),) * 3
    cs, ce = crop
    cs = [int(v) - 1 for v in cs]
    ce = [int(v) for v in ce]
    crop_shape = tuple(ce[i] - cs[i] for i in range(3))

    angles = list(angles)
    s_map = xp.full(crop_shape, -2, dtype=backend.FLOAT)
    o_map = xp.zeros(crop_shape, dtype=backend.FLOAT)

    for b0 in range(0, len(angles), batch):
        chunk = angles[b0:b0 + batch]
        rt = rotate_stack(template, chunk)                    # (M, *tmpl_box)
        rm = rotate_stack(mask, chunk)
        rm = xp.where(rm < EXP_MINUS_2, xp.asarray(0, dtype=backend.FLOAT), rm)
        rt = xp.real(xp.fft.ifftn(xp.fft.fftn(rt, axes=(1, 2, 3)) * tmpl_filt, axes=(1, 2, 3)))
        rt = _pad_stack(rt, tilesize)                          # (M, *tilesize)
        rm = _pad_stack(rm, tilesize)
        rt = normalize_under_mask_stack(rt, rm)
        cc = calculate_flcf_batched(rt, rm, conj_tile, conj_tile2)
        cm = cc[:, cs[0]:ce[0], cs[1]:ce[1], cs[2]:ce[2]]      # (M, crop)
        # best over this chunk, then merge with running maps (first-occurrence argmax)
        chunk_best_idx = xp.argmax(cm, axis=0)
        chunk_best = xp.take_along_axis(cm, chunk_best_idx[None], axis=0)[0]
        better = chunk_best > s_map
        s_map = xp.where(better, chunk_best, s_map)
        # 1-based global orientation index
        o_map = xp.where(better, (chunk_best_idx + b0 + 1).astype(backend.FLOAT), o_map)

    return s_map.astype(backend.FLOAT), o_map.astype(backend.FLOAT)
