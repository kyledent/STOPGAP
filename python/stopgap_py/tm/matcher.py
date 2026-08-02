# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Template-matching core — ports of prepare_tiles_tm.m and the per-orientation matching
loop of stopgap_parallel_tm.m (FLCF path, no Fourier crop).

For one tile: FFT the tile, apply the tile filter, zero DC, and precompute the reusable
target terms ``conjTile = conj(FT(tile))`` and ``conjTile2 = conj(FT(tile**2))``. Then for
each (template, orientation): rotate template + mask, filter the template, pad to the tile
size, mask-normalize, FLCF, crop the interior, and keep a **voxel-wise running argmax**
into the score / orientation maps.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import EXP_MINUS_2
from ..geom.rotate import rotate_many, rotate_vol
from ..score.flcf import calculate_flcf, normalize_under_mask
from .tiling import determine_tile_size, get_tm_coords


def pad_volume(vol, new_size):
    """Centre-pad ``vol`` into a ``new_size`` box (zeros). ``sg_pad_volume.m``."""
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    if np.isscalar(new_size):
        pad = (int(new_size),) * 3
    else:
        pad = tuple(int(s) for s in new_size)
    out = xp.zeros(pad, dtype=backend.FLOAT)
    vs = vol.shape
    s = [int(np.ceil((pad[i] - vs[i]) / 2)) for i in range(3)]
    out[s[0]:s[0] + vs[0], s[1]:s[1] + vs[1], s[2]:s[2] + vs[2]] = vol
    return out


def prepare_tile(tile, tile_filt):
    """FFT the tile, apply ``tile_filt``, zero DC → (conjTile, conjTile2). ``prepare_tiles_tm``."""
    xp = backend.xp
    tile = xp.asarray(tile, dtype=backend.FLOAT)
    tile_filt = xp.asarray(tile_filt, dtype=backend.FLOAT)
    ft = xp.fft.fftn(tile) * tile_filt
    ft = ft.copy()
    ft[0, 0, 0] = 0
    conj_tile = xp.conj(ft)
    filt_tile = xp.real(xp.fft.ifftn(ft))
    conj_tile2 = xp.conj(xp.fft.fftn(filt_tile ** 2))
    return conj_tile.astype(backend.COMPLEX), conj_tile2.astype(backend.COMPLEX)


def match_tile(conj_tile, conj_tile2, template, mask, tmpl_filt, angles, tilesize, crop):
    """Match one tile over ``angles`` → (s_map, o_map) at the crop (patch) size.

    ``angles`` is an iterable of ``(phi, psi, the)`` triples. ``crop`` is ``(cs, ce)`` with
    **1-based inclusive** MATLAB ranges per axis (as produced by :mod:`stopgap_py.tm.tiling`).
    ``o_map`` holds the 1-based orientation index of the best score at each voxel.
    """
    xp = backend.xp
    template = xp.asarray(template, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    tmpl_filt = xp.asarray(tmpl_filt, dtype=backend.FLOAT)
    if np.isscalar(tilesize):
        tilesize = (int(tilesize),) * 3

    cs, ce = crop  # 1-based inclusive
    cs = [int(v) - 1 for v in cs]   # -> 0-based start
    ce = [int(v) for v in ce]       # 0-based exclusive end
    crop_shape = tuple(ce[i] - cs[i] for i in range(3))

    s_map = xp.full(crop_shape, -2, dtype=backend.FLOAT)
    o_map = xp.zeros(crop_shape, dtype=backend.FLOAT)

    for a, euler in enumerate(angles, start=1):
        rt, rm = rotate_many([template, mask], euler)   # shared coords (P-6c)
        rm = xp.where(rm < EXP_MINUS_2, xp.asarray(0, dtype=backend.FLOAT), rm)
        rt = xp.real(xp.fft.ifftn(xp.fft.fftn(rt) * tmpl_filt))
        r_t = pad_volume(rt, tilesize)
        r_m = pad_volume(rm, tilesize)
        r_t, _ = normalize_under_mask(r_t, r_m)
        sm = calculate_flcf(r_t, r_m, conj_tile, conj_tile2)
        cm = sm[cs[0]:ce[0], cs[1]:ce[1], cs[2]:ce[2]]
        top = cm > s_map
        s_map = xp.where(top, cm, s_map)
        o_map = xp.where(top, xp.asarray(a, dtype=backend.FLOAT), o_map)

    return s_map.astype(backend.FLOAT), o_map.astype(backend.FLOAT)


def extract_tile(tomogram, es, ee, ts, te, tilesize, fill):
    """Build a tile buffer: ``fill`` everywhere, sub-volume ``[es:ee]`` pasted at ``[ts:te]``.

    In-memory equivalent of ``read_tm_tiles.m`` (apron = tomogram mean). All coord args are
    1-based inclusive.
    """
    xp = backend.xp
    tomogram = xp.asarray(tomogram, dtype=backend.FLOAT)
    if np.isscalar(tilesize):
        tilesize = (int(tilesize),) * 3
    tile = xp.full(tuple(int(s) for s in tilesize), fill, dtype=backend.FLOAT)
    sub = tomogram[es[0] - 1:ee[0], es[1] - 1:ee[1], es[2] - 1:ee[2]]
    tile[ts[0] - 1:te[0], ts[1] - 1:te[1], ts[2] - 1:te[2]] = sub
    return tile


def match_tomogram(tomogram, template, mask, tmpl_filt, tile_filt, angles,
                   tmpl_size, tilesize_param, tomo_mean=None, engine="batched", batch=32):
    """Whole-tomogram template matching → (s_map, o_map) at tomogram size.

    Drives the validated tiling geometry + single-tile matcher: for each tile, extract the
    padded sub-volume (apron = ``tomo_mean``, default the array mean, as ``read_tm_tiles``
    uses the MRC header mean), match over ``angles``, and splice the interior crop into the
    full maps at ``[bs:be]``. Single-process, no Fourier crop, no noise correction.

    ``engine`` selects the per-tile matcher (M7a): ``"batched"`` (default) uses
    :func:`stopgap_py.tm.matcher_batched.match_tile_batched` (batched rotate+filter+FLCF over
    ``batch`` orientations); ``"serial"`` uses the faithful :func:`match_tile`. Equivalent
    within fp32 (``o_map`` first-occurrence-identical); ``batch`` bounds transient memory.
    """
    xp = backend.xp
    tomogram = xp.asarray(tomogram, dtype=backend.FLOAT)
    tomo_size = tuple(int(s) for s in tomogram.shape)
    if tomo_mean is None:
        tomo_mean = float(tomogram.mean())
    if engine not in ("batched", "serial"):
        raise ValueError(f"engine must be 'batched' or 'serial', got {engine!r}")

    grid, _patch, tilesize, _pad = determine_tile_size(tomo_size, tmpl_size, tilesize_param)
    c, n_tiles = get_tm_coords(tomo_size, grid, tilesize)

    s_full = xp.zeros(tomo_size, dtype=backend.FLOAT)
    o_full = xp.zeros(tomo_size, dtype=backend.FLOAT)

    for t in range(n_tiles):
        es, ee = c["es"][t], c["ee"][t]
        ts, te = c["ts"][t], c["te"][t]
        bs, be = c["bs"][t], c["be"][t]
        cs, ce = c["cs"][t], c["ce"][t]
        tile = extract_tile(tomogram, es, ee, ts, te, tilesize, tomo_mean)
        conj_t, conj_t2 = prepare_tile(tile, tile_filt)
        if engine == "batched":
            from .matcher_batched import match_tile_batched
            s_tile, o_tile = match_tile_batched(conj_t, conj_t2, template, mask, tmpl_filt,
                                                angles, tilesize, (cs, ce), batch=batch)
        else:
            s_tile, o_tile = match_tile(conj_t, conj_t2, template, mask, tmpl_filt,
                                        angles, tilesize, (cs, ce))
        s_full[bs[0] - 1:be[0], bs[1] - 1:be[1], bs[2] - 1:be[2]] = s_tile
        o_full[bs[0] - 1:be[0], bs[1] - 1:be[1], bs[2] - 1:be[2]] = o_tile

    backend.free_pool()
    return s_full, o_full

