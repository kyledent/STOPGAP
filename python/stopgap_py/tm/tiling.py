# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Template-matching tiling geometry — ports of determine_tile_size.m, get_tm_coords.m,
prepare_matchlist.m.

A tomogram is split into tiles: an interior *patch* (which is what gets pasted into the
final map) plus a ``tmpl_size`` apron so correlation near patch edges stays valid.
Coordinates are **1-based inclusive** (as in MATLAB) so they line up with the oracle;
convert to 0-based slices at use. The per-tile arrays live in a dict ``c`` with keys:

- ``bs/be`` box (patch) start/end in the tomogram (where the interior pastes back)
- ``es/ee`` extraction start/end of the padded tile (clamped to tomogram bounds)
- ``ts/te`` where the extracted data pastes inside the tile buffer
- ``cs/ce`` crop window inside the scored tile that corresponds to the interior patch
"""
from __future__ import annotations

import numpy as np


def round_to_even(x):
    """floor, then bump odd up to the next even. ``round_to_even.m``."""
    x = np.floor(np.asarray(x, dtype=np.float64))
    return x + np.mod(x, 2)


def determine_tile_size(tomo_size, tmpl_size, tilesize_param, scoring="flcf"):
    """Return (grid, patchsize, tilesize, padsize) per axis. ``determine_tile_size.m``."""
    tomo_size = np.asarray(tomo_size, dtype=np.float64)
    no_tilesize = tilesize_param - tmpl_size
    grid = np.ceil(tomo_size / no_tilesize)
    patchsize = round_to_even(tomo_size / grid)
    if scoring == "flcf":
        padsize = tmpl_size
    elif scoring == "scf":
        padsize = tmpl_size * 2
    else:
        raise ValueError("scoring must be 'flcf' or 'scf'")
    tilesize = patchsize + tmpl_size
    over = tilesize > tomo_size
    tilesize = np.where(over, tomo_size, tilesize)
    return grid.astype(int), patchsize.astype(int), tilesize.astype(int), int(padsize)


def get_tm_coords(tomo_size, grid, tilesize):
    """Per-tile coordinate arrays (1-based). ``get_tm_coords.m``."""
    tomo_size = np.asarray(tomo_size, dtype=np.int64)
    grid = np.asarray(grid, dtype=np.int64)
    tilesize = np.asarray(tilesize, dtype=np.int64)

    starts, ends = [], []
    for i in range(3):
        s = np.ceil(np.linspace(1, tomo_size[i], grid[i] + 1)).astype(np.int64)
        e = s[:-1] + np.diff(s) - 1
        e[-1] = e[-1] + 1
        starts.append(s)
        ends.append(e)

    # ndgrid over start[:-1] and end, flattened column-major (first axis fastest)
    SX, SY, SZ = np.meshgrid(starts[0][:-1], starts[1][:-1], starts[2][:-1], indexing="ij")
    EX, EY, EZ = np.meshgrid(ends[0], ends[1], ends[2], indexing="ij")
    bs = np.stack([a.ravel(order="F") for a in (SX, SY, SZ)], axis=1).astype(np.int64)
    be = np.stack([a.ravel(order="F") for a in (EX, EY, EZ)], axis=1).astype(np.int64)
    n_tiles = bs.shape[0]

    be = np.minimum(be, tomo_size[None, :])
    t_size = be - bs + 1

    ts_tile = np.broadcast_to(tilesize, (n_tiles, 3))
    es = bs - np.floor((ts_tile - t_size) / 2).astype(np.int64)
    ee = es + (tilesize - 1)[None, :]
    ts = np.ones((n_tiles, 3), dtype=np.int64)
    te = np.broadcast_to(tilesize, (n_tiles, 3)).copy()

    d_start = 1 - es
    m = d_start > 0
    ts[m] = ts[m] + d_start[m]
    es[m] = 1

    end_array = np.broadcast_to(tomo_size, (n_tiles, 3))
    d_end = end_array - ee
    m2 = d_end < 0
    ee = ee.copy()
    ee[m2] = end_array[m2]
    te[m2] = te[m2] + d_end[m2]

    cs = np.floor((ts_tile - t_size) / 2).astype(np.int64) + 1
    ce = cs + t_size - 1

    c = {"bs": bs, "be": be, "es": es, "ee": ee, "ts": ts, "te": te, "cs": cs, "ce": ce}
    return c, n_tiles


def prepare_matchlist(n_tiles, n_ang):
    """Build the (tile, tmpl, ang) match list. ``prepare_matchlist.m``.

    ``n_ang`` is a list of angle counts per template. Returns an ``(n_matches, 3)`` int
    array of 1-based ``[tile_idx, tmpl_idx, ang_idx]`` rows, tile-major.
    """
    n_ang = list(np.atleast_1d(n_ang))
    total_ang = int(sum(n_ang))
    rows = []
    for tile in range(1, n_tiles + 1):
        for t, na in enumerate(n_ang, start=1):
            for a in range(1, na + 1):
                rows.append((tile, t, a))
    return np.array(rows, dtype=np.int64), n_tiles * total_ang
