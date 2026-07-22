# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Subtomogram extraction — ports of extract_parse_subtomo_positions.m and the extraction
loop of extract_subtomos.m.

Each particle box is cut at ``floor(orig_xyz)``, clamped to the tomogram bounds (edge
boxes are zero-padded), z-normalized over the *extracted* region, and pasted into a
``boxsize`` cube. Coordinates are **1-based inclusive** (to match the oracle).
"""
from __future__ import annotations

import numpy as np

from .. import backend


def extract_coords(pos, boxsize, tomo_size):
    """Per-particle extraction window (1-based). ``extract_parse_subtomo_positions.m``.

    ``pos`` is ``(x, y, z)``. Returns ``(es, ee, ss, se)`` 3-vectors: the tomogram
    extraction range ``[es:ee]`` and the paste range ``[ss:se]`` inside the box.
    """
    tomo_size = np.asarray(tomo_size, dtype=np.int64)
    tc = np.floor(np.asarray(pos, dtype=np.float64)).astype(np.int64)
    es = tc - (boxsize // 2)
    ee = es + boxsize - 1
    ss = np.ones(3, dtype=np.int64)
    se = np.full(3, boxsize, dtype=np.int64)

    d_start = 1 - es
    m = d_start > 0
    ss[m] = ss[m] + d_start[m]
    es[m] = 1

    d_end = tomo_size - ee
    m2 = d_end < 0
    ee = ee.copy()
    ee[m2] = tomo_size[m2]
    se[m2] = se[m2] + d_end[m2]
    return es, ee, ss, se


def extract_subtomo(tomogram, pos, boxsize):
    """Cut, z-normalize (over the extracted region) and pad one subtomogram → box cube."""
    xp = backend.xp
    tomogram = xp.asarray(tomogram, dtype=backend.FLOAT)
    tomo_size = tomogram.shape
    es, ee, ss, se = extract_coords(pos, boxsize, tomo_size)

    sub = xp.zeros((boxsize, boxsize, boxsize), dtype=backend.FLOAT)
    ext = tomogram[es[0] - 1:ee[0], es[1] - 1:ee[1], es[2] - 1:ee[2]]
    ext = (ext - ext.mean()) / ext.std(ddof=1)          # MATLAB std -> N-1
    sub[ss[0] - 1:se[0], ss[1] - 1:se[1], ss[2] - 1:se[2]] = ext
    return sub.astype(backend.FLOAT)
