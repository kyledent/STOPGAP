# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Box-edge taper — port of ``sg_toolbox/sg_cube_mask.m``."""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import EXP_MINUS_2


def cube_mask(boxsize, sigma=3):
    """Cubic edge mask: 1 inside, a Gaussian drop over the last ``floor(1.8 sigma)`` voxels.

    It only suppresses edge artefacts before a Fourier transform, so it must leave the particle
    alone. STOPGAP calls it with ``sigma=3`` (``3 * avg_ss`` when supersampling).
    """
    box = (int(boxsize),) * 3 if np.isscalar(boxsize) else tuple(int(b) for b in boxsize)
    sig = (float(sigma),) * 3 if np.isscalar(sigma) else tuple(float(s) for s in sigma)
    lines = []
    for n, s in zip(box, sig):
        cen = n // 2 + 1                                       # 1-based, as in the original
        dist = np.abs(np.arange(1, n + 1) - cen).astype(np.float64)
        radius = cen - np.floor(s * 1.8)
        line = np.where(dist > radius, np.exp(-((dist - radius) / s) ** 2), 1.0)
        line[line < EXP_MINUS_2] = 0.0
        lines.append(line)
    m = lines[0][:, None, None] * lines[1][None, :, None] * lines[2][None, None, :]
    return backend.asarray(m.astype(np.float32))
