# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""1D cubic interpolation matching MATLAB ``griddedInterpolant(..., 'cubic')``.

On a **uniform grid**, MATLAB's ``griddedInterpolant`` cubic method is Keys cubic
convolution (a = -1/2) with boundary **ghost points** created by linear extrapolation
(``y[-1] = 3y0 - 3y1 + y2``, symmetric at the far end). Verified to match to ~2e-7 (fp32
round-off). Extrapolation mode ``'none'`` returns NaN outside the grid — STOPGAP's CTF
deposit then maps NaN → 0.

Vectorized (numpy/cupy) so it can run on the active backend for the 3D CTF deposit.
"""
from __future__ import annotations

import numpy as np

from .. import backend

_A = -0.5  # Keys parameter


def _keys_weights(t, xp):
    """The four Keys taps for offsets j = -1,0,1,2 given fractional position t in [0,1)."""
    # |d| for each tap: j=-1 -> 1+t ; j=0 -> t ; j=1 -> 1-t ; j=2 -> 2-t
    def near(d):   # |d| in [0,1]
        return (_A + 2) * d ** 3 - (_A + 3) * d ** 2 + 1
    def far(d):    # |d| in [1,2]
        return _A * d ** 3 - 5 * _A * d ** 2 + 8 * _A * d - 4 * _A
    w_m1 = far(1 + t)
    w_0 = near(t)
    w_1 = near(1 - t)
    w_2 = far(2 - t)
    return w_m1, w_0, w_1, w_2


def cubic_taps(s):
    """Taps for reading a table at positions ``s`` (numpy) → ``(first, weights[4])``.

    ``first`` indexes the table with one ghost point added at each end, as in
    :func:`griddedinterp_cubic_1d`; the value is ``sum(table[first + k] * weights[k])``. The last grid
    point is read from the interval before it, so ``first + 3`` stays inside the table.
    """
    s = np.asarray(s, dtype=np.float64)
    i = np.maximum(np.minimum(np.floor(s), np.ceil(s) - 1), 0).astype(np.int64)
    return i, np.stack(_keys_weights(s - i, np))


def griddedinterp_cubic_1d(xgrid, y, q, extrap="none"):
    """Interpolate ``(xgrid, y)`` at query points ``q`` — MATLAB griddedInterpolant cubic.

    ``xgrid`` must be uniformly spaced. ``extrap='none'`` → NaN outside the grid.
    Returns values on the active backend.
    """
    xp = backend.xp
    xg = backend.to_numpy(xgrid).astype(np.float64).ravel()
    yv = xp.asarray(y, dtype=backend.FLOAT).ravel()
    q = xp.asarray(q, dtype=backend.FLOAT)
    n = int(yv.shape[0])
    x0 = float(xg[0])
    h = float(xg[1] - xg[0])

    # linear-extrapolation ghost points at both ends -> extended array length n+2
    yg = xp.empty(n + 2, dtype=backend.FLOAT)
    yg[1:-1] = yv
    yg[0] = 3 * yv[0] - 3 * yv[1] + yv[2]
    yg[-1] = 3 * yv[-1] - 3 * yv[-2] + yv[-3]

    s = (q - x0) / h
    i = xp.floor(s).astype(xp.int64)
    t = s - i
    w_m1, w_0, w_1, w_2 = _keys_weights(t, xp)

    def gather(off):
        idx = xp.clip(i + off + 1, 0, n + 1)  # +1: shift into ghost array
        return yg[idx]

    out = (gather(-1) * w_m1 + gather(0) * w_0
           + gather(1) * w_1 + gather(2) * w_2).astype(backend.FLOAT)

    if extrap == "none":
        outside = (s < 0) | (s > (n - 1))
        out = xp.where(outside, xp.asarray(xp.nan, dtype=backend.FLOAT), out)
    return out
