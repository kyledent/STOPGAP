# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Sub-voxel shift via a Fourier phase ramp. Faithful port of ``sg_shift_vol.m``.

    ft   = fftn(vol)                      # if vol is real
    tau  = Σ (shift_i / dim_i) * grid_i   # grid = ifftshifted centred coords
    out  = real(ifftn(ft * exp(-2πi·tau)))

The shift is normalised by the box dimensions and applied in the un-fftshifted FFT
domain (``fourier_shift_grid(..., centered=False)``). A complex input is treated as
already in Fourier space and returned in Fourier space (matching MATLAB's
``isreal(vol)`` branch).
"""
from __future__ import annotations

import numpy as np

from .. import backend
from .grids import fourier_shift_grid


def shift_vol(vol, shift, fs_grid=None):
    """Shift ``vol`` by ``shift = (sx, sy, sz)`` voxels (sub-voxel via phase ramp).

    ``fs_grid`` may be a precomputed ``(gx, gy, gz)`` tuple (from
    :func:`stopgap_py.geom.grids.fourier_shift_grid`) to avoid rebuilding it per call.
    """
    xp = backend.xp
    vol = xp.asarray(vol)
    shape = vol.shape
    if vol.ndim != 3:
        raise ValueError("shift_vol expects a 3D volume")

    shift = list(shift)
    while len(shift) < 3:
        shift.append(0.0)

    if fs_grid is None:
        gx, gy, gz = fourier_shift_grid(shape, centered=False)
    else:
        gx, gy, gz = fs_grid

    real_in = not xp.iscomplexobj(vol)
    ft = xp.fft.fftn(vol.astype(backend.COMPLEX)) if real_in else vol

    dx, dy, dz = shape
    tau = (shift[0] / dx) * gx + (shift[1] / dy) * gy + (shift[2] / dz) * gz
    phase = xp.exp((-2j * np.pi) * tau).astype(backend.COMPLEX)
    out = ft * phase

    if real_in:
        return xp.real(xp.fft.ifftn(out)).astype(backend.FLOAT)
    return out
