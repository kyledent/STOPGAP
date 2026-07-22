# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Bandpass filters — ports of sg_bandpass_filter_1d.m and calculate_3d_bandpass_filter.m.

Radii are in **Fourier pixels** (shells). The 1D filter is a Gaussian-edged low-pass
minus high-pass; the 3D filter interpolates it (MATLAB ``interp1(...,'pchip')`` →
scipy ``PchipInterpolator``) onto an ``ifftshift``ed fraction-of-Nyquist radial grid and
hard-zeros values below ``exp(-2)``.

Filter construction is setup-time (once per box), so it is computed on the host with
numpy/scipy for exact ``pchip`` parity and returned on the active backend.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import EXP_MINUS_2


def _frequency_array_np(shape, pixelsize):
    """Host-numpy fraction/physical radial frequency array (== geom.grids.frequency_array)."""
    axes = []
    for d in shape:
        lo = -(d // 2)
        axes.append(np.arange(lo, lo + d, dtype=np.float64))
    x, y, z = np.meshgrid(*axes, indexing="ij")
    dx, dy, dz = shape
    return np.sqrt(
        (x / (dx * pixelsize)) ** 2
        + (y / (dy * pixelsize)) ** 2
        + (z / (dz * pixelsize)) ** 2
    )


def bandpass_1d(radius, lp_rad, lp_sigma, hp_rad, hp_sigma):
    """1D radial bandpass over integer shells ``0..radius``. ``sg_bandpass_filter_1d``.

    Low/high pass are 1 inside their radius then Gaussian ``exp(-((d-rad)/sigma)^2)``,
    each hard-zeroed below ``exp(-2)``; ``bpf = lpf - hpf``.
    """
    dist = np.arange(0, radius + 1, dtype=np.float64)

    def edge(rad, sigma):
        f = np.ones_like(dist)
        idx = dist > rad
        f[idx] = np.exp(-(((dist[idx] - rad) / sigma) ** 2))
        f[f < EXP_MINUS_2] = 0.0
        return f

    return edge(lp_rad, lp_sigma) - edge(hp_rad, hp_sigma)


def bandpass_3d(boxsize, lp_rad, lp_sigma, hp_rad, hp_sigma):
    """3D bandpass filter (ifftshifted, fraction-Nyquist). ``calculate_3d_bandpass_filter``.

    ``boxsize`` is a scalar (cube) or a 3-tuple. Returns a filter on the active backend.
    """
    from scipy.interpolate import PchipInterpolator

    if np.isscalar(boxsize):
        shape = (int(boxsize),) * 3
    else:
        shape = tuple(int(b) for b in boxsize)

    radius = int(np.ceil(max(shape) / 2))
    f_radius = np.arange(0, radius + 1, dtype=np.float64) / radius
    bpf_1d = bandpass_1d(radius, lp_rad, lp_sigma, hp_rad, hp_sigma)

    # radial fraction-Nyquist array, ifftshifted (host numpy for exact pchip)
    temp_f = np.fft.ifftshift(_frequency_array_np(shape, 0.5))

    interp = PchipInterpolator(f_radius, bpf_1d, extrapolate=False)
    out = interp(temp_f)
    out = np.nan_to_num(out, nan=0.0)          # interp1(...,'pchip',0): outside -> 0
    out = out * (out > EXP_MINUS_2)            # threshold
    return backend.asarray(out.astype(np.float32))
