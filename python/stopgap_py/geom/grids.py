# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Coordinate grids: frequency / distance / Fourier-shift arrays.

Faithful ports of ``sg_frequencyarray.m``, ``sg_distancearray.m`` and
``sg_fourier_shift_grid.m``. All use MATLAB's ``ndgrid`` centred index range
``-floor(d/2) : -floor(d/2)+d-1`` (so DC sits at index ``floor(d/2)`` 0-based).

- :func:`frequency_array` and :func:`distance_array` are in the **centred
  (fftshifted)** layout — DC at the array centre (as STOPGAP uses them for building
  radial filters before an ``ifftshift``).
- :func:`fourier_shift_grid` is **ifftshifted** by default (DC at the corner), because
  it multiplies raw ``fftn`` output directly in :func:`stopgap_py.geom.shift.shift_vol`.

These are setup-time arrays, so they default to **float64** to match MATLAB's double
precision exactly; the fp32 pipeline casts them at the point of use.
"""
from __future__ import annotations

import numpy as np

from .. import backend


def _centered_ndgrid(shape, xp, dtype):
    """ndgrid over -floor(d/2) : -floor(d/2)+d-1 for each axis (MATLAB convention)."""
    axes = []
    for d in shape:
        lo = -(d // 2)
        axes.append(xp.arange(lo, lo + d, dtype=dtype))
    return xp.meshgrid(*axes, indexing="ij")


def frequency_array(shape, pixelsize, dtype=np.float64):
    """Radial spatial-frequency array (centred). ``sg_frequencyarray``.

    ``r = sqrt(Σ (coord_i / (dim_i * pixelsize))^2)``. With ``pixelsize=0.5`` this is
    fraction-of-Nyquist; with a real Å/px it is physical spatial frequency (1/Å).
    """
    xp = backend.xp
    x, y, z = _centered_ndgrid(shape, xp, dtype)
    dx, dy, dz = shape
    rx = x / (dx * pixelsize)
    ry = y / (dy * pixelsize)
    rz = z / (dz * pixelsize)
    return xp.sqrt(rx * rx + ry * ry + rz * rz)


def distance_array(shape, pixelsize=1.0, dtype=np.float64):
    """Radial distance array (centred). ``sg_distancearray``.

    ``d = sqrt(Σ coord_i^2) * pixelsize`` — Fourier-shell radii in voxels
    (``pixelsize=1``) or a scaled distance.
    """
    xp = backend.xp
    x, y, z = _centered_ndgrid(shape, xp, dtype)
    return xp.sqrt(x * x + y * y + z * z) * pixelsize


def fourier_shift_grid(shape, centered: bool = False, dtype=np.float64):
    """Grids for Fourier-space phase-ramp shifts. ``sg_fourier_shift_grid``.

    Index range per axis is ``(1:d) - (floor(d/2)+1)`` == ``-floor(d/2) : ceil(d/2)-1``
    (identical to the centred ndgrid above). ``ifftshift``ed unless ``centered``.
    Returns ``(gx, gy, gz)``.
    """
    xp = backend.xp
    grids = _centered_ndgrid(shape, xp, dtype)
    if not centered:
        grids = [xp.fft.ifftshift(g) for g in grids]
    return tuple(grids)
