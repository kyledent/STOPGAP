# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Gold-standard averaging math — port of fourier_reweight_averages.m (the Wiener step).

Given an accumulated reference (sum of aligned subtomograms) and an accumulated weight
filter ``wfilt`` (sum of the per-particle rotated wedge/CTF filters), the reference is
Fourier-divided by ``wfilt`` (a Wiener filter with a hard dynamic-range clamp ``fthresh``
instead of an SNR term), with a real-space edge taper ``cube_mask`` and a low-pass
roll-off ``lpf``:

    wfilt = ifftshift(wfilt)                      # -> FFT layout
    if max/min(nonzero) > fthresh: clamp small values up to max/fthresh
    wfilt[nonzero] = 1 / wfilt[nonzero]
    ref = real( ifftn( fftn(ref * cube_mask) * wfilt * lpf ) )
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..geom.rotate import rotate_vol
from ..geom.shift import shift_vol


def _znorm(v, xp):
    return (v - v.mean()) / v.std(ddof=1)          # MATLAB std -> N-1


def fourier_resize(vol, n_out):
    """Resample a cubic volume to ``n_out`` by padding or cropping its transform, values kept.

    ``sg_fourier_rescale_volume`` / ``fourier_crop_volume``; index ``n//2`` stays the centre.
    """
    xp = backend.xp
    n_in = int(vol.shape[0])
    if n_out == n_in:
        return vol
    F = xp.fft.fftshift(xp.fft.fftn(vol))
    k, lo = min(n_in, n_out), abs(n_in // 2 - n_out // 2)
    cut = (slice(lo, lo + k),) * 3
    if n_out > n_in:
        G = xp.zeros((n_out,) * 3, dtype=F.dtype)
        G[cut] = F
    else:
        G = F[cut]
    out = xp.fft.ifftn(xp.fft.ifftshift(G)).real * (float(n_out) / n_in) ** 3
    return out.astype(backend.FLOAT)


def accumulate_particle(subtomo, shift, euler, pfilt, lpf, rfilt, supersample=1):
    """Per-particle averaging contribution → (aligned_subtomo, rotated_wfilt).

    Faithful to the inner loop of ``parallel_average.m``: filter the
    subtomo (``ifftshift(pfilt*lpf)``), z-normalize, bring it into the reference frame
    (``shift[-x,-y,-z]`` **then** rotate ``[-psi,-phi,-the]``), renormalize; and rotate the
    reference filter ``rfilt`` by the same ``[-psi,-phi,-the]`` for the weight accumulator.
    ``pfilt``/``lpf``/``rfilt`` are in the centred layout.

    ``supersample`` = STOPGAP's ``avg_ss``: the subtomogram is shifted and rotated on a grid that
    much finer, so linear interpolation costs less at high frequency, and is returned on that
    grid. The weight has the same Fourier sampling at either size, so it stays at the box size.
    """
    xp = backend.xp
    subtomo = xp.asarray(subtomo, dtype=backend.FLOAT)
    pfilt = xp.asarray(pfilt, dtype=backend.FLOAT)
    lpf = xp.asarray(lpf, dtype=backend.FLOAT)
    rfilt = xp.asarray(rfilt, dtype=backend.FLOAT)
    x, y, z = (float(v) for v in shift)
    phi, psi, the = (float(v) for v in euler)

    sub = xp.real(xp.fft.ifftn(xp.fft.fftn(subtomo) * xp.fft.ifftshift(pfilt * lpf)))
    if supersample != 1:
        sub = fourier_resize(sub, int(round(sub.shape[0] * supersample)))
        x, y, z = x * supersample, y * supersample, z * supersample
    sub = _znorm(sub, xp)
    sub = rotate_vol(shift_vol(sub, [-x, -y, -z]), [-psi, -phi, -the])
    sub = _znorm(sub, xp)

    rot_wfilt = rotate_vol(rfilt, [-psi, -phi, -the])
    return sub.astype(backend.FLOAT), rot_wfilt.astype(backend.FLOAT)


def apply_fom_weighting(ref_a, ref_b, fsc_curve):
    """FOM-weighted combined map. ``apply_fom_weighting.m``.

    ``Cref = sqrt(2|FSC| / (1+|FSC|))`` interpolated (pchip, 0 outside) onto the radial
    distance grid, applied to ``(A+B)/2`` in Fourier space.
    """
    from scipy.interpolate import PchipInterpolator

    from ..geom.grids import distance_array

    xp = backend.xp
    a = xp.asarray(ref_a, dtype=backend.FLOAT)
    b = xp.asarray(ref_b, dtype=backend.FLOAT)
    fsc_curve = np.asarray(fsc_curve, dtype=np.float64).ravel()
    cref = np.real(np.sqrt((2 * np.abs(fsc_curve)) / (1 + np.abs(fsc_curve))))

    r = backend.to_numpy(distance_array(a.shape, 1)).astype(np.float64)   # centred
    filt = PchipInterpolator(np.arange(cref.size), cref, extrapolate=False)(r)
    filt = np.nan_to_num(filt, nan=0.0)                                   # interp1(...,0)
    filt = backend.asarray(filt.astype(np.float32))

    fom = (a + b) / 2
    fom = xp.real(xp.fft.ifftn(xp.fft.fftn(fom) * xp.fft.ifftshift(filt)))
    return fom.astype(backend.FLOAT)


def fourier_reweight(ref, wfilt, cube_mask, lpf, fthresh):
    """Wiener-reweight an accumulated reference by an accumulated weight filter.

    ``wfilt`` is in the centred layout (ifftshifted internally). Returns the reweighted
    real-space reference on the active backend.
    """
    xp = backend.xp
    ref = xp.asarray(ref, dtype=backend.FLOAT)
    cube_mask = xp.asarray(cube_mask, dtype=backend.FLOAT)
    lpf = xp.asarray(lpf, dtype=backend.FLOAT)
    wf = xp.fft.ifftshift(xp.asarray(wfilt, dtype=backend.FLOAT))

    nz = wf > 0
    nz_vals = wf[nz]
    max_val = float(nz_vals.max())
    min_val = float(nz_vals.min())
    if max_val / min_val > fthresh:                       # dynamic-range regularization
        t_val = max_val / fthresh
        clamp = (wf <= t_val) & nz
        wf = xp.where(clamp, xp.asarray(t_val, dtype=backend.FLOAT), wf)

    inv = xp.where(nz, 1.0 / xp.where(nz, wf, 1.0), xp.asarray(0, dtype=backend.FLOAT))
    out = xp.real(xp.fft.ifftn(xp.fft.fftn(ref * cube_mask) * inv * lpf))
    return out.astype(backend.FLOAT)
