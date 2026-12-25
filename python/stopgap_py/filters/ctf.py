# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Contrast transfer function — faithful port of sg_ctf.m.

    chi = pi*lambda*f^2 * (df - 0.5*lambda^2*f^2*Cs) + pshift
    ctf = w*sin(chi) + amp*cos(chi),   w = sqrt(1 - amp^2)

Signed (NOT ``abs``) — STOPGAP applies ``abs()`` downstream when building the 3D CTF
weighting filter, not inside ``sg_ctf``. Units: defocus µm→Å (×1e4), Cs mm→Å (×1e7),
phase shift deg→rad, spatial frequency ``f`` in 1/Å. Relativistic electron wavelength
uses the exact physical constants from the MATLAB source.
"""
from __future__ import annotations

import numpy as np

from .. import backend

# Physical constants, verbatim from sg_ctf.m
_H = 6.62606957e-34       # Planck (J s)
_C = 299792458.0          # speed of light (m/s)
_EREST = 511000.0         # electron rest energy (eV)
_ECHARGE = 1.602e-19      # elementary charge (C)


def electron_wavelength(evk):
    """Relativistic electron wavelength (Å) for accelerating voltage ``evk`` (kV)."""
    v = evk * 1000.0
    return (_C * _H) / np.sqrt(((2 * _EREST * v) + v * v) * _ECHARGE ** 2) * 1e10


def ctf_1d(df, pshift_deg, amp, cs, evk, f):
    """CTF sampled at spatial frequencies ``f`` (1/Å). ``sg_ctf(df,pshift,amp,cs,evk,f)``.

    ``df`` in µm, ``cs`` in mm, ``pshift_deg`` in degrees, ``evk`` in kV; ``df`` and ``pshift_deg``
    may be arrays that broadcast against ``f``. Returns a signed
    CTF on the active backend (fp32).
    """
    xp = backend.xp
    F = backend.FLOAT
    f = xp.asarray(f, dtype=F)

    # MATLAB does the chi arithmetic in single precision (single propagates over the
    # double scalars); reproduce that in fp32, else sin() of the large chi (~1e2 rad)
    # amplifies the fp32-vs-fp64 gap to ~1e-5. Scalars cast to fp32 before the products.
    lam = float(electron_wavelength(evk))
    arr = (lambda v: xp.asarray(v, dtype=F)) if np.ndim(df) or np.ndim(pshift_deg) else F
    df_a = arr(df * 1.0e4)               # µm -> Å
    cs_a = F(cs * 1.0e7)                 # mm -> Å
    pshift = arr(pshift_deg * np.pi / 180.0)
    a1 = F(np.pi * lam)                  # pi*lambda
    b1 = F(0.5 * lam * lam)             # 0.5*lambda^2
    w = F((1.0 - amp ** 2) ** 0.5)
    amp32 = F(amp)

    f2 = f * f
    chi = (a1 * f2) * (df_a - b1 * f2 * cs_a) + pshift
    return (w * xp.sin(chi) + amp32 * xp.cos(chi)).astype(F)


def _freq_1d(n, pixelsize):
    """1D |frequency| array (centred), == sg_frequencyarray(zeros(1,n), px)."""
    lo = -(n // 2)
    coords = np.arange(lo, lo + n, dtype=np.float64)
    return np.abs(coords) / (n * pixelsize)


def calculate_1d_crop_idx(full_size, crop_size):
    """Low-frequency coefficient selector (fft, not shifted). ``calculate_1d_crop_idx``."""
    idx = np.zeros(full_size, dtype=bool)
    idx[:crop_size] = True
    return np.roll(idx, -(crop_size // 2))


def scaled_1d_ctf(defocus, amp, cs, evk, pixelsize, full_size, tmpl_size, pshift=0.0):
    """Per-tilt 1D |CTF|, Fourier-cropped from ``full_size`` to ``tmpl_size`` (positive half).

    Returns ``(crop_ctf, freq_1d_crop)`` where ``crop_ctf`` is ``(n_tilt, ceil(tmpl/2))``
    and ``freq_1d_crop`` is the matching positive-half frequency axis (1/Å). Mirrors
    ``calculate_scaled_1d_ctf`` / the 1D-CTF block of ``generate_tm_ctf_filter``.
    """
    defocus = np.atleast_1d(np.asarray(defocus, dtype=np.float64))
    n_ang = defocus.size
    pshift = np.broadcast_to(np.atleast_1d(np.asarray(pshift, dtype=np.float64)),
                             (n_ang,))  # degrees, per tilt

    full_freq = _freq_1d(full_size, pixelsize).astype(np.float32)   # (full_size,)
    full_ctf = np.abs(backend.to_numpy(
        ctf_1d(defocus[:, None], pshift[:, None], amp, cs, evk, full_freq[None, :])))
    ft = np.fft.fft(full_ctf, axis=1)
    fcrop = calculate_1d_crop_idx(full_size, tmpl_size)
    crop_ft = ft[:, fcrop].reshape(n_ang, tmpl_size) * (tmpl_size / full_size)
    crop_ctf = np.real(np.fft.ifft(crop_ft, axis=1)).astype(np.float32)

    cen = tmpl_size // 2  # 0-based positive-half start (MATLAB tmpl_cen-1)
    crop_half = crop_ctf[:, cen:tmpl_size]
    freq_1d_crop = _freq_1d(tmpl_size, pixelsize)[cen:tmpl_size]
    return crop_half, freq_1d_crop


def generate_ctf_3d(boxsize, slice_idx, slice_weight, freq_array, crop_ctf, freq_1d_crop):
    """Deposit the per-tilt 1D CTF into 3D via cubic interp. ``generate_tm_ctf_filter`` core.

    For each tilt, ``griddedInterpolant(freq_1d_crop, crop_ctf[i], 'cubic')`` (Keys, from
    :mod:`stopgap_py.filters.interp`) is evaluated at that tilt's Fourier frequencies and
    summed; NaN (outside the grid) → 0; result ``* slice_weight``.
    """
    from .interp import griddedinterp_cubic_1d

    if np.isscalar(boxsize):
        shape = (int(boxsize),) * 3
    else:
        shape = tuple(int(b) for b in boxsize)

    freq_f = backend.to_numpy(freq_array).astype(np.float32).ravel(order="F")
    ctf_filt = np.zeros(int(np.prod(shape)), dtype=np.float32)
    for i, sidx in enumerate(slice_idx):
        idx0 = np.asarray(sidx, dtype=np.int64) - 1
        q = freq_f[idx0]
        interp = backend.to_numpy(
            griddedinterp_cubic_1d(freq_1d_crop, crop_ctf[i], q, extrap="none"))
        ctf_filt[idx0] += np.nan_to_num(interp, nan=0.0).astype(np.float32)

    out = ctf_filt.reshape(shape, order="F")
    sw = backend.to_numpy(slice_weight).astype(np.float32)
    return backend.asarray((out * sw).astype(np.float32))


def generate_ctf2_weight(boxsize, tilts, defocus, exposure, pixelsize, amp, cs, evk):
    """Averaging weight for tomograms made from CTF-multiplied, exposure-filtered tilt images.

    Such a tomogram holds ``signal * CTF**2 * E`` in each tilt's central slice, so an average is
    restored by dividing by the accumulated ``CTF**2 * E`` rather than by the binary wedge: with
    the wedge alone the low frequencies stay suppressed (CTF**2 is about 0.02 at 300 Å for a few
    µm of defocus). Overlapping slices are averaged, as in the other STOPGAP slice filters.

    ``defocus`` in µm (underfocus positive) and ``exposure`` in e/Å², one per tilt; ``pixelsize``
    is that of the box. Returned in the centred layout, 0 outside the slices.
    """
    from .exposure import generate_exposure_filter
    from .wedge import generate_wedge_slices

    n = int(boxsize)
    w = generate_wedge_slices(n, list(tilts), shift=False)
    ax = (np.arange(n) - n // 2) / (n * pixelsize)
    freq = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    freq_f = freq.astype(np.float32).ravel(order="F")
    out = np.zeros(n ** 3, dtype=np.float32)
    unit = np.ones((n,) * 3, dtype=np.float32)
    for sidx, df, dose in zip(w["slice_idx"], defocus, exposure):
        idx0 = np.asarray(sidx, dtype=np.int64) - 1
        ctf = backend.to_numpy(ctf_1d(df, 0.0, amp, cs, evk, freq_f[idx0]))
        e = backend.to_numpy(generate_exposure_filter(n, [sidx], unit, freq, [dose]))
        out[idx0] += ctf ** 2 * e.ravel(order="F")[idx0]
    out = out.reshape((n,) * 3, order="F") * backend.to_numpy(w["wedge_weight"])
    return backend.asarray(out.astype(np.float32))
