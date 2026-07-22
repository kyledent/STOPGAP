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

from .. import backend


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
