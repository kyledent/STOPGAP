# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Variance maps (amplitude-weighted phase variance) — ports of parallel_vmap.m and
fourier_reweight_vmaps.m.

Per particle: bring the subtomogram into the reference frame (**cubic** rotation), filter,
mask-normalize, and accumulate the squared real-space amplitude-weighted phase difference
against the reference; accumulate the rotated reference filter as the weight. The map is
then Wiener-reweighted like the average.
"""
from __future__ import annotations

from .. import backend
from ..geom.rotate import rotate_cubic
from ..geom.shift import shift_vol


def _norm_under_mask_inplace(v, m_idx, m_val, xp):
    """``v[m>0] = (v[m>0] - mean(v[m>0]*mval)) / std(v[m>0]*mval)`` (parallel_vmap variant)."""
    v = v.copy()
    weighted = v[m_idx] * m_val
    mu = weighted.mean()
    sig = weighted.std(ddof=1)
    v[m_idx] = (v[m_idx] - mu) / sig
    return v


def accumulate_vmap_particle(subtomo, ref_ft, shift, euler, pfilt, rfilt, bpf, mask):
    """Per-particle vmap contribution → (vmap_term, wei_term). ``parallel_vmap.m`` inner.

    ``ref_ft`` is the reference already in Fourier space (``o.ref{c}``); ``pfilt``/``rfilt``
    are centred particle/reference filters; ``mask`` gives the under-mask normalization.
    """
    xp = backend.xp
    subtomo = xp.asarray(subtomo, dtype=backend.FLOAT)
    ref_ft = xp.asarray(ref_ft, dtype=backend.COMPLEX)
    pfilt = xp.asarray(pfilt, dtype=backend.FLOAT)
    rfilt = xp.asarray(rfilt, dtype=backend.FLOAT)
    bpf = xp.asarray(bpf, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    x, y, z = (float(v) for v in shift)
    phi, psi, the = (float(v) for v in euler)
    m_idx = mask > 0
    m_val = mask[m_idx]

    sub = rotate_cubic(shift_vol(subtomo, [-x, -y, -z]), [-psi, -phi, -the])
    r_pfilt = rotate_cubic(pfilt, [-psi, -phi, -the])
    r_rfilt = rotate_cubic(rfilt, [-psi, -phi, -the])
    sub = xp.real(xp.fft.ifftn(xp.fft.fftn(sub) * xp.fft.ifftshift(r_pfilt) * bpf))
    sub = _norm_under_mask_inplace(sub, m_idx, m_val, xp)
    fsub = xp.fft.fftn(sub)
    s_amp = xp.abs(fsub)
    s_phase = xp.exp(1j * xp.angle(fsub))

    ref = xp.real(xp.fft.ifftn(ref_ft * xp.fft.ifftshift(r_rfilt) * bpf))
    ref = _norm_under_mask_inplace(ref, m_idx, m_val, xp)
    ref_phase = xp.exp(1j * xp.angle(xp.fft.fftn(ref)))

    d_phase = ref_phase - s_phase
    vmap_term = xp.real(xp.fft.ifftn(s_amp * d_phase)) ** 2
    return vmap_term.astype(backend.FLOAT), r_rfilt.astype(backend.FLOAT)


def fourier_reweight_vmap(vmap, wei, cube_mask, lpf, fthresh):
    """Wiener-reweight the accumulated variance map. ``fourier_reweight_vmaps.m``."""
    xp = backend.xp
    vmap = xp.asarray(vmap, dtype=backend.FLOAT)
    cube_mask = xp.asarray(cube_mask, dtype=backend.FLOAT)
    lpf = xp.asarray(lpf, dtype=backend.FLOAT)
    wfilt = xp.fft.ifftshift(xp.asarray(wei, dtype=backend.FLOAT)) * lpf

    nz = wfilt > 0
    mx = float(wfilt[nz].max())
    mn = float(wfilt[nz].min())
    if mx / mn > fthresh:
        t_val = mx / fthresh
        clamp = (wfilt <= t_val) & nz
        wfilt = xp.where(clamp, xp.asarray(t_val, dtype=backend.FLOAT), wfilt)
    inv = xp.where(nz, 1.0 / xp.where(nz, wfilt, 1.0), xp.asarray(0, dtype=backend.FLOAT))
    return xp.real(xp.fft.ifftn(xp.fft.fftn(vmap * cube_mask) * inv)).astype(backend.FLOAT)
