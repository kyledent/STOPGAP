# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Phase-randomization noise correction for template matching.

STOPGAP estimates a per-voxel noise correlation by matching **phase-randomized** copies
of the template (Fourier amplitudes/phases scattered to permuted frequencies within the
bandpass support), then corrects the score map:

    corrected = (s_map - n_map) / (1 - n_map),  clamped >= 0.

`n_map` is the running voxel-wise max of the noise FLCF over all orientations x noise
templates (init -2, like `s_map`). See ``initialize_phase_randomization.m`` and the
noise loop in ``stopgap_parallel_tm.m``.

DIVERGENCE D-14: the template-scrambling permutation comes from MATLAB's
``rng(seed,'twister') + randperm``, which numpy cannot reproduce bit-for-bit, so
:func:`generate_phase_randomized` produces a *statistically equivalent* (not identical)
set. The correction *mechanism* (:func:`noise_map`, :func:`apply_noise_correction`) is
faithful and is validated against the oracle given identical phase-randomized templates.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import EXP_MINUS_2
from ..geom.rotate import rotate_vol
from ..score.flcf import calculate_flcf, normalize_under_mask
from .matcher import pad_volume


def generate_phase_randomized(template, tmpl_bpf, n_noise, rseed, tmpl_num=1):
    """Phase-randomized templates (list of ``n_noise`` volumes). Statistically equivalent
    to ``initialize_phase_randomization.m`` but with a numpy RNG (DIVERGENCE D-14)."""
    xp = backend.xp
    template = xp.asarray(template, dtype=backend.FLOAT)
    bpf = backend.to_numpy(tmpl_bpf)
    pt_idx = np.flatnonzero(bpf.ravel(order="F") > 0)          # support (col-major)
    ft = backend.to_numpy(xp.fft.fftn(template)).ravel(order="F")
    amp = np.abs(ft[pt_idx])
    phase = np.exp(1j * np.angle(ft[pt_idx]))
    shape = tuple(int(s) for s in template.shape)

    out = []
    for j in range(1, n_noise + 1):
        rng = np.random.default_rng(int(round(rseed / (tmpl_num * j))))
        r_idx = pt_idx[rng.permutation(pt_idx.size)]
        ftflat = np.zeros(int(np.prod(shape)), dtype=np.complex64)
        ftflat[r_idx] = (amp * phase).astype(np.complex64)
        ftv = ftflat.reshape(shape, order="F")
        out.append(backend.asarray(np.real(np.fft.ifftn(ftv)).astype(np.float32)))
    return out


def noise_map(conj_tile, conj_tile2, pr_tmpls, mask, tmpl_filt, angles, tilesize, crop):
    """Running voxel-max noise FLCF over orientations x phase-randomized templates."""
    xp = backend.xp
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    tmpl_filt = xp.asarray(tmpl_filt, dtype=backend.FLOAT)
    if np.isscalar(tilesize):
        tilesize = (int(tilesize),) * 3
    cs, ce = crop
    cs = [int(v) - 1 for v in cs]
    ce = [int(v) for v in ce]
    n_map = xp.full(tuple(ce[i] - cs[i] for i in range(3)), -2, dtype=backend.FLOAT)

    for euler in angles:
        rm = rotate_vol(mask, euler)
        rm = xp.where(rm < EXP_MINUS_2, xp.asarray(0, dtype=backend.FLOAT), rm)
        r_m = pad_volume(rm, tilesize)
        for pr in pr_tmpls:
            rt = rotate_vol(pr, euler)
            rt = xp.real(xp.fft.ifftn(xp.fft.fftn(rt) * tmpl_filt))
            r_t = pad_volume(rt, tilesize)
            r_t, _ = normalize_under_mask(r_t, r_m)
            nm = calculate_flcf(r_t, r_m, conj_tile, conj_tile2)
            cm = nm[cs[0]:ce[0], cs[1]:ce[1], cs[2]:ce[2]]
            n_map = xp.maximum(n_map, cm)
    return n_map.astype(backend.FLOAT)


def apply_noise_correction(s_map, n_map):
    """``(s - n) / (1 - n)`` clamped >= 0. ``stopgap_final_tm.m``."""
    xp = backend.xp
    s = xp.asarray(s_map, dtype=backend.FLOAT)
    n = xp.asarray(n_map, dtype=backend.FLOAT)
    out = (s - n) / (1 - n)
    return (out * (out > 0)).astype(backend.FLOAT)
