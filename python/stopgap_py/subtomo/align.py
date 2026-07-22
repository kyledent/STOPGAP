# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Subtomogram alignment scoring — port of flcf_subtomo_scoring_function.m (FLCF path).

For a subtomogram, the reusable target terms are built once (``prepare_subtomo``); then
each candidate orientation rotates the *reference* + mask, filters, mask-normalizes, FLCFs
against the subtomo, and takes the sub-voxel peak within a rotated CC-mask → (score, shift).
The best-scoring candidate is the particle's refined orientation/shift.

Note: subtomo prep uses ``ifftn(fsubtomo).^2`` (complex), unlike TM's tile prep which
takes ``real(ifftn(...))`` — reproduced faithfully here.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..geom.rotate import rotate_many
from ..score.flcf import calculate_flcf, normalize_under_mask
from ..score.peak import find_subpixel_peak


def prepare_subtomo(subtomo, pfilt, bpf):
    """FFT the subtomo, apply particle filter x bandpass, zero DC → (conjSub, conjSub2)."""
    xp = backend.xp
    subtomo = xp.asarray(subtomo, dtype=backend.FLOAT)
    pfilt = xp.asarray(pfilt, dtype=backend.FLOAT)
    bpf = xp.asarray(bpf, dtype=backend.FLOAT)
    ft = xp.fft.fftn(subtomo) * pfilt * bpf
    ft = ft.copy()
    ft[0, 0, 0] = 0
    conj_sub = xp.conj(ft)
    conj_sub2 = xp.conj(xp.fft.fftn(xp.fft.ifftn(ft) ** 2))    # complex (matches source)
    return conj_sub.astype(backend.COMPLEX), conj_sub2.astype(backend.COMPLEX)


def score_orientation(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, euler, cen):
    """Score one candidate orientation → (score, shift). ``flcf_subtomo_scoring_function`` inner.

    ``cen`` is the 0-based box centre (``floor(boxsize/2)``); ``shift = peak - cen``.
    """
    xp = backend.xp
    rfilt = xp.asarray(rfilt, dtype=backend.FLOAT)
    bpf = xp.asarray(bpf, dtype=backend.FLOAT)

    # ref, mask and the CC-mask rotate by the same euler -> share the coords (P-6c)
    r, m, rccmask = rotate_many([ref, mask, ccmask], euler)
    r = xp.real(xp.fft.ifftn(xp.fft.fftn(r) * rfilt * bpf))
    r, _ = normalize_under_mask(r, m)
    scoring_map = calculate_flcf(r, m, conj_sub, conj_sub2)
    pos, score = find_subpixel_peak(scoring_map, rccmask)
    shift = pos - np.asarray(cen, dtype=float)
    return float(score), shift


def score_candidates(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, eulers, boxsize):
    """Score all candidate orientations → list of (score, shift). Best = max score."""
    cen = np.array([int(b) // 2 for b in ([boxsize] * 3 if np.isscalar(boxsize) else boxsize)])
    out = []
    for euler in eulers:
        out.append(score_orientation(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf,
                                     euler, cen))
    return out


def best_candidate(scored):
    """Index of the highest-scoring candidate."""
    return int(np.argmax([s for s, _ in scored]))
