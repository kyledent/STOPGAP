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
from ..geom.rotate import rotate_many, rotate_stack
from ..score.flcf import (calculate_flcf, flcf_ratio, normalize_for_flcf, normalize_under_mask,
                          normalize_under_mask_stack)
from ..score.peak import find_subpixel_peak

# True reproduces STOPGAP's scores under a soft mask (see normalize_under_mask); used by the parity test
STOCK_NORMALISATION = False


def _normalise(ref, mask):
    if STOCK_NORMALISATION:
        return normalize_under_mask(ref, mask)[0] if ref.ndim == 3 else normalize_under_mask_stack(ref, mask)
    return normalize_for_flcf(ref, mask)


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
    r = _normalise(r, m)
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


def score_orientation_max(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, euler):
    """Fast score for one orientation: max FLCF within the rotated CC-mask, on the GPU.

    Returns a device scalar (no host round-trip / no subpixel) — for *ranking* orientations
    in a coarse search (D-16). The winner is subpixel-refined separately.
    """
    xp = backend.xp
    r, m, rcc = rotate_many([ref, mask, ccmask], euler)
    r = xp.real(xp.fft.ifftn(xp.fft.fftn(r) * rfilt * bpf))
    r = _normalise(r, m)
    sm = calculate_flcf(r, m, conj_sub, conj_sub2)
    return (sm * (rcc > 0)).max()


def build_reference_bank(ref, mask, ccmask, rfilt, bpf, eulers):
    """Precompute the rotated/filtered reference FFTs for a shared orientation grid (D-16).

    For a global search all particles share the same candidate orientations, so the
    reference rotations + FFTs are done ONCE here instead of per particle. Returns a list of
    ``(FT_mref, FT_mask, n_pix, rccmask_bool)`` — one per euler.
    """
    xp = backend.xp
    rfilt = xp.asarray(rfilt, dtype=backend.FLOAT); bpf = xp.asarray(bpf, dtype=backend.FLOAT)
    bank = []
    for e in eulers:
        r, m, rcc = rotate_many([ref, mask, ccmask], e)
        r = xp.real(xp.fft.ifftn(xp.fft.fftn(r) * rfilt * bpf))
        r, npix = _normalise(r, m), float(m.sum())
        bank.append((xp.fft.fftn(r).astype(backend.COMPLEX),
                     xp.fft.fftn(m).astype(backend.COMPLEX), npix, rcc > 0))
    return bank


def align_subtomo_to_bank(conj_sub, conj_sub2, bank, boxsize):
    """Align one subtomo against a precomputed reference bank → (best_idx, score).

    Score = max FLCF within the (per-orientation) rotated CC-mask; ranked on the GPU with a
    single host transfer for the argmax.
    """
    xp = backend.xp
    box = (int(boxsize),) * 3 if np.isscalar(boxsize) else tuple(int(b) for b in boxsize)
    cen = tuple(b // 2 + 1 for b in box)
    scores = xp.empty(len(bank), dtype=backend.FLOAT)
    for i, (ftr, ftm, npix, rcc) in enumerate(bank):
        num = xp.real(xp.fft.ifftn(ftr * conj_sub))
        sa = xp.real(xp.fft.ifftn(ftm * conj_sub2)) / npix
        sb = (xp.real(xp.fft.ifftn(ftm * conj_sub)) / npix) ** 2
        cc = flcf_ratio(num, npix, sa - sb)
        cc = cc[::-1, ::-1, ::-1]
        cc = xp.roll(cc, cen, axis=(0, 1, 2))
        scores[i] = (cc * rcc).max()
    return int(backend.to_numpy(xp.argmax(scores))), float(backend.to_numpy(scores.max()))


def stack_reference_bank(bank):
    """Stack a list-of-tuples reference bank into leading-axis arrays for batched scoring.

    ``bank`` is the output of :func:`build_reference_bank` — a list of
    ``(FT_mref, FT_mask, n_pix, rccmask_bool)``. Returns ``(FTR, FTM, NPIX, RCC)`` where the
    leading axis is the orientation. Same data, re-laid-out so a batched ifftn can score the
    whole (or a tile of the) bank in one cuFFT call (P-8). The per-orientation numerics are
    untouched — this is a pure memory reshape.
    """
    xp = backend.xp
    FTR = xp.stack([b[0] for b in bank]).astype(backend.COMPLEX)
    FTM = xp.stack([b[1] for b in bank]).astype(backend.COMPLEX)
    NPIX = xp.asarray([float(b[2]) for b in bank], dtype=backend.FLOAT)
    RCC = xp.stack([xp.asarray(b[3]) for b in bank])
    return FTR, FTM, NPIX, RCC


def build_reference_bank_stacked(ref, mask, ccmask, rfilt, bpf, eulers):
    """Build the reference bank directly as stacked leading-axis arrays (P-8).

    Convenience wrapper: :func:`build_reference_bank` then :func:`stack_reference_bank`.
    The bank-build loop itself is one-time per global search (amortized over all particles),
    so it is left serial; only the per-particle *scoring* is batched.
    """
    return stack_reference_bank(
        build_reference_bank(ref, mask, ccmask, rfilt, bpf, eulers))


def align_subtomo_to_bank_batched(conj_sub, conj_sub2, stacked_bank, boxsize, tile=256):
    """Batched equivalent of :func:`align_subtomo_to_bank` (P-8, D-16 free win).

    Scores one subtomo against a stacked reference bank ``(FTR, FTM, NPIX, RCC)`` using a
    single batched ``ifftn`` over the orientation axis per tile, instead of the serial
    loop's three tiny ``ifftn`` calls *per orientation*. cuFFT batches the leading axis
    natively, amortizing kernel-launch latency over ``tile`` orientations at once.

    ``tile`` bounds the transient memory: only ``tile`` orientations' intermediates are
    live at a time (set from GPU-mem headroom by the caller). The per-orientation math is
    identical to the serial path — asserted equivalent within fp32 round-off, not
    bit-exact (:mod:`PERFORMANCE.md` P-8). Returns ``(best_idx, score)``.
    """
    xp = backend.xp
    FTR, FTM, NPIX, RCC = stacked_bank
    n = FTR.shape[0]
    box = (int(boxsize),) * 3 if np.isscalar(boxsize) else tuple(int(b) for b in boxsize)
    cen = tuple(b // 2 + 1 for b in box)
    scores = xp.empty(n, dtype=backend.FLOAT)
    cs = conj_sub[None]
    cs2 = conj_sub2[None]
    for s in range(0, n, tile):
        e = min(s + tile, n)
        ftr = FTR[s:e]; ftm = FTM[s:e]
        npix = NPIX[s:e][:, None, None, None]
        rcc = RCC[s:e]
        num = xp.real(xp.fft.ifftn(ftr * cs, axes=(1, 2, 3)))
        sa = xp.real(xp.fft.ifftn(ftm * cs2, axes=(1, 2, 3))) / npix
        sb = (xp.real(xp.fft.ifftn(ftm * cs, axes=(1, 2, 3))) / npix) ** 2
        cc = flcf_ratio(num, npix, sa - sb)
        cc = cc[:, ::-1, ::-1, ::-1]
        cc = xp.roll(cc, cen, axis=(1, 2, 3))
        scores[s:e] = (cc * rcc).reshape(e - s, -1).max(axis=1)
    return int(backend.to_numpy(xp.argmax(scores))), float(backend.to_numpy(scores.max()))


def best_orientation_fast(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, eulers, boxsize):
    """Rank ``eulers`` by GPU max-score, then subpixel-refine the winner → (euler, score, shift).

    One host transfer for the whole candidate list (stacked argmax) instead of one per
    candidate; only the best orientation pays for the Hessian subpixel peak.
    """
    xp = backend.xp
    scores = xp.stack([score_orientation_max(conj_sub, conj_sub2, ref, mask, ccmask,
                                             rfilt, bpf, e) for e in eulers])
    b = int(backend.to_numpy(xp.argmax(scores)))
    score_b, shift_b = score_orientation(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf,
                                         eulers[b], np.array([int(s) // 2 for s in
                                         ([boxsize] * 3 if np.isscalar(boxsize) else boxsize)]))
    return eulers[b], score_b, shift_b


def _score_orientations_max_stack(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, eulers):
    """Batched :func:`score_orientation_max` over a per-particle orientation grid (M7a).

    Rotates ref/mask/ccmask by all ``eulers`` in one gather each (:func:`rotate_stack`), then
    filters, mask-normalizes, and FLCF-scores the whole stack with batched FFTs — the same
    lever as P-8 but here it also builds the (unshared) per-particle bank on the fly, since
    the refine grid differs per particle. Returns the device vector of per-orientation
    max-scores (the ranking metric). Equivalent to looping ``score_orientation_max`` to fp32
    round-off (the masked normalize reductions reorder the sums; not bit-exact)."""
    xp = backend.xp
    R = rotate_stack(ref, eulers)
    M = rotate_stack(mask, eulers)
    RCC = rotate_stack(ccmask, eulers)
    R = xp.real(xp.fft.ifftn(xp.fft.fftn(R, axes=(1, 2, 3)) * rfilt * bpf, axes=(1, 2, 3)))
    R = _normalise(R, M)
    npix = M.reshape(M.shape[0], -1).sum(axis=1)[:, None, None, None]
    ftref = xp.fft.fftn(R, axes=(1, 2, 3))
    ftmask = xp.fft.fftn(M, axes=(1, 2, 3))
    cs = conj_sub[None]; cs2 = conj_sub2[None]
    num = xp.real(xp.fft.ifftn(ftref * cs, axes=(1, 2, 3)))
    sa = xp.real(xp.fft.ifftn(ftmask * cs2, axes=(1, 2, 3))) / npix
    sb = (xp.real(xp.fft.ifftn(ftmask * cs, axes=(1, 2, 3))) / npix) ** 2
    cc = flcf_ratio(num, npix, sa - sb)
    cc = cc[:, ::-1, ::-1, ::-1]
    cen = tuple(b // 2 + 1 for b in R.shape[1:])
    cc = xp.roll(cc, cen, axis=(1, 2, 3))
    return (cc * (RCC > 0)).reshape(cc.shape[0], -1).max(axis=1)


def best_orientation_fast_batched(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, eulers,
                                  boxsize, tile=128):
    """Batched equivalent of :func:`best_orientation_fast` (M7a, D-16).

    Ranks ``eulers`` with tiled batched scoring (:func:`_score_orientations_max_stack`) instead
    of a Python loop of singletons, then subpixel-refines the winner through the unchanged
    :func:`score_orientation` — so the returned ``(euler, score, shift)`` is identical to the
    serial path whenever the ranking picks the same winner (it does to fp32; the winner's score
    /shift then come from the faithful serial refine, not the batched ranking). ``tile`` bounds
    transient memory over the orientation axis."""
    xp = backend.xp
    rfilt = xp.asarray(rfilt, dtype=backend.FLOAT)
    bpf = xp.asarray(bpf, dtype=backend.FLOAT)
    n = len(eulers)
    scores = xp.empty(n, dtype=backend.FLOAT)
    for s in range(0, n, tile):
        e = eulers[s:s + tile]
        scores[s:s + len(e)] = _score_orientations_max_stack(
            conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf, e)
    b = int(backend.to_numpy(xp.argmax(scores)))
    cen = np.array([int(s) // 2 for s in
                    ([boxsize] * 3 if np.isscalar(boxsize) else boxsize)])
    score_b, shift_b = score_orientation(conj_sub, conj_sub2, ref, mask, ccmask, rfilt, bpf,
                                         eulers[b], cen)
    return eulers[b], score_b, shift_b
