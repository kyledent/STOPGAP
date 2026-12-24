# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Fast Local Correlation Function scoring — ports of normalize_under_mask.m and
calculate_flcf.m (Roseman / DYNAMO locally-normalised cross-correlation).
"""
from __future__ import annotations

from .. import backend


def normalize_for_flcf(ref, mask):
    """Zero mean and unit deviation with the mask as the weight → masked reference (box or stack of boxes).

    These are the statistics :func:`calculate_flcf` assumes, so the score is a correlation coefficient:
    at most 1, reached only by an exact match, and unchanged by adding a constant to the reference.
    :func:`normalize_under_mask` gives that for a binary mask only.
    """
    xp = backend.xp
    ref = xp.asarray(ref, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    box = (-3, -2, -1)
    weight = mask.sum(axis=box, keepdims=True)
    dev = ref - (ref * mask).sum(axis=box, keepdims=True) / weight
    return (dev / xp.sqrt((mask * dev * dev).sum(axis=box, keepdims=True) / weight) * mask).astype(backend.FLOAT)


def normalize_under_mask(ref, mask):
    """Statistics of ``ref.*mask`` over the voxels with ``mask > 0``. ``normalize_under_mask.m``.

    Under a soft mask the result keeps a non-zero sum, so the score also depends on the target's local
    mean and can exceed 1. Alignment uses :func:`normalize_for_flcf` instead; template matching keeps this.

    ``m = mean(ref.*mask | mask>0)``, ``s = std(...)`` — MATLAB ``std`` is the N-1 sample
    std (``ddof=1``); then ``(ref - m)/s .* mask``. Returns ``(mref, n_pix)``.
    """
    xp = backend.xp
    ref = xp.asarray(ref, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    m_idx = mask > 0
    n_pix = float(mask.sum())
    vals = (ref * mask)[m_idx]
    m = vals.mean()
    s = vals.std(ddof=1)                 # MATLAB std -> N-1
    out = ((ref - m) / s) * mask
    return out.astype(backend.FLOAT), n_pix


def normalize_under_mask_stack(refs, masks):
    """Batched :func:`normalize_under_mask` over a leading orientation axis (M7a).

    ``refs``/``masks`` are ``(N, *box)``; each slice is mask-normalised independently (its
    own ``n_pix``, mask-weighted mean, N-1 std). Equivalent to looping
    :func:`normalize_under_mask` per slice, to fp32 round-off — the per-orientation masked
    reductions run over the whole box (masked-out voxels contribute 0), which reorders the
    fp32 sums vs the serial ``vals[mask>0]`` gather, hence within-fp32, not bit-exact.
    Returns the normalised stack (masked); ``n_pix`` is recomputable as ``masks.sum(axis)``.
    """
    xp = backend.xp
    refs = xp.asarray(refs, dtype=backend.FLOAT)
    masks = xp.asarray(masks, dtype=backend.FLOAT)
    n = refs.shape[0]
    mpos = masks > 0
    vals = refs * masks
    cnt = mpos.reshape(n, -1).sum(axis=1)
    mean = xp.where(mpos, vals, 0).reshape(n, -1).sum(axis=1) / cnt
    dev = xp.where(mpos, vals - mean[:, None, None, None], 0)
    std = xp.sqrt((dev ** 2).reshape(n, -1).sum(axis=1) / (cnt - 1))
    out = ((refs - mean[:, None, None, None]) / std[:, None, None, None]) * masks
    return out.astype(backend.FLOAT)


def sg_normalize_under_mask(ref, mask):
    """Alternative normalisation (population std / N). ``sg_normalize_under_mask.m``."""
    xp = backend.xp
    ref = xp.asarray(ref, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    m_idx = mask > 0
    n_pix = float(mask.sum())
    mref = ref * mask
    mref = xp.where(m_idx, mref - (mref[m_idx].sum() / n_pix), mref)
    sigma = xp.sqrt((mref[m_idx] ** 2).sum() / n_pix)
    return (mref / sigma).astype(backend.FLOAT), n_pix


def flcf_ratio(numerator, n_pix, variance):
    """``real(numerator / (n_pix * sqrt(variance)))``, 0 where the local variance is not positive. MATLAB's
    complex ``sqrt`` gives that 0 for a rounded-negative variance; an exact 0 would otherwise make NaN."""
    xp = backend.xp
    ok = variance > 0
    return xp.where(ok, numerator / (n_pix * xp.sqrt(xp.where(ok, variance, 1))), 0)


def calculate_flcf(mref, mask, conj_target, conj_target2):
    """Locally-normalised cross-correlation map. ``calculate_flcf.m``.

    Inputs: ``mref`` normalized template, ``mask``, and the reusable target terms
    ``conj_target = conj(fftn(tile))``, ``conj_target2 = conj(fftn(tile**2))``.
    Ends with a flip on all three axes + ``circshift(floor(box/2)+1)`` to place the
    correlation peak at the template centre.
    """
    xp = backend.xp
    mref = xp.asarray(mref, dtype=backend.FLOAT)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    conj_target = xp.asarray(conj_target, dtype=backend.COMPLEX)
    conj_target2 = xp.asarray(conj_target2, dtype=backend.COMPLEX)
    box = mref.shape
    n_pix = float(mask.sum())

    ft_ref = xp.fft.fftn(mref)
    ft_mask = xp.fft.fftn(mask)
    numerator = xp.real(xp.fft.ifftn(ft_ref * conj_target))
    sigma_a = xp.real(xp.fft.ifftn(ft_mask * conj_target2) / n_pix)
    sigma_b = xp.real(xp.fft.ifftn(ft_mask * conj_target) / n_pix) ** 2
    cc = flcf_ratio(numerator, n_pix, sigma_a - sigma_b)

    cen = tuple(b // 2 + 1 for b in box)        # floor(box/2)+1
    cc = cc[::-1, ::-1, ::-1]                     # flip all 3 axes
    cc = xp.roll(cc, cen, axis=(0, 1, 2))         # circshift
    return cc.astype(backend.FLOAT)
