# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Fast Local Correlation Function scoring — ports of normalize_under_mask.m and
calculate_flcf.m (Roseman / DYNAMO locally-normalised cross-correlation).
"""
from __future__ import annotations

from .. import backend


def normalize_under_mask(ref, mask):
    """Zero-mean / unit-std under the mask (mask-weighted). ``normalize_under_mask.m``.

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
    # sqrt goes complex where sigma_a < sigma_b (MATLAB): real(num/(i|d|)) == 0 there
    denominator = n_pix * xp.sqrt((sigma_a - sigma_b).astype(backend.COMPLEX))
    cc = xp.real(numerator / denominator)

    cen = tuple(b // 2 + 1 for b in box)        # floor(box/2)+1
    cc = cc[::-1, ::-1, ::-1]                     # flip all 3 axes
    cc = xp.roll(cc, cen, axis=(0, 1, 2))         # circshift
    return cc.astype(backend.FLOAT)
