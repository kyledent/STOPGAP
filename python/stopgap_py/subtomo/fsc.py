# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Fourier Shell Correlation — port of the deterministic core of calculate_fsc.m.

The plain masked FSC over 1-pixel shells is deterministic and reproduced exactly. The
mask-artifact correction (phase randomization beyond a cutoff, à la Chen et al.) depends
on MATLAB's ``randperm`` RNG (DIVERGENCE D-14 class) and is provided separately as a
statistically-equivalent estimate.

Point-group symmetrization (``C1``/``Cn``/``Dn`` via :mod:`stopgap_py.geom.symmetry`) is
applied to both references before the correlation.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..geom.grids import distance_array
from ..geom.symmetry import symmetrize_volume


def _shell_masks(shape, n_shells, xp):
    R = xp.fft.ifftshift(distance_array(shape, 1))          # FFT-layout radial distance
    masks = []
    for i in range(1, n_shells + 1):
        masks.append(((R >= (i - 1)) & (R < i)))
    return masks


def fsc(ref_a, ref_b, mask, symmetry="C1"):
    """Masked Fourier Shell Correlation curve (length ``floor(box/2)``). Deterministic.

    ``fsc[i] = Re( sum_shell(A*conj(B)) / sqrt(sum|A|^2 * sum|B|^2) )`` with ``A,B`` the
    FFTs of the mask-multiplied (symmetrized) references. ``symmetry`` in ``C1``/``Cn``/``Dn``.
    """
    xp = backend.xp
    a = symmetrize_volume(xp.asarray(ref_a, dtype=backend.FLOAT), symmetry)
    b = symmetrize_volume(xp.asarray(ref_b, dtype=backend.FLOAT), symmetry)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    n_shells = int(np.floor(a.shape[0]) // 2)
    masks = _shell_masks(a.shape, n_shells, xp)

    fa = xp.fft.fftn(a * mask)
    fb = xp.fft.fftn(b * mask)
    ab = fa * xp.conj(fb)
    ia = xp.real(fa * xp.conj(fa))
    ib = xp.real(fb * xp.conj(fb))

    out = np.empty(n_shells, dtype=np.float64)
    for i, sm in enumerate(masks):
        ab_sum = complex(backend.to_numpy(ab[sm].sum()))
        ia_sum = float(backend.to_numpy(ia[sm].sum()))
        ib_sum = float(backend.to_numpy(ib[sm].sum()))
        out[i] = (ab_sum / np.sqrt(ia_sum * ib_sum)).real
    return out


def _shell_fsc(fa, fb, masks, xp):
    ab = fa * xp.conj(fb)
    ia = xp.real(fa * xp.conj(fa))
    ib = xp.real(fb * xp.conj(fb))
    out = np.empty(len(masks), dtype=np.float64)
    for i, sm in enumerate(masks):
        ab_sum = complex(backend.to_numpy(ab[sm].sum()))
        ia_sum = float(backend.to_numpy(ia[sm].sum()))
        ib_sum = float(backend.to_numpy(ib[sm].sum()))
        out[i] = (ab_sum / np.sqrt(ia_sum * ib_sum)).real
    return out


def phase_randomized_fsc(ref_a, ref_b, mask, fourier_cutoff, n_repeats=20,
                         symmetry="C1", seed=0, boundary="fixed"):
    """Mask-corrected FSC by phase randomisation (Chen & Henderson; ``calculate_fsc.m``).

    Beyond ``fourier_cutoff`` (a **shell index in Fourier pixels**, not Å) the phases of
    both references are randomised, the FSC recomputed after masking (``rfsc``), and the
    measured FSC corrected as ``(fsc - rfsc) / (1 - rfsc)``; below the cutoff the raw FSC
    is kept. ``n_repeats`` averages the randomisation noise.

    ``boundary``
        ``"fixed"`` (default) — randomise ``R >= fourier_cutoff`` and protect shells
        ``1..fourier_cutoff``. Shell ``fourier_cutoff`` is then the last fully
        unrandomised shell and ``fourier_cutoff+1`` the first fully randomised one.

        ``"stock"`` — reproduce upstream exactly: randomise ``R > fourier_cutoff`` but
        protect only shells ``1..fourier_cutoff-1``. Shell ``fourier_cutoff`` then holds
        **no** randomised voxels yet is still divided by ``1 - rfsc ≈ 0``, which collapses
        that shell and can truncate the reported resolution at the cutoff. Provided for
        reproducing upstream behaviour, not for use. See DIVERGENCE **D-18**.

    Returns ``(corr_fsc, fsc, mean_rfsc, diag)`` where ``diag`` carries the correction
    denominator ``1 - mean_rfsc`` per shell and the shells where it is too small for the
    correction to mean anything (``< 0.15``, i.e. > 6x noise amplification) — that is a
    *separate* failure mode from the boundary, caused by the mask's Fourier kernel leaking
    unrandomised signal across the cutoff.

    DIVERGENCE **D-14**: MATLAB's ``randperm`` RNG is not reproduced, so the randomised
    part is statistically equivalent rather than bit-identical.
    """
    if boundary not in ("fixed", "stock"):
        raise ValueError("boundary must be 'fixed' or 'stock'")
    xp = backend.xp
    a = symmetrize_volume(xp.asarray(ref_a, dtype=backend.FLOAT), symmetry)
    b = symmetrize_volume(xp.asarray(ref_b, dtype=backend.FLOAT), symmetry)
    mask = xp.asarray(mask, dtype=backend.FLOAT)
    n_shells = int(np.floor(a.shape[0]) // 2)
    masks = _shell_masks(a.shape, n_shells, xp)

    R = xp.fft.ifftshift(distance_array(a.shape, 1))
    pr_sub = (R >= fourier_cutoff) if boundary == "fixed" else (R > fourier_cutoff)
    pr_idx = np.flatnonzero(backend.to_numpy(pr_sub).ravel())
    n_pr = pr_idx.size

    amp, phase = [], []
    for v in (a, b):
        ft = xp.fft.fftn(v)
        amp.append(xp.abs(ft))
        phase.append(xp.exp(1j * xp.angle(ft)))

    rng = np.random.default_rng(seed)
    rfsc = np.empty((n_repeats, n_shells), dtype=np.float64)
    for j in range(n_repeats):
        rft = []
        for i in range(2):
            rphase = phase[i].copy().ravel()
            perm = xp.asarray(pr_idx[rng.permutation(n_pr)])
            rphase[xp.asarray(pr_idx)] = phase[i].ravel()[perm]
            rmap = xp.real(xp.fft.ifftn(amp[i] * rphase.reshape(a.shape)))
            rft.append(xp.fft.fftn(rmap * mask))
        rfsc[j] = _shell_fsc(rft[0], rft[1], masks, xp)
    mean_rfsc = rfsc.mean(axis=0)

    curve = fsc(a, b, mask, symmetry="C1")      # already symmetrised above
    # protected shells below the cutoff have rfsc≈1, so 1-rfsc≈0 there; those entries are NaN
    # but are overwritten by the cutoff protection below — suppress the harmless divide warning
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.mean((curve[None, :] - rfsc) / (1.0 - rfsc), axis=0)
    cutoff_shell = min(fourier_cutoff if boundary == "fixed" else fourier_cutoff - 1,
                       n_shells)
    corr[:cutoff_shell] = curve[:cutoff_shell]

    denom = 1.0 - mean_rfsc
    unstable = denom < 0.15
    unstable[:cutoff_shell] = False
    diag = {
        "denom": denom,
        "cutoff_shell": cutoff_shell,
        "unstable_shells": np.flatnonzero(unstable) + 1,       # 1-based shell numbers
        "n_randomized_per_shell": np.array(
            [int(backend.to_numpy(pr_sub[m].sum())) for m in masks]),
        "sustained_0p143": sustained_crossing(corr, 0.143),
        "sustained_0p5": sustained_crossing(corr, 0.5),
    }
    return corr, curve, mean_rfsc, diag


def sustained_crossing(curve, thresh=0.143):
    """First shell (1-based) at or below ``thresh`` that never rises back above it.

    Upstream reports the FIRST crossing, which latches onto any transient dip — a single
    bad shell then sets the reported resolution. This is robust to that.
    """
    below = np.asarray(curve, dtype=np.float64) <= thresh
    idx = None
    for k in range(len(below) - 1, -1, -1):
        if not below[k]:
            break
        idx = k + 1
    return idx
