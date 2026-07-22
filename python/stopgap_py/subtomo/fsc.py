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
