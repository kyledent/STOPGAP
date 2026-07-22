# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Exposure (dose) filter — faithful port of generate_exposure_filter_slices.m.

Grant & Grigorieff (2015) critical-exposure weighting, deposited **per tilt** into that
tilt's Fourier voxels (``slice_idx`` from the wedge) and normalised by ``wedge_weight``:

    critical(f) = a*f^b + c                         # a=0.245, b=-1.665, c=2.81 by default
    exp_filt[slice_idx_i] += exp(-dose_i / (2*critical(f)))   # summed over tilts
    exp_filt *= wedge_weight

``slice_idx`` are 1-based column-major (MATLAB ``find``) indices; the deposit is done on
the Fortran-flattened array to match. ``freq_array`` is the physical spatial-frequency
array (1/Å) in the same layout as ``slice_idx``.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import CRIT_EXP_A, CRIT_EXP_B, CRIT_EXP_C


def generate_exposure_filter(boxsize, slice_idx, wedge_weight, freq_array, exposure,
                             crit_exp_param=None):
    """Per-tilt Grant-Grigorieff exposure filter. ``generate_exposure_filter_slices``."""
    if np.isscalar(boxsize):
        shape = (int(boxsize),) * 3
    else:
        shape = tuple(int(b) for b in boxsize)

    a, b, c = (CRIT_EXP_A, CRIT_EXP_B, CRIT_EXP_C) if crit_exp_param is None \
        else tuple(crit_exp_param)

    freq_f = backend.to_numpy(freq_array).astype(np.float32).ravel(order="F")
    exp_filt = np.zeros(int(np.prod(shape)), dtype=np.float32)
    exposure = list(exposure)

    with np.errstate(divide="ignore"):  # f=0 (DC): f^b -> inf -> attenuator -> 1
        for i, sidx in enumerate(slice_idx):
            idx0 = np.asarray(sidx, dtype=np.int64) - 1
            tf = freq_f[idx0]
            atten = np.exp(-exposure[i] / (2.0 * ((a * (tf ** b)) + c)))
            exp_filt[idx0] += atten.astype(np.float32)

    out = exp_filt.reshape(shape, order="F")
    ww = backend.to_numpy(wedge_weight).astype(np.float32)
    return backend.asarray((out * ww).astype(np.float32))
