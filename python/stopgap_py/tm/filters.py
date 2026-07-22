# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Compose the template-matching filters from a wedge list — port of generate_tm_filters.m.

Builds the **template** filter (missing wedge x band-pass x [exposure] x [CTF]) that
degrades the reference to match the data, and the **tile** filter (tile wedge x band-pass)
that whitens the tomogram tile — from a per-tomogram wedge-list entry (tilt angles,
per-tilt dose, defocus, optics). All operands are ifftshifted (FFT layout). Reuses the
oracle-validated M2 pieces.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..filters.bandpass import bandpass_3d
from ..filters.combine import template_filter, tile_filter
from ..filters.ctf import generate_ctf_3d, scaled_1d_ctf
from ..filters.exposure import generate_exposure_filter
from ..filters.wedge import generate_wedge_slices
from ..geom.grids import frequency_array


def build_tm_filters(tilts, tmpl_size, tilesize, pixelsize,
                     lp_rad, lp_sigma, hp_rad, hp_sigma,
                     exposure=None, defocus=None, amp_contrast=0.07, cs=2.7, voltage=300,
                     full_size=None, calc_exp=False, calc_ctf=False):
    """Return (tmpl_filt, tile_filt) for template matching. ``generate_tm_filters``.

    ``tilts`` = per-tilt angles; ``exposure`` = per-tilt cumulative dose (for the exposure
    filter); ``defocus`` = per-tilt defocus in µm (for the 3D CTF). ``tilesize`` may be a
    scalar or 3-tuple.
    """
    xp = backend.xp
    tilesize = (int(tilesize),) * 3 if np.isscalar(tilesize) else tuple(int(t) for t in tilesize)

    tmpl_bpf = bandpass_3d(tmpl_size, lp_rad, lp_sigma, hp_rad, hp_sigma)
    tile_bpf = bandpass_3d(tilesize, lp_rad, lp_sigma, hp_rad, hp_sigma)

    # wedge at the template box (with bpf support) and the tile box, ifftshifted (TM layout)
    w_t = generate_wedge_slices(tmpl_size, tilts, bpf=tmpl_bpf, shift=True)
    w_tile = generate_wedge_slices(tilesize, tilts, bpf=tile_bpf, shift=True)

    exp_filt = ctf_filt = None
    if calc_exp or calc_ctf:
        freq_array = xp.fft.ifftshift(frequency_array((tmpl_size,) * 3, pixelsize))
    if calc_exp and exposure is not None:
        exp_filt = generate_exposure_filter(tmpl_size, w_t["slice_idx"],
                                            w_t["wedge_weight"], freq_array, exposure)
    if calc_ctf and defocus is not None:
        fs = full_size or (4 * tmpl_size)
        crop_ctf, freq_1d_crop = scaled_1d_ctf(defocus, amp_contrast, cs, voltage,
                                               pixelsize, fs, tmpl_size)
        ctf_filt = generate_ctf_3d(tmpl_size, w_t["slice_idx"], w_t["wedge_weight"],
                                   freq_array, crop_ctf, freq_1d_crop)

    tmpl_filt = template_filter(w_t["bin_wedge"], tmpl_bpf, exp_filt=exp_filt, ctf_filt=ctf_filt)
    tile_filt = tile_filter(w_tile["bin_wedge"], tile_bpf)
    return tmpl_filt, tile_filt
