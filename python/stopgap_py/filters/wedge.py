# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Missing-wedge mask — faithful port of generate_wedgemask_slices.m.

The wedge is built as the union of per-tilt Fourier central slices: a 2D image whose
central column is 1 (a plane in the XZ plane) is rotated by each tilt angle
(``tom_rotate_mod``), binarized at ``exp(-2)``, summed, and extruded along Y (the tilt
axis) to a 3D volume.

Returns (all on the active backend):
- ``bin_wedge``  : float32 binary missing-wedge volume (X, Y, Z);
- ``wedge_weight``: 1 / (per-voxel tilt overlap) where covered, else 0 — the sampling
  normalisation for per-tilt CTF/exposure deposition;
- ``slice_idx``  : list of 1-based, column-major linear indices (per tilt) of the voxels
  that tilt lights up within the bandpass support (matching MATLAB ``find`` order), for
  depositing per-tilt CTF/dose values later.

Only the cubic-box path (``boxsize[0] == boxsize[2]``) is implemented here; the
non-cubic branch does an extra Fourier-crop (``sg_crop_image``) and is a follow-up.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import EXP_MINUS_2
from ..geom.rotate import rotate_2d


def generate_wedge_slices(boxsize, tilts, bpf=None, shift: bool = False):
    """Build the missing-wedge mask + per-tilt slice indices. ``generate_wedgemask_slices``."""
    xp = backend.xp
    if np.isscalar(boxsize):
        box = (int(boxsize),) * 3
    else:
        box = tuple(int(b) for b in boxsize)
    nx, ny, nz = box
    if nx != nz:
        raise NotImplementedError("non-cubic wedge (Fourier-crop branch) not yet ported")

    b_cut = EXP_MINUS_2
    max_xz = max(nx, nz)
    # 2D slice with central column = 1 (a plane at Z = centre)
    slice0 = xp.zeros((max_xz, max_xz), dtype=backend.FLOAT)
    slice0[:, max_xz // 2] = 1.0

    if bpf is None:
        bpf = xp.ones(box, dtype=backend.FLOAT)
    else:
        bpf = xp.asarray(bpf, dtype=backend.FLOAT)

    tilts = list(tilts)
    slice_idx = []
    sum_slice = xp.zeros((nx, nz), dtype=backend.FLOAT)

    for tilt in tilts:
        rslice = rotate_2d(slice0, tilt)
        rslice = (rslice > b_cut).astype(backend.FLOAT)
        sum_slice = sum_slice + rslice
        # extrude (X,Z) along Y: repmat to (X,Z,Y) then permute [1,3,2] -> (X,Y,Z)
        proj = xp.transpose(xp.repeat(rslice[:, :, None], ny, axis=2), (0, 2, 1))
        if shift:
            proj = xp.fft.ifftshift(proj)
        proj = proj * bpf
        # 1-based, column-major (Fortran) linear indices where proj > 0 (matches MATLAB find)
        proj_np = backend.to_numpy(proj)
        idx = np.flatnonzero(proj_np.ravel(order="F") > 0) + 1
        slice_idx.append(idx)

    bin_slice = sum_slice > 0
    slice_wei = xp.zeros((nx, nz), dtype=backend.FLOAT)
    slice_wei = xp.where(bin_slice, 1.0 / xp.where(bin_slice, sum_slice, 1.0), 0.0).astype(
        backend.FLOAT
    )

    def _extrude(a2d):
        return xp.transpose(xp.repeat(a2d[:, :, None], ny, axis=2), (0, 2, 1))

    bin_wedge = _extrude(bin_slice.astype(backend.FLOAT))
    wedge_weight = _extrude(slice_wei)
    if shift:
        bin_wedge = xp.fft.ifftshift(bin_wedge)
        wedge_weight = xp.fft.ifftshift(wedge_weight)

    return {
        "bin_wedge": bin_wedge.astype(backend.FLOAT),
        "wedge_weight": wedge_weight.astype(backend.FLOAT),
        "slice_idx": slice_idx,
    }
