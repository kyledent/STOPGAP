# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""MRC volume I/O with STOPGAP's ``[x, y, z]`` axis convention.

STOPGAP/MATLAB (``sg_mrcread``/``sg_mrcwrite``) store volumes column-major with
``size = [nx, ny, nz]`` and index them ``[x, y, z]`` (x = fastest / first axis). The
``mrcfile`` library exposes data in the on-disk MRC order ``[nz, ny, nx]`` (z slowest).

To keep a single internal convention that matches :mod:`stopgap_py.geom.rotate` and the
coordinate grids (axis 0 = x), :func:`read_mrc` transposes ``mrcfile``'s ``[z,y,x]`` to
``[x,y,z]`` and :func:`write_mrc` transposes back. Data is returned as float32.
"""
from __future__ import annotations

import numpy as np

from .. import backend

_ZYX_TO_XYZ = (2, 1, 0)


def read_mrc(path, xp_out: bool = False):
    """Read an MRC file → float32 array indexed ``[x, y, z]``.

    ``xp_out=True`` returns it on the active backend (cupy if GPU); otherwise numpy.
    """
    import mrcfile

    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data)  # [z, y, x]
    vol = np.ascontiguousarray(np.transpose(data, _ZYX_TO_XYZ)).astype(np.float32)
    if xp_out:
        return backend.asarray(vol)
    return vol


def read_pixel_size(path) -> float:
    """Return the x voxel size (Å) from the MRC header (``cella.x / mx``)."""
    import mrcfile

    with mrcfile.open(path, permissive=True, header_only=True) as mrc:
        return float(mrc.voxel_size.x)


def write_mrc(path, vol, pixel_size=None, overwrite: bool = True):
    """Write ``vol`` (indexed ``[x, y, z]``, any backend) to an MRC file as float32.

    ``pixel_size`` (Å) sets an isotropic voxel size in the header when given.
    """
    import mrcfile

    vol = backend.to_numpy(vol).astype(np.float32)
    if vol.ndim != 3:
        raise ValueError("write_mrc expects a 3D volume")
    zyx = np.ascontiguousarray(np.transpose(vol, _ZYX_TO_XYZ))  # -> [z, y, x]
    with mrcfile.new(path, overwrite=overwrite) as mrc:
        mrc.set_data(zyx)
        if pixel_size is not None:
            mrc.voxel_size = float(pixel_size)
