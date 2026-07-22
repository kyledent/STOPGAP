# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Point-group symmetrization — port of sg_symmetrize_volume.m (Cn / Dn).

A volume is symmetrized by summing linear-rotated copies over the symmetry operators and
dividing by the summed coverage (reweighting), or by the operator count. Cyclic ``Cn``
uses ``n`` Z-rotations; dihedral ``Dn`` adds a 180-degree flip for each. Octahedral/
icosahedral operator sets are a later addition.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from .rotate import rotate_vol


def cyclic_angles(n_fold):
    """``Cn`` operators: ``[k*360/n, 0, 0]`` for k=0..n-1. ``sg_get_cyclic_angles.m``."""
    phi = np.linspace(0, 360, n_fold + 1)[:-1]
    return [[p, 0.0, 0.0] for p in phi]


def dihedral_angles(n_fold):
    """``Dn`` operators: each ``Cn`` angle plus a ``the=180`` flip. ``sg_get_dihedral_angles.m``."""
    phi = np.linspace(0, 360, n_fold + 1)[:-1]
    angles = []
    for p in phi:
        angles.append([p, 0.0, 0.0])
        angles.append([p, 0.0, 180.0])
    return angles


def symmetry_angles(symmetry):
    """Operator Euler list for a symmetry string (``C1``/``Cn``/``Dn``)."""
    s = str(symmetry).strip().lower()
    if s in ("c1", "1"):
        return None
    if s[0] == "c":
        return cyclic_angles(int(s[1:]))
    if s[0] == "d":
        return dihedral_angles(int(s[1:]))
    raise NotImplementedError(f"symmetry {symmetry!r} not ported (only C1/Cn/Dn)")


def symmetrize_volume(vol, symmetry, reweight=True):
    """Symmetrize ``vol`` over the point group. ``sg_symmetrize_volume.m`` (Cn/Dn)."""
    angles = symmetry_angles(symmetry)
    if angles is None:                       # C1: identity
        return backend.asarray(vol)
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    ones = xp.ones_like(vol)

    sum_vol = xp.zeros_like(vol)
    for a in angles:
        sum_vol = sum_vol + rotate_vol(vol, a)
    if reweight:
        wei = xp.zeros_like(vol)
        for a in angles:
            wei = wei + rotate_vol(ones, a)
        return (sum_vol / wei).astype(backend.FLOAT)
    return (sum_vol / len(angles)).astype(backend.FLOAT)
