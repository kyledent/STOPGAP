# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""ZXZ Euler-angle conventions (AV3/TOM), parity-critical.

STOPGAP uses **intrinsic ZXZ** Euler angles ``(phi, psi, the)`` in DEGREES with

    R(phi, psi, the) = Rz(psi) · Rx(the) · Rz(phi)

The middle axis is **X**, despite the TOM ``tom_rotate.m`` comment saying "new Y".
Source of truth: ``sg_toolbox/sg_euler2matrix.m`` (verified identical, element by
element, to the ``rm`` matrix built in ``sg_toolbox/tom/tom_rotatec.c:215-223``).

Two matrix builders are provided:
- :func:`euler2matrix` — plain ``cosd``/``sind`` (the ``sg_euler2matrix`` maths).
- :func:`euler2matrix_tom` — honours the cardinal-angle exact-trig table so it is
  bit-faithful to the rotation engine (``tom_rotatec``) used for all volume
  rotations. Use this one wherever rotation parity matters.

The inverse, :func:`matrix2euler`, mirrors ``sg_matrix2euler.m`` including its
gimbal-lock branches at ``m33 = ±1``.
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import resolve_trig


def _rz(c: float, s: float) -> np.ndarray:
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _rx(c: float, s: float) -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]], dtype=np.float64)


def euler2matrix(phi: float, psi: float, the: float) -> np.ndarray:
    """R = Rz(psi)·Rx(the)·Rz(phi), angles in degrees (``sg_euler2matrix.m``)."""
    cp, sp = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    cs, ss = math.cos(math.radians(psi)), math.sin(math.radians(psi))
    ct, st = math.cos(math.radians(the)), math.sin(math.radians(the))
    return _rz(cs, ss) @ _rx(ct, st) @ _rz(cp, sp)


def euler2matrix_tom(phi: float, psi: float, the: float) -> np.ndarray:
    """As :func:`euler2matrix` but using the cardinal-angle exact-trig table.

    Bit-faithful to ``tom_rotatec.c``: cardinal angles (0/30/45/…/330°) get exact
    trig values, so e.g. a 90° rotation has an exactly-zero cosine rather than
    ``6e-17``. Built directly from the ``rm`` closed form to match the C code's
    exact arithmetic order.
    """
    cp, sp = resolve_trig(phi)
    cs, ss = resolve_trig(psi)
    ct, st = resolve_trig(the)
    # Closed form transcribed from tom_rotatec.c:215-223 (rm[row][col]).
    return np.array([
        [cs * cp - ct * ss * sp, -cs * sp - ct * ss * cp, st * ss],
        [ss * cp + ct * cs * sp, -ss * sp + ct * cs * cp, -st * cs],
        [st * sp, st * cp, ct],
    ], dtype=np.float64)


def matrix2euler(m: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`euler2matrix` → ``(phi, psi, the)`` degrees.

    Mirrors ``sg_matrix2euler.m``: ``the = acosd(m33)``; away from gimbal lock
    ``phi = atan2d(m31, m32)``, ``psi = atan2d(m13, -m23)``; at ``m33 = ±1`` the
    two Z rotations are degenerate, so ``phi = 0`` and ``psi`` absorbs the
    in-plane rotation.
    """
    m = np.asarray(m, dtype=np.float64)
    m33 = float(np.clip(m[2, 2], -1.0, 1.0))
    the = math.degrees(math.acos(m33))
    if abs(m33) >= 1.0 - 1e-12:  # gimbal lock: the ≈ 0 or 180
        phi = 0.0
        # m11 = cos(psi±phi); m21 = sin(psi±phi) → recover the combined angle
        psi = math.degrees(math.atan2(m[1, 0], m[0, 0]))
        the = 0.0 if m33 > 0 else 180.0
    else:
        phi = math.degrees(math.atan2(m[2, 0], m[2, 1]))
        psi = math.degrees(math.atan2(m[0, 2], -m[1, 2]))
    return phi, psi, the
