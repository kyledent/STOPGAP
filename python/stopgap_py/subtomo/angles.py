# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Angular search for subtomogram alignment — ports of calculate_cone_angles.m,
calculate_cone_angle_list.m and the cone branch of compose_search_eulers.m.

A cone search samples theta rings (cone opening), azimuthal psi around each ring
(~uniform on the sphere), and an in-plane phi (with no-rotation placed first). The
search grid is then *composed* onto each particle's current orientation.
"""
from __future__ import annotations

import math

import numpy as np

from ..geom.euler import euler2matrix


def calculate_cone_angles(angincr, angiter, cone_search_type="complete"):
    """(2, n_cones) array of ``[psi; theta]`` cone samples. ``calculate_cone_angles.m``."""
    if angincr * angiter > 180:
        angiter = math.ceil(180 / angincr)
        angincr = 180 / angiter

    the_array = angincr * np.arange(angiter + 1, dtype=np.float64)   # 0:angincr:angincr*angiter
    if the_array.size == 0:
        the_array = np.array([0.0])
    arc = 2 * np.pi * (angincr / 360)

    cols = [np.array([[0.0], [0.0]])]                                # theta=0 -> single point
    for i in range(1, the_array.size):                              # MATLAB 1-based ring index
        theta = the_array[i]
        if theta >= 180:
            cols.append(np.array([[0.0], [180.0]]))
            continue
        r = math.sin(math.radians(theta))
        c = 2 * np.pi * r
        if cone_search_type == "coarse":
            n_psi = math.ceil(c / (arc * i))          # arc*(i-1) in MATLAB, i here is 0-based+1
        else:  # 'complete'
            n_psi = math.ceil(c / arc)
        psi_angles = np.linspace(0, 360, n_psi + 1)[:-1]            # 0:360/n_psi:360 drop last
        cols.append(np.stack([psi_angles, np.full(psi_angles.size, theta)]))
    # first-point column had theta=0; keep only if the_array[0]==0 (it always is)
    return np.concatenate(cols, axis=1)


def calculate_cone_angle_list(angincr, angiter, phi_angincr, phi_angiter,
                              cone_search_type="complete"):
    """(3, N) search grid ``[phi; psi; theta]``. ``calculate_cone_angle_list.m``.

    ``phi`` is arranged so no-rotation (0) is first (via the MATLAB ``circshift``).
    """
    cone = calculate_cone_angles(angincr, angiter, cone_search_type)
    n_cones = cone.shape[1]
    phi_range = phi_angincr * phi_angiter
    phi_array = np.arange(-phi_range, phi_range + phi_angincr / 2, phi_angincr, dtype=np.float64)
    if phi_array.size == 0:
        phi_array = np.array([0.0])
    else:
        phi_array = np.roll(phi_array, -phi_angiter)               # no-rotation to front
    n_phi = phi_array.size

    phi_row = np.repeat(phi_array, n_cones)
    psi_row = np.tile(cone[0], n_phi)
    the_row = np.tile(cone[1], n_phi)
    return np.stack([phi_row, psi_row, the_row])


def _point_rotate(r, phi, psi, the):
    """``tom_pointrotate`` = euler2matrix(phi,psi,the) @ r (plain trig ZXZ)."""
    return euler2matrix(phi, psi, the) @ np.asarray(r, dtype=np.float64)


def compose_search_eulers(anglist, motl_phi, motl_psi, motl_the, stock=False):
    """Compose the cone search grid onto a particle orientation → arrays ``(phi, psi, the)`` of length N.

    Each candidate tilts the particle's axis by the cone angle in the direction of the cone azimuth and
    turns it in plane by the ``phi`` increment, and nothing else, so entry 0 is the pose itself.

    ``stock=True`` is ``compose_search_eulers.m``. It aims at the same axes but keeps ``phi`` while ``psi``
    follows the azimuth, which adds an in-plane turn of about ``cos(the)`` times the change in ``psi``:
    small for side views, any size near ``the = 0``. At ``the = 0`` exactly, ``psi`` becomes 90 for the
    unmoved axis too, and the pose itself is not searched.
    """
    dphi, a, t = np.asarray(anglist, dtype=np.float64)
    if stock:
        phi, psi, the = np.empty((3, a.size))
        for i in range(a.size):
            r = _point_rotate(_point_rotate([0.0, 0.0, 1.0], 0.0, a[i], t[i]), 0.0, motl_psi, motl_the)
            phi[i] = motl_phi + dphi[i]
            psi[i] = math.degrees(math.atan2(r[1], r[0])) + 90
            the[i] = math.degrees(math.atan2(math.sqrt(r[0] ** 2 + r[1] ** 2), r[2]))
        return phi, psi, the
    # new = Rz(psi) Rx(the) . [Rz(a) Rx(t) Rz(-a)] . Rz(phi + dphi)
    ca, sa, ct, st = np.cos(np.radians(a)), np.sin(np.radians(a)), np.cos(np.radians(t)), np.sin(np.radians(t))
    step = np.array([[ca * ca + sa * sa * ct, ca * sa * (1 - ct), sa * st],
                     [ca * sa * (1 - ct), sa * sa + ca * ca * ct, -ca * st],
                     [-sa * st, ca * st, ct]])
    m = np.einsum("ij,jkn->ikn", euler2matrix(0.0, motl_psi, motl_the), step)
    s = np.hypot(m[0, 2], m[1, 2])
    the = np.degrees(np.arctan2(s, m[2, 2]))
    pole = s < 1e-9                                     # phi and psi are one angle there: keep it all in psi
    turn = np.where(pole, 0.0, np.degrees(np.arctan2(m[2, 0], m[2, 1])))
    psi = np.where(pole, np.degrees(np.arctan2(m[1, 0], m[0, 0])), np.degrees(np.arctan2(m[0, 2], -m[1, 2])))
    still = t == 0                                      # no step: the pose exactly as given
    return (motl_phi + dphi + np.where(still, 0.0, turn), np.where(still, motl_psi, psi),
            np.where(still, motl_the, the))
