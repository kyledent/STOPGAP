# SPDX-License-Identifier: GPL-3.0-or-later
"""ZXZ Euler convention parity: sg_euler2matrix / tom_rotatec / sg_matrix2euler."""
import numpy as np
import pytest

from stopgap_py.geom import euler


def _rz(deg):
    r = np.radians(deg)
    return np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])


def _rx(deg):
    r = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])


@pytest.mark.parametrize("phi,psi,the", [
    (0, 0, 0), (37, 12, 84), (-45, 130, 22), (10, 20, 30), (0, 0, 180),
])
def test_euler2matrix_is_zxz(phi, psi, the):
    # R = Rz(psi) · Rx(the) · Rz(phi) — sg_euler2matrix.m
    expect = _rz(psi) @ _rx(the) @ _rz(phi)
    np.testing.assert_allclose(euler.euler2matrix(phi, psi, the), expect, atol=1e-12)


def test_matrix_is_orthonormal():
    R = euler.euler2matrix(37, 12, 84)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


@pytest.mark.parametrize("phi,psi,the", [
    (30, 45, 90), (0, 90, 180), (135, 225, 60),
])
def test_tom_matrix_matches_plain_at_cardinal(phi, psi, the):
    # Same rotation; tom builder just uses exact cardinal trig → agree to eps
    np.testing.assert_allclose(
        euler.euler2matrix_tom(phi, psi, the),
        euler.euler2matrix(phi, psi, the), atol=1e-12,
    )


def test_tom_90_has_exact_zeros():
    # cardinal-angle table => structural zeros, not 6e-17 fuzz
    R = euler.euler2matrix_tom(0, 90, 0)
    # Rz(90): [[0,-1,0],[1,0,0],[0,0,1]] exactly
    assert R[0, 0] == 0.0 and R[1, 1] == 0.0


@pytest.mark.parametrize("phi,psi,the", [
    (37, 12, 84), (-45, 130, 22), (10, 20, 150), (0, 0, 0),
])
def test_matrix2euler_roundtrip(phi, psi, the):
    R = euler.euler2matrix(phi, psi, the)
    p2, s2, t2 = euler.matrix2euler(R)
    R2 = euler.euler2matrix(p2, s2, t2)
    np.testing.assert_allclose(R2, R, atol=1e-9)


@pytest.mark.parametrize("psi", [0, 33, 90, 200])
def test_matrix2euler_gimbal_the0(psi):
    # the=0 → only combined Z rotation is recoverable
    R = euler.euler2matrix(0, psi, 0)
    p2, s2, t2 = euler.matrix2euler(R)
    assert t2 == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(euler.euler2matrix(p2, s2, t2), R, atol=1e-9)
