# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Search orientations around a particle: the axis moves by the cone angle and nothing else turns."""
import numpy as np
import pytest

from stopgap_py.geom.euler import euler2matrix
from stopgap_py.subtomo.angles import calculate_cone_angle_list, compose_search_eulers

POSES = [(0, 0, 0), (30, 40, 0), (25, -70, 0.01), (10, 20, 3), (40, 70, 50), (200, 100, 90), (15, 60, 180), (15, 60, 177)]
GRID = calculate_cone_angle_list(4, 2, 3, 2)


def _mats(e):
    return np.stack([euler2matrix(*map(float, k)) for k in zip(*e)])


def _angle(a, b):
    return np.degrees(np.arccos(np.clip((np.einsum("...ji,...ji->...", a, b) - 1) / 2, -1, 1)))


@pytest.mark.parametrize("pose", POSES)
def test_each_step_is_the_requested_rotation(pose):
    e = compose_search_eulers(GRID, *map(float, pose))
    assert [v[0] for v in e] == list(pose)                                        # entry 0: the pose itself
    r0, r = euler2matrix(*map(float, pose)), _mats(e)
    dphi, _, cone = GRID
    np.testing.assert_allclose(np.degrees(np.arccos(np.clip(r[:, :, 2] @ r0[:, 2], -1, 1))), cone, atol=1e-4)
    flat = dphi == 0
    np.testing.assert_allclose(_angle(r[flat], r0), cone[flat], atol=1e-4)        # no in-plane turn is added
    np.testing.assert_allclose(_angle(r[cone == 0], r0), np.abs(dphi[cone == 0]), atol=1e-4)
    assert np.all(_angle(r, r0) <= cone + np.abs(dphi) + 1e-4)


@pytest.mark.parametrize("pose", [p for p in POSES if 0 < p[2] < 180])
def test_axes_are_those_of_the_stock_search(pose):
    new, old = (_mats(compose_search_eulers(GRID, *map(float, pose), stock=s)) for s in (False, True))
    np.testing.assert_allclose(new[:, :, 2], old[:, :, 2], atol=1e-9)


def test_stock_search_misses_the_pose_at_zero_tilt():
    r = _mats(compose_search_eulers(GRID, 0.0, 0.0, 0.0, stock=True))
    assert _angle(r, np.eye(3)).min() > 3.9


def test_alignment_score_is_a_correlation():
    """The reference against itself scores 1 at its own pose and less elsewhere, whatever constant it carries."""
    from stopgap_py import backend
    from stopgap_py.subtomo import align

    n, rng = 24, np.random.default_rng(2)
    ax = np.arange(n) - n // 2
    r = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    f = lambda v: backend.asarray(np.asarray(v, dtype=np.float32))
    ref = np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * 3)) * np.fft.ifftshift(np.exp(-(r / 4) ** 2))).real
    ref = ref / ref.std() + 0.1 * ax[:, None, None]
    mask, one = np.exp(-(r ** 2) / 60) * (r < 11), f(np.ones((n,) * 3))
    eulers = [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 0.0, 5.0), (0.0, 90.0, 15.0)]
    got = []
    for offset in (0.0, 3.0):
        target = align.prepare_subtomo(f(ref), one, one)
        s = [v for v, _ in align.score_candidates(*target, f(ref + offset), f(mask), f(r < 5), one, one, eulers, n)]
        stack = backend.to_numpy(align._score_orientations_max_stack(*target, f(ref + offset), f(mask), f(r < 5),
                                                                     one, one, eulers))
        assert s[0] == pytest.approx(1.0, abs=2e-3) and max(s[1:]) < 0.995
        assert int(np.argmax(stack)) == 0 and stack.max() < 1.002
        got.append(s)
    np.testing.assert_allclose(got[0], got[1], atol=2e-3)


def test_flat_region_scores_zero_not_nan():
    from stopgap_py import backend
    from stopgap_py.score.flcf import flcf_ratio

    v = backend.asarray(np.array([4.0, 0.0, -1e-9], dtype=np.float32))
    np.testing.assert_allclose(backend.to_numpy(flcf_ratio(backend.asarray(np.array([6.0, 0.0, 1.0], dtype=np.float32)), 3.0, v)), [1, 0, 0])
