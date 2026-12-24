# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: cone angle search + euler composition vs MATLAB.

Oracle: cd parity && ./oracle_console.sh rungs/angles.sgcmds dumps/angles
(calculate_cone_angles is bundled; the list + compose bodies are inlined.)
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.subtomo import angles

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "angles" / "angles_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_cone_angles():
    m = _load()
    cone = angles.calculate_cone_angles(15, 2, "complete")
    np.testing.assert_allclose(cone, m["cone_angles"], atol=1e-10)


def test_cone_angle_list():
    m = _load()
    al = angles.calculate_cone_angle_list(15, 2, 20, 1)
    np.testing.assert_allclose(al, m["anglist"], atol=1e-10)
    # no-rotation phi (0) is placed first
    assert al[0, 0] == pytest.approx(0.0)


def test_compose_search_eulers():
    m = _load()
    al = angles.calculate_cone_angle_list(15, 2, 20, 1)
    cphi, cpsi, cthe = angles.compose_search_eulers(al, 30, 45, 60, stock=True)
    np.testing.assert_allclose(cphi, m["cphi"].ravel(), atol=1e-9)
    np.testing.assert_allclose(cpsi, m["cpsi"].ravel(), atol=1e-9)
    np.testing.assert_allclose(cthe, m["cthe"].ravel(), atol=1e-9)
