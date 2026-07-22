# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 oracle parity: wedgelist read vs MATLAB (sg_wedgelist_read compact).

Oracle: cd parity && ./oracle_console.sh rungs/wedgelist.sgcmds dumps/wedgelist
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.io import wedgelist as W

STAR = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "wedgelist" / "wl_oracle.star"
)


def _wl():
    if not STAR.exists():
        pytest.skip(f"oracle dump not found: {STAR} (run parity/oracle_console.sh)")
    return W.read_wedgelist(STAR)


def test_compact_grouping():
    wl = _wl()
    assert len(wl) == 2
    assert [int(e["tomo_num"]) for e in wl] == [1, 2]
    assert len(wl[0]["tilt_angle"]) == 5
    assert len(wl[1]["tilt_angle"]) == 3


def test_scalar_and_array_fields():
    wl = _wl()
    t1 = wl[0]
    assert t1["pixelsize"] == pytest.approx(1.96, abs=1e-5)
    assert t1["voltage"] == pytest.approx(300.0)
    assert t1["cs"] == pytest.approx(2.7, abs=1e-5)
    np.testing.assert_allclose(t1["tilt_angle"], [-6, -3, 0, 3, 6])
    np.testing.assert_allclose(t1["exposure"], [3.5, 7, 10.5, 14, 17.5])
    np.testing.assert_allclose(wl[1]["tilt_angle"], [-9, 0, 9])


def test_synthesized_defocus_stack():
    wl = _wl()
    d = wl[0]["defocus"]
    assert d.shape == (5, 3)
    np.testing.assert_allclose(d[:, 0], [30000, 30100, 30200, 30300, 30400])
    np.testing.assert_allclose(d[:, 1], [29000, 29100, 29200, 29300, 29400])
    np.testing.assert_allclose(d[:, 2], 10)
