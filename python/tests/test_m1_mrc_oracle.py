# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 oracle parity: MRC I/O vs MATLAB (sg_mrcwrite), incl. the [x,y,z] axis order.

Oracle: cd parity && ./oracle_console.sh rungs/mrc.sgcmds dumps/mrc
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.io import mrc

DUMPDIR = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "mrc"
MRC = DUMPDIR / "vol_oracle.mrc"


def _require():
    if not MRC.exists():
        pytest.skip(f"oracle dump not found: {MRC} (run parity/oracle_console.sh)")


def test_read_matches_matlab_axis_order():
    _require()
    loadmat = pytest.importorskip("scipy.io").loadmat
    mat = loadmat(str(DUMPDIR / "mrc_oracle.mat"))["vol"].astype(np.float32)  # [x,y,z]
    got = mrc.read_mrc(MRC)
    assert got.shape == mat.shape == (5, 4, 3)
    # vol(x,y,z) = 100x+10y+z would be scrambled if axis order were wrong
    np.testing.assert_array_equal(got, mat)
    assert got[0, 0, 0] == 111.0
    assert got[4, 3, 2] == 543.0


def test_pixel_size():
    _require()
    assert mrc.read_pixel_size(MRC) == pytest.approx(1.96, abs=1e-5)


def test_roundtrip(tmp_path):
    _require()
    got = mrc.read_mrc(MRC)
    out = tmp_path / "rt.mrc"
    mrc.write_mrc(str(out), got, pixel_size=1.96)
    rt = mrc.read_mrc(str(out))
    np.testing.assert_array_equal(rt, got)
    assert mrc.read_pixel_size(str(out)) == pytest.approx(1.96, abs=1e-5)
