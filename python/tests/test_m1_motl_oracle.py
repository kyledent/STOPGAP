# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 oracle parity: motl I/O vs MATLAB (sg_motl_write2 / sg_motl_read2).

Oracle: cd parity && ./oracle_console.sh rungs/motl.sgcmds dumps/motl
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.constants import MOTL_FIELDS
from stopgap_py.io import motl as M

DUMPDIR = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "motl"
STAR = DUMPDIR / "motl_oracle.star"


def _require():
    if not STAR.exists():
        pytest.skip(f"oracle dump not found: {STAR} (run parity/oracle_console.sh)")


def test_read_matches_mat_struct():
    _require()
    loadmat = pytest.importorskip("scipy.io").loadmat
    mat = loadmat(str(DUMPDIR / "motl_oracle.mat"),
                  squeeze_me=True, struct_as_record=False)["motl"]
    got = M.read_motl(STAR)
    assert list(got["halfset"]) == ["A", "B", "A"]
    for f in MOTL_FIELDS:
        if f == "halfset":
            continue
        ref = np.atleast_1d(getattr(mat, f)).astype(np.float64)
        # file stores 4-dp floats; parsing recovers the same fp32 the writer emitted
        np.testing.assert_allclose(got[f].astype(np.float64), ref, atol=1e-4)


def test_write_is_byte_identical():
    _require()
    got = M.read_motl(STAR)
    out = DUMPDIR / "motl_py_test.star"
    M.write_motl(str(out), got)
    assert out.read_bytes() == STAR.read_bytes()


def test_roundtrip_values_stable():
    _require()
    m1 = M.read_motl(STAR)
    out = DUMPDIR / "motl_rt.star"
    M.write_motl(str(out), m1)
    m2 = M.read_motl(out)
    for f in MOTL_FIELDS:
        np.testing.assert_array_equal(m2[f], m1[f])
