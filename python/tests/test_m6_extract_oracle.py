# SPDX-License-Identifier: GPL-3.0-or-later
"""M6 oracle parity: subtomogram extraction vs MATLAB (extract_subtomos).

Oracle: cd parity && ./oracle_console.sh rungs/extract.sgcmds dumps/extract
Includes edge particles (clamping / zero-pad). Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.extract import extract

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "extract" / "extract_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


@pytest.mark.parametrize("i", [0, 1, 2])
def test_extract_coords(i):
    m = _load()
    pos = m["positions"].astype(np.float64)[:, i]
    es, ee, ss, se = extract.extract_coords(pos, 16, [40, 40, 40])
    np.testing.assert_array_equal(es, m["es"][:, i])
    np.testing.assert_array_equal(ee, m["ee"][:, i])
    np.testing.assert_array_equal(ss, m["ss"][:, i])
    np.testing.assert_array_equal(se, m["se"][:, i])


@pytest.mark.parametrize("i", [0, 1, 2])
def test_extract_subtomo(i):
    m = _load()
    pos = m["positions"].astype(np.float64)[:, i]
    sub = backend.to_numpy(extract.extract_subtomo(m["tomo"].astype(np.float32), pos, 16))
    np.testing.assert_allclose(sub, m["subs"][:, :, :, i], atol=1e-5)
