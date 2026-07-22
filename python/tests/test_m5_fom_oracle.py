# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: FOM weighting vs MATLAB (apply_fom_weighting).

Oracle: cd parity && ./oracle_console.sh rungs/fom.sgcmds dumps/fom
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.subtomo import average

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "fom" / "fom_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_fom_weighting_matches():
    m = _load()
    fom = average.apply_fom_weighting(
        m["refA"].astype(np.float32), m["refB"].astype(np.float32), m["fsc"].ravel())
    np.testing.assert_allclose(backend.to_numpy(fom), m["fom_avg"], atol=1e-4)
