# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: plain (deterministic) masked FSC vs MATLAB (calculate_fsc core).

Oracle: cd parity && ./oracle_console.sh rungs/fsc.sgcmds dumps/fsc
The phase-randomized mask correction is RNG-dependent (D-14 class) and not covered here;
this validates the deterministic FSC curve. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.subtomo import fsc as fscmod

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "fsc" / "fsc_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_fsc_matches_oracle():
    m = _load()
    got = fscmod.fsc(m["refA"].astype(np.float32), m["refB"].astype(np.float32),
                     m["mask"].astype(np.float32))
    np.testing.assert_allclose(got, m["fsc"].ravel(), atol=1e-4)


def test_fsc_shape_and_range():
    m = _load()
    got = fscmod.fsc(m["refA"].astype(np.float32), m["refB"].astype(np.float32),
                     m["mask"].astype(np.float32))
    assert got.shape == (12,)          # floor(24/2)
    assert got[0] == pytest.approx(1.0, abs=1e-4)   # fully correlated at DC shell
