# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 oracle parity: grids + shift vs MATLAB (sg_frequencyarray/distancearray/shift_vol).

Oracle: cd parity && ./oracle_console.sh rungs/grids.sgcmds dumps/grids
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import grids, shift

DUMP = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "grids" / "grids_oracle.mat"
)
SHAPE = (12, 10, 8)  # non-cubic — exercises per-axis floor(dim/2)


def _load():
    if not DUMP.exists():
        pytest.skip(f"oracle dump not found: {DUMP} (run parity/oracle_console.sh)")
    loadmat = pytest.importorskip("scipy.io").loadmat
    return loadmat(str(DUMP))


def test_frequency_array_matches_oracle():
    m = _load()
    # fp64 grids reproduce MATLAB double exactly
    np.testing.assert_allclose(
        backend.to_numpy(grids.frequency_array(SHAPE, 0.5)), m["freq_half"], atol=1e-12)
    np.testing.assert_allclose(
        backend.to_numpy(grids.frequency_array(SHAPE, 1.96)), m["freq_phys"], atol=1e-12)


def test_distance_array_matches_oracle():
    m = _load()
    np.testing.assert_allclose(
        backend.to_numpy(grids.distance_array(SHAPE, 1)), m["dist"], atol=1e-12)


@pytest.mark.parametrize("key,sh", [
    ("shift_int", [2, -3, 1]), ("shift_sub", [1.5, 0.25, -2.75]),
])
def test_shift_vol_matches_oracle(key, sh):
    m = _load()
    vol = m["vol"].astype(np.float32)
    got = backend.to_numpy(shift.shift_vol(vol, sh))
    np.testing.assert_allclose(got, m[key], atol=5e-5, rtol=0)
