# SPDX-License-Identifier: GPL-3.0-or-later
"""M4 oracle parity: TM tiling geometry vs MATLAB (determine_tile_size, get_tm_coords).

Oracle: cd parity && ./oracle_console.sh rungs/tiling.sgcmds dumps/tiling
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.tm import tiling

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "tiling" / "tiling_oracle.mat"
TOMO, TMPL, TSP = [64, 48, 40], 16, 32


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_determine_tile_size():
    m = _load()
    grid, patch, tile, _ = tiling.determine_tile_size(TOMO, TMPL, TSP)
    np.testing.assert_array_equal(grid, m["grid"].ravel())
    np.testing.assert_array_equal(patch, m["patchsize"].ravel())
    np.testing.assert_array_equal(tile, m["tilesize"].ravel())


def test_round_to_even():
    np.testing.assert_array_equal(
        tiling.round_to_even([7.5, 8.2, 6.9, 10.0, 0.0]), [8, 8, 6, 10, 0])


@pytest.mark.parametrize("key", ["bs", "be", "es", "ee", "ts", "te", "cs", "ce"])
def test_get_tm_coords(key):
    m = _load()
    grid, _, tile, _ = tiling.determine_tile_size(TOMO, TMPL, TSP)
    c, n = tiling.get_tm_coords(TOMO, grid, tile)
    assert n == int(m["n_tiles"].ravel()[0])
    np.testing.assert_array_equal(c[key], m[key].astype(np.int64))


def test_prepare_matchlist_single_template():
    m = _load()
    grid, _, tile, _ = tiling.determine_tile_size(TOMO, TMPL, TSP)
    _, n = tiling.get_tm_coords(TOMO, grid, tile)
    ml, nm = tiling.prepare_matchlist(n, [5])
    assert nm == n * 5 and ml.shape == (n * 5, 3)
    assert np.array_equal(np.unique(ml[:, 0]), np.arange(1, n + 1))   # 1-based tiles
    assert set(ml[:, 2].tolist()) == set(range(1, 6))                 # ang 1..5
