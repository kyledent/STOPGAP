# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 oracle parity: 2D rotation + missing-wedge mask vs MATLAB.

Oracle: cd parity && ./oracle_console.sh rungs/wedge.sgcmds dumps/wedge
(tom_rotate_mod and the generate_wedgemask_slices body are run from bundled
primitives.) Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import rotate
from stopgap_py.filters import wedge

MAT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "wedge" / "wedge_oracle.mat"
)
TILTS = [-60, -30, 0, 30, 60]


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


@pytest.mark.parametrize("key,ang", [("rot2d_30", 30), ("rot2d_57", -57)])
def test_rotate_2d_matches_oracle(key, ang):
    m = _load()
    img = m["img2d"].astype(np.float32)
    got = backend.to_numpy(rotate.rotate_2d(img, ang))
    np.testing.assert_allclose(got, m[key], atol=5e-6)


def test_bin_wedge_bit_identical():
    m = _load()
    w = wedge.generate_wedge_slices(16, TILTS)
    np.testing.assert_array_equal(backend.to_numpy(w["bin_wedge"]), m["bin_wedge"])


def test_wedge_weight_bit_identical():
    m = _load()
    w = wedge.generate_wedge_slices(16, TILTS)
    np.testing.assert_allclose(
        backend.to_numpy(w["wedge_weight"]), m["wedge_weight"], atol=1e-6)


def test_slice_idx_matches_oracle():
    # per-tilt Fourier voxel indices (1-based, column-major) drive CTF/exposure deposit
    m = _load()
    w = wedge.generate_wedge_slices(16, TILTS)
    ref = np.sort(m["slice_idx4"].ravel().astype(np.int64))   # MATLAB tilts(4) = 30
    got = np.sort(w["slice_idx"][3])
    np.testing.assert_array_equal(got, ref)
