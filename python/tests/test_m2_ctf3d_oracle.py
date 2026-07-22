# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 oracle parity: 3D CTF filter vs MATLAB (generate_tm_ctf_filter).

Oracle: cd parity && ./oracle_console.sh rungs/ctf3d.sgcmds dumps/ctf3d
Covers the scaled 1D CTF (Fourier-crop) and the per-tilt cubic-interp deposit into the
wedge slice indices. Per-particle local defocus (calculate_local_defocii) is a later
(M4/M5) refinement and not exercised here. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.filters import wedge, ctf

MAT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "ctf3d" / "ctf3d_oracle.mat"
)
TILTS = [-60, -30, 0, 30, 60]
DEFOCUS = [2.8, 2.9, 3.0, 3.1, 3.2]


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_scaled_1d_ctf_matches():
    m = _load()
    crop_ctf, freq_1d_crop = ctf.scaled_1d_ctf(DEFOCUS, 0.07, 2.7, 300, 1.96, 64, 16)
    np.testing.assert_allclose(backend.to_numpy(freq_1d_crop), m["freq_1d_crop"].ravel(), atol=1e-6)
    np.testing.assert_allclose(crop_ctf, m["crop_ctf"], atol=1e-5)


def test_ctf_3d_deposit_matches():
    m = _load()
    crop_ctf, freq_1d_crop = ctf.scaled_1d_ctf(DEFOCUS, 0.07, 2.7, 300, 1.96, 64, 16)
    w = wedge.generate_wedge_slices(16, TILTS, shift=True)
    c3 = ctf.generate_ctf_3d(
        16, w["slice_idx"], w["wedge_weight"], m["freq_array"], crop_ctf, freq_1d_crop)
    np.testing.assert_allclose(backend.to_numpy(c3), m["ctf_filt"], atol=1e-5)
