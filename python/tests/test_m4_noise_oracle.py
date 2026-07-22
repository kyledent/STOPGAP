# SPDX-License-Identifier: GPL-3.0-or-later
"""M4 oracle parity: phase-randomization noise correction vs MATLAB.

Oracle: cd parity && ./oracle_console.sh rungs/noise.sgcmds dumps/noise
The correction *mechanism* is validated given the oracle's phase-randomized templates;
generating those templates bit-identically needs MATLAB's RNG (DIVERGENCE D-14), asserted
here as an expected difference. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.tm import matcher, noise

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "noise" / "noise_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_noise_map_mechanism():
    # given the oracle's phase-randomized templates, the noise loop is faithful
    m = _load()
    angles = m["angles"].astype(np.float64)
    ang_list = [angles[:, a] for a in range(angles.shape[1])]
    pr = [m["pr1"].astype(np.float32), m["pr2"].astype(np.float32)]
    ct, ct2 = matcher.prepare_tile(m["tile"].astype(np.float32), m["tile_filt"].astype(np.float32))
    nmap = noise.noise_map(ct, ct2, pr, m["mask"].astype(np.float32),
                           m["tmpl_filt"].astype(np.float32), ang_list, [24, 24, 24],
                           ([5, 5, 5], [20, 20, 20]))
    np.testing.assert_allclose(backend.to_numpy(nmap), m["n_map"], atol=1e-4)


def test_noise_correction_bit_identical():
    m = _load()
    corr = noise.apply_noise_correction(m["s_map"].astype(np.float32), m["n_map"].astype(np.float32))
    np.testing.assert_allclose(backend.to_numpy(corr), m["corrected"], atol=1e-6)


def test_D14_rng_templates_differ():
    # DIVERGENCE D-14: numpy RNG != MATLAB rng/randperm -> different (valid) scrambling
    m = _load()
    mypr = backend.to_numpy(
        noise.generate_phase_randomized(m["tmpl"].astype(np.float32),
                                        m["tmpl_filt"].astype(np.float32), 2, 12345)[0])
    assert np.abs(mypr - m["pr1"]).max() > 1e-2   # differs, as documented
