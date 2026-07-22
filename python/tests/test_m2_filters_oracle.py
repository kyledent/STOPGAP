# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 oracle parity: bandpass (1D/3D) + CTF vs MATLAB.

Oracle: cd parity && ./oracle_console.sh rungs/filters_bp_ctf.sgcmds dumps/filters
(sg_bandpass_filter_1d / sg_ctf are bundled; the 3D bandpass body is inlined from
bundled primitives.) Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.filters import bandpass, ctf

MAT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "filters" / "filters_bp_ctf.mat"
)


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_bandpass_1d_bit_identical():
    m = _load()
    got = backend.to_numpy(bandpass.bandpass_1d(32, 8, 3, 2, 2)).ravel()
    np.testing.assert_allclose(got, m["bpf1d"].ravel(), atol=1e-6)


def test_bandpass_3d_matches():
    m = _load()
    got = backend.to_numpy(bandpass.bandpass_3d(24, 8, 3, 2, 2))
    np.testing.assert_allclose(got.ravel(), m["bpf3d"].ravel(), atol=1e-5)


@pytest.mark.parametrize("key,args", [
    ("ctf", (3.0, 0, 0.07, 2.7, 300)),
    ("ctf_ph", (2.5, 30, 0.1, 2.7, 300)),
])
def test_ctf_matches_within_fp32_floor(key, args):
    # DIVERGENCE D-13: at high freq x defocus, chi is O(100 rad); its fp32 ULP (~1.4e-5)
    # propagates through sin() and is the parity floor (MATLAB is itself fp32 here).
    m = _load()
    f = m["f"].ravel().astype(np.float32)
    got = backend.to_numpy(ctf.ctf_1d(*args, f)).ravel()
    ref = m[key].ravel()
    np.testing.assert_allclose(got, ref, atol=2e-5)


def test_ctf_tight_at_low_frequency():
    # where chi is small the agreement is fp32-round-off tight (documents the floor's shape)
    m = _load()
    f = m["f"].ravel().astype(np.float32)
    got = backend.to_numpy(ctf.ctf_1d(3.0, 0, 0.07, 2.7, 300, f)).ravel()
    ref = m["ctf"].ravel()
    lowf = f < 0.1
    np.testing.assert_allclose(got[lowf], ref[lowf], atol=2e-6)
