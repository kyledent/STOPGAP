# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 oracle parity: stopgap_py.geom.euler vs MATLAB (sg_euler2matrix / sg_matrix2euler).

The oracle dump is produced by the local MCR R2020b sg_toolbox console:
    cd parity && ./oracle_console.sh rungs/euler.sgcmds dumps/euler
This test SKIPS when the dump is absent, so the suite stays green on machines
without MCR; where the dump exists it asserts round-off parity.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py.geom import euler

DUMP = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "euler" / "euler_oracle.mat"
)


def _load():
    if not DUMP.exists():
        pytest.skip(f"oracle dump not found: {DUMP} (run parity/oracle_console.sh)")
    loadmat = pytest.importorskip("scipy.io").loadmat
    m = loadmat(str(DUMP))
    return m["angs"], m["R"], m["E"]


def test_euler2matrix_matches_oracle():
    angs, R, _ = _load()
    for i, (phi, psi, the) in enumerate(angs):
        np.testing.assert_allclose(
            euler.euler2matrix_tom(phi, psi, the), R[:, :, i], atol=1e-12,
            err_msg=f"euler ({phi},{psi},{the})",
        )


def test_euler2matrix_exact_zero_at_cardinal():
    # cardinal-angle rows must agree to full double precision (table => exact trig)
    angs, R, _ = _load()
    cardinal = {0, 30, 45, 60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330}
    for i, (phi, psi, the) in enumerate(angs):
        if {phi % 360, psi % 360, the % 360} <= cardinal:
            d = np.abs(euler.euler2matrix_tom(phi, psi, the) - R[:, :, i]).max()
            assert d == 0.0, f"cardinal ({phi},{psi},{the}) diff {d}"


def test_matrix2euler_matches_oracle():
    # Compare via the resulting rotation matrix to absorb angle-wrap (225°≡-135°).
    angs, R, E = _load()
    for i in range(angs.shape[0]):
        phi, psi, the = euler.matrix2euler(R[:, :, i])
        Rpy = euler.euler2matrix(phi, psi, the)
        Rml = euler.euler2matrix(*E[i])
        np.testing.assert_allclose(Rpy, Rml, atol=1e-9, err_msg=f"row {i}: {E[i]}")
