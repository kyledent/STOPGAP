# SPDX-License-Identifier: GPL-3.0-or-later
"""Point-group symmetrization parity vs MATLAB (sg_symmetrize_volume).

Oracle: cd parity && ./oracle_console.sh rungs/symmetry.sgcmds dumps/symmetry
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import symmetry

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "symmetry" / "symmetry_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


@pytest.mark.parametrize("sym,key", [("C3", "symC3"), ("C4", "symC4"),
                                     ("C5", "symC5"), ("D2", "symD2")])
def test_symmetrize_matches(sym, key):
    m = _load()
    got = backend.to_numpy(symmetry.symmetrize_volume(m["vol"].astype(np.float32), sym))
    np.testing.assert_allclose(got, m[key], atol=1e-5)


def test_c1_is_identity():
    v = np.arange(8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    np.testing.assert_array_equal(backend.to_numpy(symmetry.symmetrize_volume(v, "C1")), v)


def test_cyclic_angle_count():
    assert len(symmetry.cyclic_angles(4)) == 4
    assert len(symmetry.dihedral_angles(2)) == 4
    assert symmetry.cyclic_angles(4)[0] == [0.0, 0.0, 0.0]     # identity first
