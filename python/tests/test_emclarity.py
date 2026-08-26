# SPDX-License-Identifier: GPL-3.0-or-later
"""emClarity subTomoMeta reader: struct navigation, IGNORE culling, column-major rotation → Euler."""
import numpy as np
import pytest

from stopgap_py.geom.euler import euler2matrix
from stopgap_py.io.emclarity import (CLASS, HALF_SET, IGNORE, POSITION, ROTATION, SCORE, STRIDE,
                                     count_particles, geometry_to_motl, read_subtomometa,
                                     rotation_matrix)

sio = pytest.importorskip("scipy.io")


def _row(pos, R, half, score=0.5, cls=1):
    r = np.zeros(STRIDE)
    r[POSITION] = pos
    r[ROTATION] = R.flatten(order="F")            # emClarity stores column-major
    r[HALF_SET] = half
    r[SCORE] = score
    r[CLASS] = cls
    return r


def _write(tmp_path, rows_by_tomo, cycle="cycle001", geom="Avg_geometry"):
    meta = {"subTomoMeta": {cycle: {geom: {t: np.asarray(r) for t, r in rows_by_tomo.items()}}}}
    p = str(tmp_path / "meta.mat")
    sio.savemat(p, meta)
    return p


def test_reader_culls_ignore_and_preserves_geometry(tmp_path):
    phi, psi, the = 30.0, 40.0, 50.0
    R = euler2matrix(phi, psi, the)
    rows = np.array([
        _row([10, 20, 30], R, 1, 0.6, 1),
        _row([40, 50, 60], euler2matrix(10, 20, 80), 2, 0.4, 1),
        _row([0, 0, 0], np.eye(3), 1, 0.1, IGNORE),        # dropped
    ])
    p = _write(tmp_path, {"tomoA": rows})
    geom = read_subtomometa(p)
    assert set(geom) == {"tomoA"}
    assert count_particles(geom) == 2                      # IGNORE row removed

    motl, tnums = geometry_to_motl(geom)
    assert len(motl["motl_idx"]) == 2
    assert list(motl["orig_x"]) == [10, 40]                # positions preserved, in order
    assert list(motl["halfset"]) == ["A", "B"]             # 1->A, 2->B (gold-standard)
    # column-major rotation -> matrix2euler(euler2matrix(...)) round-trips
    assert motl["phi"][0] == pytest.approx(phi, abs=1e-6)
    assert motl["psi"][0] == pytest.approx(psi, abs=1e-6)
    assert motl["the"][0] == pytest.approx(the, abs=1e-6)


def test_rotation_is_read_column_major(tmp_path):
    R = euler2matrix(15.0, 25.0, 35.0)
    r = _row([1, 2, 3], R, 1)
    flat = np.asarray(r[ROTATION])
    assert np.allclose(rotation_matrix(r), R)              # F-order reshape recovers R
    assert np.allclose(flat.reshape(3, 3, order="C"), R.T)  # a row-major read would transpose it


def test_transpose_flag_changes_convention(tmp_path):
    R = euler2matrix(30.0, 40.0, 50.0)
    rows = np.array([_row([5, 5, 5], R, 1)])
    geom = read_subtomometa(_write(tmp_path, {"t": rows}))
    m_direct, _ = geometry_to_motl(geom, transpose=False)
    m_inv, _ = geometry_to_motl(geom, transpose=True)
    # Rᵀ = R⁻¹ for a rotation, so the recovered Euler differs
    assert (m_direct["phi"][0], m_direct["psi"][0], m_direct["the"][0]) != \
           (m_inv["phi"][0], m_inv["psi"][0], m_inv["the"][0])


def test_handles_26xN_transposed_state(tmp_path):
    rows = np.array([_row([1, 1, 1], np.eye(3), 1), _row([2, 2, 2], np.eye(3), 2)])
    geom = read_subtomometa(_write(tmp_path, {"t": rows.T}))   # stored 26 x N
    assert count_particles(geom) == 2
