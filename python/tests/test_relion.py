# SPDX-License-Identifier: GPL-3.0-or-later
"""RELION 5 particle reader: Euler matrix, pose → STOPGAP Euler, positions, names, half-sets."""
import math

import numpy as np
import pytest

from stopgap_py.geom.euler import euler2matrix
from stopgap_py.io import relion as rl


def _rand_angles(rng, n):
    return np.column_stack([rng.uniform(-180, 180, n), np.degrees(np.arccos(rng.uniform(-1, 1, n))),
                            rng.uniform(-180, 180, n)])


def test_relion_matrix_is_a_rotation_and_matches_zyz():
    rng = np.random.default_rng(0)
    for rot, tilt, psi in _rand_angles(rng, 50):
        A = rl.relion_matrix(rot, tilt, psi)
        assert np.allclose(A @ A.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(A), 1)
        # anglesToMatrix3 = Rz(psi)·Ry(tilt)·Rz(rot) with RELION's (passive) elementary matrices
        def rz(a):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

        def ry(a):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        assert np.allclose(A, rz(psi) @ ry(tilt) @ rz(rot), atol=1e-12)


def test_relion_angles_round_trip():
    rng = np.random.default_rng(1)
    for ang in _rand_angles(rng, 50):
        A = rl.relion_matrix(*ang)
        assert np.allclose(rl.relion_matrix(*rl.relion_angles(A)), A, atol=1e-10)
    A = rl.relion_matrix(30.0, 0.0, 15.0)                  # gimbal: only rot+psi defined
    assert np.allclose(rl.relion_matrix(*rl.relion_angles(A)), A, atol=1e-10)


def _star(tmp_path, rows, labels, optics=True):
    lines = ["", "data_optics", "", "loop_", "_rlnOpticsGroup #1", "_rlnTomoTiltSeriesPixelSize #2",
             "1 2.0", ""] if optics else []
    lines += ["data_particles", "", "loop_"] + [f"_{lab} #{i + 1}" for i, lab in enumerate(labels)]
    lines += [" ".join(str(v) for v in r) for r in rows]
    p = tmp_path / "p.star"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_particles_to_motl_pose_position_half(tmp_path):
    labels = ["rlnTomoName", "rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst",
              "rlnCenteredCoordinateZAngst", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst",
              "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnRandomSubset", "rlnTomoParticleName"]
    rows = [["ta", 10.0, -4.0, 2.0, 2.0, 0.0, -2.0, 20.0, 70.0, -40.0, 1, "ta/7"],
            ["tb", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -150.0, 120.0, 10.0, 2, "tb/3"]]
    parts, optics = rl.read_particles(_star(tmp_path, rows, labels))
    assert float(optics["rlnTomoTiltSeriesPixelSize"][0]) == 2.0
    motl, tn = rl.particles_to_motl(parts, 2.0, {"ta": (100, 80, 40), "tb": (64, 64, 32)})
    # position: (centred − origin)/px + size/2 + 1
    assert np.allclose([motl["orig_x"][0], motl["orig_y"][0], motl["orig_z"][0]],
                       [(10 - 2) / 2 + 51, -4 / 2 + 41, (2 + 2) / 2 + 21])
    assert np.allclose([motl["orig_x"][1], motl["orig_y"][1], motl["orig_z"][1]], [33, 33, 17])
    # pose: STOPGAP's matrix equals RELION's A (particle → tomogram)
    for i, (r, t, p) in enumerate([(20.0, 70.0, -40.0), (-150.0, 120.0, 10.0)]):
        R = euler2matrix(motl["phi"][i], motl["psi"][i], motl["the"][i])
        assert np.allclose(R, rl.relion_matrix(r, t, p), atol=1e-10)
    motl_T, _ = rl.particles_to_motl(parts, 2.0, {"ta": (100, 80, 40), "tb": (64, 64, 32)},
                                     transpose=True)
    R = euler2matrix(motl_T["phi"][0], motl_T["psi"][0], motl_T["the"][0])
    assert np.allclose(R, rl.relion_matrix(20.0, 70.0, -40.0).T, atol=1e-10)
    assert list(motl["halfset"]) == ["A", "B"]
    assert tn == {"ta": 1, "tb": 2}
    assert rl.particle_names(parts) == [("ta", 7), ("tb", 3)]


def test_subtomogram_matrix_composes_and_rotates_origin(tmp_path):
    labels = ["rlnTomoName", "rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst",
              "rlnCenteredCoordinateZAngst", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst",
              "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnTomoSubtomogramRot",
              "rlnTomoSubtomogramTilt", "rlnTomoSubtomogramPsi"]
    rows = [["ta", 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 10.0, 20.0, 30.0, 90.0, 0.0, 0.0]]
    parts, _ = rl.read_particles(_star(tmp_path, rows, labels))
    A = rl.particle_matrices(parts)[0]
    S = rl.relion_matrix(90.0, 0.0, 0.0)
    assert np.allclose(A, S @ rl.relion_matrix(10.0, 20.0, 30.0))
    off = rl.particle_offsets_px(parts, 1.0)[0]
    assert np.allclose(off, -(S @ np.array([2.0, 0.0, 0.0])))


def test_read_tomogram_sizes(tmp_path):
    p = tmp_path / "t.star"
    p.write_text("data_global\n\nloop_\n_rlnTomoName #1\n_rlnTomoSizeX #2\n_rlnTomoSizeY #3\n"
                 "_rlnTomoSizeZ #4\nta 100 80 40\ntb 64 64 32\n\ndata_ta\n\nloop_\n_rlnTomoProjX #1\n[1,0,0,0]\n")
    assert rl.read_tomogram_sizes(p) == {"ta": (100.0, 80.0, 40.0), "tb": (64.0, 64.0, 32.0)}


def test_missing_optics_is_tolerated(tmp_path):
    labels = ["rlnTomoName", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]
    parts, optics = rl.read_particles(_star(tmp_path, [["ta", 0, 0, 0]], labels, optics=False))
    assert optics == {} and parts["rlnTomoName"] == ["ta"]
    with pytest.raises(KeyError):
        rl.particles_to_motl(parts, 1.0, {})
