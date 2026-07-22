# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b integration test: peak extraction (score/orientation maps -> motl)."""
import numpy as np

from stopgap_py.extract.extract_particles import extract_particles


def _maps(box=32):
    smap = np.zeros((box, box, box), dtype=np.float32)
    omap = np.zeros((box, box, box), dtype=np.int16)
    # three well-separated peaks (0-based coords), distinct scores + orientation indices
    peaks = [((6, 6, 6), 0.9, 1), ((20, 8, 24), 0.7, 3), ((25, 25, 10), 0.5, 2)]
    for (c, sc, o) in peaks:
        smap[c] = sc
        omap[c] = o
    return smap, omap, peaks


ANGLIST = np.array([[0, 30, 60, 90], [0, 0, 45, 0], [0, 15, 30, 90]], dtype=float)  # (3,4)


def test_extracts_peaks_with_positions_and_orientations():
    smap, omap, peaks = _maps()
    motl = extract_particles(smap, omap, ANGLIST, threshold=0.3, d_cut=5)
    assert len(motl["motl_idx"]) == 3
    # highest score first (descending)
    assert motl["score"][0] == pytest_approx(0.9)
    # positions are 1-based voxel coords of the peaks (in score order)
    got = set((int(motl["orig_x"][k]), int(motl["orig_y"][k]), int(motl["orig_z"][k]))
              for k in range(3))
    exp = set((c[0] + 1, c[1] + 1, c[2] + 1) for (c, _, _) in peaks)
    assert got == exp
    # orientation decoded from omap via anglist (peak 0: omap=1 -> anglist[:,0]=(0,0,0))
    assert (motl["phi"][0], motl["psi"][0], motl["the"][0]) == (0.0, 0.0, 0.0)


def test_nms_suppresses_close_lower_peak():
    smap = np.zeros((32, 32, 32), dtype=np.float32)
    omap = np.zeros((32, 32, 32), dtype=np.int16)
    smap[16, 16, 16] = 0.9; omap[16, 16, 16] = 1
    smap[18, 16, 16] = 0.6; omap[18, 16, 16] = 1     # 2 voxels away (< d_cut=5) -> suppressed
    motl = extract_particles(smap, omap, ANGLIST, threshold=0.3, d_cut=5)
    assert len(motl["motl_idx"]) == 1
    assert (int(motl["orig_x"][0]), int(motl["orig_y"][0]), int(motl["orig_z"][0])) == (17, 17, 17)


def test_threshold_and_particle_cap():
    smap, omap, _ = _maps()
    assert len(extract_particles(smap, omap, ANGLIST, threshold=0.6, d_cut=5)["motl_idx"]) == 2
    assert len(extract_particles(smap, omap, ANGLIST, threshold=0.3, d_cut=5,
                                 n_particles=1)["motl_idx"]) == 1


def pytest_approx(v):
    import pytest
    return pytest.approx(v, abs=1e-5)
