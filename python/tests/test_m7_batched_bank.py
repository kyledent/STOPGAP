# SPDX-License-Identifier: GPL-3.0-or-later
"""P-8 parity: the batched reference-bank scorer must equal the serial (faithful) one.

The serial ``align_subtomo_to_bank`` scores one orientation per loop with three tiny
``ifftn`` calls; ``align_subtomo_to_bank_batched`` scores the bank with tiled batched
``ifftn`` calls. Batching only re-lays-out the (independent) FFT axis, so the result is
bit-exact — asserted here across tile sizes, and end-to-end through the global-align
driver (``engine='batched'`` vs ``engine='serial'``). Runs on whichever backend is active
(numpy or cupy)."""
import numpy as np

from stopgap_py import backend
from stopgap_py.geom.rotate import rotate_many, rotate_stack
from stopgap_py.io.motl import empty_motl
from stopgap_py.score.flcf import normalize_under_mask, normalize_under_mask_stack
from stopgap_py.subtomo import driver
from stopgap_py.subtomo.align import (align_subtomo_to_bank,
                                      align_subtomo_to_bank_batched,
                                      best_orientation_fast,
                                      best_orientation_fast_batched,
                                      build_reference_bank,
                                      build_reference_bank_stacked, prepare_subtomo,
                                      stack_reference_bank)
from stopgap_py.subtomo.angles import (calculate_cone_angle_list,
                                       compose_search_eulers)


def _grid(box, angincr, angiter):
    al = calculate_cone_angle_list(angincr, angiter, angincr, angiter)
    cphi, cpsi, cthe = compose_search_eulers(al, 0.0, 0.0, 0.0)
    return list(zip(cphi, cpsi, cthe))


def _fixture(box=24, seed=3):
    xp = backend.xp
    rng = np.random.RandomState(seed)
    ref = xp.asarray(rng.standard_normal((box,) * 3), dtype=backend.FLOAT)
    mask = xp.asarray(rng.standard_normal((box,) * 3) > -0.3, dtype=backend.FLOAT)
    ccmask = xp.asarray(rng.standard_normal((box,) * 3) > 0.0, dtype=backend.FLOAT)
    ones = xp.ones((box,) * 3, dtype=backend.FLOAT)
    sub = xp.asarray(rng.standard_normal((box,) * 3), dtype=backend.FLOAT)
    return ref, mask, ccmask, ones, sub


def test_batched_scorer_matches_serial_bitexact():
    box = 24
    ref, mask, ccmask, ones, sub = _fixture(box)
    eulers = _grid(box, 30, 4)
    bank = build_reference_bank(ref, mask, ccmask, ones, ones, eulers)
    stacked = stack_reference_bank(bank)
    cs, cs2 = prepare_subtomo(sub, ones, ones)

    i0, s0 = align_subtomo_to_bank(cs, cs2, bank, box)
    # tiles smaller than, equal to, and larger than the bank
    for tile in (7, len(bank), len(bank) + 100):
        i1, s1 = align_subtomo_to_bank_batched(cs, cs2, stacked, box, tile=tile)
        assert i1 == i0, f"idx mismatch at tile={tile}"
        assert s1 == s0, f"score mismatch at tile={tile}: {s1} vs {s0}"


def test_build_stacked_equivalent_to_stack_of_bank():
    box = 20
    ref, mask, ccmask, ones, _ = _fixture(box)
    eulers = _grid(box, 40, 3)
    a = stack_reference_bank(build_reference_bank(ref, mask, ccmask, ones, ones, eulers))
    b = build_reference_bank_stacked(ref, mask, ccmask, ones, ones, eulers)
    for xa, xb in zip(a, b):
        assert np.array_equal(backend.to_numpy(xa), backend.to_numpy(xb))


def test_global_align_driver_batched_equals_serial():
    box = 22
    ref, mask, ccmask, ones, _ = _fixture(box)
    xp = backend.xp
    rng = np.random.RandomState(9)
    subs = {i + 1: xp.asarray(rng.standard_normal((box,) * 3), dtype=backend.FLOAT)
            for i in range(4)}
    motl = empty_motl(4)
    for i in range(4):
        motl["motl_idx"][i] = i + 1
        motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A"
    kw = dict(angincr=30, angiter=4, phi_angincr=30, phi_angiter=4, boxsize=box)
    serial = driver.global_align_iteration(motl, subs, ref, mask, ccmask, ones, ones, ones,
                                           engine="serial", **kw)
    batched = driver.global_align_iteration(motl, subs, ref, mask, ccmask, ones, ones, ones,
                                            engine="batched", tile=32, **kw)
    for f in ("phi", "psi", "the", "score"):
        assert np.array_equal(serial[f], batched[f]), f"{f} differs"


# --- M7a: batched local-refine scorer -------------------------------------------------

def _refine_grid(seed_euler=(10.0, 20.0, 30.0)):
    al = calculate_cone_angle_list(20, 2, 20, 2)
    cphi, cpsi, cthe = compose_search_eulers(al, *seed_euler)
    return list(zip(cphi, cpsi, cthe))


def test_rotate_stack_bitexact_vs_rotate_many():
    xp = backend.xp
    box = 20
    vol = xp.asarray(np.random.RandomState(4).standard_normal((box,) * 3), dtype=backend.FLOAT)
    eulers = _refine_grid()
    st = rotate_stack(vol, eulers)
    for i, e in enumerate(eulers):
        r = rotate_many([vol], e)[0]
        assert np.array_equal(backend.to_numpy(st[i]), backend.to_numpy(r)), f"euler {i}"


def test_normalize_stack_matches_serial():
    xp = backend.xp
    box = 18
    rng = np.random.RandomState(5)
    R = xp.asarray(rng.standard_normal((6, box, box, box)), dtype=backend.FLOAT)
    M = xp.asarray(rng.standard_normal((6, box, box, box)) > -0.2, dtype=backend.FLOAT)
    NS = normalize_under_mask_stack(R, M)
    for i in range(6):
        n, _ = normalize_under_mask(R[i], M[i])
        assert float(xp.abs(NS[i] - n).max()) < 1e-5, f"slice {i}"


def test_best_orientation_batched_matches_serial():
    ref, mask, ccmask, ones, sub = _fixture(box=24, seed=6)
    cs, cs2 = prepare_subtomo(sub, ones, ones)
    eulers = _refine_grid()
    e_s, sc_s, sh_s = best_orientation_fast(cs, cs2, ref, mask, ccmask, ones, ones, eulers, 24)
    e_b, sc_b, sh_b = best_orientation_fast_batched(cs, cs2, ref, mask, ccmask, ones, ones,
                                                    eulers, 24, tile=32)
    assert e_b == e_s, "winner orientation differs"          # same ranking winner (fp32)
    assert sc_b == sc_s                                       # winner refined by the same serial fn
    assert np.array_equal(backend.to_numpy(sh_b), backend.to_numpy(sh_s))


def test_align_iteration_batched_equals_serial():
    box = 22
    ref, mask, ccmask, ones, _ = _fixture(box)
    xp = backend.xp
    rng = np.random.RandomState(11)
    subs = {i + 1: xp.asarray(rng.standard_normal((box,) * 3), dtype=backend.FLOAT)
            for i in range(4)}
    motl = empty_motl(4)
    for i in range(4):
        motl["motl_idx"][i] = i + 1
        motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A"
        motl["phi"][i], motl["psi"][i], motl["the"][i] = 10.0, 20.0, 30.0
    kw = dict(angincr=20, angiter=2, phi_angincr=20, phi_angiter=2, boxsize=box)
    serial = driver.align_iteration(motl, subs, {"A": ref}, mask, ccmask, ones, ones, ones,
                                    engine="serial", **kw)
    batched = driver.align_iteration(motl, subs, {"A": ref}, mask, ccmask, ones, ones, ones,
                                     engine="batched", tile=32, **kw)
    for f in ("phi", "psi", "the", "x_shift", "y_shift", "z_shift", "score"):
        assert np.array_equal(serial[f], batched[f]), f"{f} differs"
