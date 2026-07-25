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
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo import driver
from stopgap_py.subtomo.align import (align_subtomo_to_bank,
                                      align_subtomo_to_bank_batched,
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
