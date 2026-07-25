# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""In-process subtomogram-alignment driver (M7b).

Chains the oracle-validated pieces — cone search (`angles`), euler composition, subtomo
FLCF scoring (`align`) — into one runnable alignment iteration, replacing STOPGAP's
per-rank filesystem-synchronized loop. Data stays GPU-resident; there is no MPI, no
touch-file coordination. Single-process; batch/multi-GPU is an M7a/M7d concern.

One iteration: for each particle, build the cone search grid, compose it onto the
particle's current orientation, score every candidate against the reference for its
half-set, and write the best-scoring orientation + FLCF-peak shift + score into a new
motive list (``write_splitmotl`` semantics).
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import MOTL_FIELDS
from .align import (align_subtomo_to_bank, align_subtomo_to_bank_batched,
                    best_orientation_fast, best_orientation_fast_batched,
                    build_reference_bank, build_reference_bank_stacked, prepare_subtomo)
from .angles import calculate_cone_angle_list, compose_search_eulers
from .average import accumulate_particle, apply_fom_weighting, fourier_reweight
from .fsc import fsc as fsc_curve_fn


def align_iteration(allmotl, subtomos, refs, mask, ccmask, rfilt, pfilt, bpf,
                    angincr, angiter, phi_angincr, phi_angiter, boxsize,
                    cone_search_type="complete", engine="batched", tile=128):
    """Run one alignment iteration → a new motl dict (struct-of-arrays).

    ``allmotl``  : motl dict (per-particle rows, one entry each).
    ``subtomos`` : ``{subtomo_num: volume}``.
    ``refs``     : ``{'A': volA, 'B': volB}`` (or ``{'A': vol}`` used for both).
    ``mask``/``ccmask``/``rfilt``/``pfilt``/``bpf`` : shared filters/masks (centred layout).

    ``engine`` selects the per-particle orientation scorer (M7a):
      - ``"batched"`` (default): rank the particle's grid with tiled batched rotate+filter+
        FLCF (:func:`best_orientation_fast_batched`) — ~3x faster; the winner is then
        subpixel-refined through the faithful serial path, so the result equals ``"serial"``
        to fp32 whenever the ranking picks the same winner.
      - ``"serial"``: the faithful D-11 loop (:func:`best_orientation_fast`).
    ``tile`` bounds transient GPU memory in the batched path.
    """
    n = len(allmotl["motl_idx"])
    anglist = calculate_cone_angle_list(angincr, angiter, phi_angincr, phi_angiter,
                                        cone_search_type)
    new = {f: np.array(allmotl[f], copy=True) for f in MOTL_FIELDS}
    scorer = best_orientation_fast_batched if engine == "batched" else best_orientation_fast
    if engine not in ("batched", "serial"):
        raise ValueError(f"engine must be 'batched' or 'serial', got {engine!r}")

    for i in range(n):
        phi0 = float(allmotl["phi"][i])
        psi0 = float(allmotl["psi"][i])
        the0 = float(allmotl["the"][i])
        cphi, cpsi, cthe = compose_search_eulers(anglist, phi0, psi0, the0)
        eulers = list(zip(cphi, cpsi, cthe))

        half = str(allmotl["halfset"][i])
        ref = refs.get(half, refs["A"])
        sub = subtomos[int(allmotl["subtomo_num"][i])]

        cs, cs2 = prepare_subtomo(sub, pfilt, bpf)
        kw = {"tile": tile} if engine == "batched" else {}
        euler_b, score_b, shift_b = scorer(
            cs, cs2, ref, mask, ccmask, rfilt, bpf, eulers, boxsize, **kw)

        new["phi"][i], new["psi"][i], new["the"][i] = euler_b
        new["x_shift"][i] = shift_b[0]
        new["y_shift"][i] = shift_b[1]
        new["z_shift"][i] = shift_b[2]
        new["score"][i] = score_b

    backend.free_pool()          # release per-particle rotation stacks between iterations
    return new


def average_iteration(allmotl, subtomos, mask, pfilt, rfilt, lpf_sphere,
                      cube_mask, lpf_bandpass, fthresh, symmetry="C1",
                      score_thresh=0.0):
    """Gold-standard averaging iteration → dict(ref_A, ref_B, fom, fsc).

    Chains the validated averaging pieces: per-particle accumulation into the reference
    frame (:func:`stopgap_py.subtomo.average.accumulate_particle`) split by half-set,
    Wiener reweighting, mask-corrected FSC and FOM weighting. Replaces the upstream
    parallel_average / final_average file-synchronized two-phase reduction with an
    in-process loop.
    """
    xp = backend.xp
    box = mask.shape
    sums = {h: xp.zeros(box, dtype=backend.FLOAT) for h in ("A", "B")}
    wsums = {h: xp.zeros(box, dtype=backend.FLOAT) for h in ("A", "B")}
    counts = {"A": 0, "B": 0}

    n = len(allmotl["motl_idx"])
    for i in range(n):
        if float(allmotl["score"][i]) < score_thresh:
            continue
        h = str(allmotl["halfset"][i])
        if h not in sums:
            continue
        shift = (allmotl["x_shift"][i], allmotl["y_shift"][i], allmotl["z_shift"][i])
        euler = (allmotl["phi"][i], allmotl["psi"][i], allmotl["the"][i])
        aligned, rot_wfilt = accumulate_particle(
            subtomos[int(allmotl["subtomo_num"][i])], shift, euler, pfilt, lpf_sphere, rfilt)
        sums[h] = sums[h] + aligned
        wsums[h] = wsums[h] + rot_wfilt
        counts[h] += 1

    refs = {}
    for h in ("A", "B"):
        if counts[h] == 0:
            refs[h] = xp.zeros(box, dtype=backend.FLOAT)
            continue
        ref = sums[h] / counts[h]
        wfilt = wsums[h] / counts[h]
        refs[h] = fourier_reweight(ref, wfilt, cube_mask, lpf_bandpass, fthresh)

    fsc = fsc_curve_fn(refs["A"], refs["B"], mask, symmetry)
    fom = apply_fom_weighting(refs["A"], refs["B"], fsc)
    return {"ref_A": refs["A"], "ref_B": refs["B"], "fom": fom, "fsc": fsc,
            "counts": counts}


def global_align_iteration(allmotl, subtomos, ref, mask, ccmask, rfilt, pfilt, bpf,
                           angincr, angiter, phi_angincr, phi_angiter, boxsize,
                           engine="batched", tile=256):
    """De-novo global orientation search: all particles share one angle grid, so the rotated
    reference bank is built ONCE (D-16) and every particle is scored against it. Sets the
    best orientation + score (shift left at 0 for the coarse search). Returns a new motl.

    ``engine`` selects the per-particle scorer (P-8):
      - ``"batched"`` (default): score the whole bank with tiled batched ``ifftn`` calls —
        amortizes kernel-launch latency over ``tile`` orientations (several-fold faster).
      - ``"serial"``: the faithful D-11 reference loop (:func:`align_subtomo_to_bank`), one
        orientation at a time. Kept so its parity test still runs.
    Both give the same best orientation/score (bit-exact; batching only re-lays-out the FFT
    axis). ``tile`` bounds transient GPU memory in the batched path.
    """
    anglist = calculate_cone_angle_list(angincr, angiter, phi_angincr, phi_angiter)
    cphi, cpsi, cthe = compose_search_eulers(anglist, 0.0, 0.0, 0.0)   # onto identity
    eulers = list(zip(cphi, cpsi, cthe))

    new = {f: np.array(allmotl[f], copy=True) for f in MOTL_FIELDS}
    if engine == "batched":
        stacked = build_reference_bank_stacked(ref, mask, ccmask, rfilt, bpf, eulers)
        for i in range(len(allmotl["motl_idx"])):
            cs, cs2 = prepare_subtomo(subtomos[int(allmotl["subtomo_num"][i])], pfilt, bpf)
            b, score = align_subtomo_to_bank_batched(cs, cs2, stacked, boxsize, tile=tile)
            new["phi"][i], new["psi"][i], new["the"][i] = eulers[b]
            new["score"][i] = score
        del stacked                 # release the ~9 GB bank before the caller's next stage
        backend.free_pool()         # hand pooled device memory back (avoids refine slowdown)
        return new
    if engine != "serial":
        raise ValueError(f"engine must be 'batched' or 'serial', got {engine!r}")
    bank = build_reference_bank(ref, mask, ccmask, rfilt, bpf, eulers)
    for i in range(len(allmotl["motl_idx"])):
        cs, cs2 = prepare_subtomo(subtomos[int(allmotl["subtomo_num"][i])], pfilt, bpf)
        b, score = align_subtomo_to_bank(cs, cs2, bank, boxsize)
        new["phi"][i], new["psi"][i], new["the"][i] = eulers[b]
        new["score"][i] = score
    return new
