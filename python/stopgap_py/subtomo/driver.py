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
from .average import accumulate_particle, fourier_resize, apply_fom_weighting, fourier_reweight
from .reference import corrected_fsc
from .fsc import fsc as fsc_curve_fn


def _filter(filt, motl, i):
    """Filter of row ``i``: one volume for all, ``{tomo_num: volume}``, or a function of ``(motl, i)``."""
    if callable(filt):
        return filt(motl, i)
    return filt[int(motl["tomo_num"][i])] if isinstance(filt, dict) else filt


def _by_tomogram(motl):
    """Row order that visits each tomogram once, since filters are rebuilt when the tomogram changes."""
    return np.argsort(np.asarray(motl["tomo_num"]), kind="stable")


def align_iteration(allmotl, subtomos, refs, mask, ccmask, rfilt, pfilt, bpf,
                    angincr, angiter, phi_angincr, phi_angiter, boxsize,
                    cone_search_type="complete", engine="batched", tile=128):
    """Run one alignment iteration → a new motl dict (struct-of-arrays).

    ``allmotl``  : motl dict (per-particle rows, one entry each).
    ``subtomos`` : ``{subtomo_num: volume}``.
    ``refs``     : ``{'A': volA, 'B': volB}`` (or ``{'A': vol}`` used for both).
    ``mask``/``ccmask`` : shared masks. ``bpf``/``rfilt``/``pfilt`` : filters, ifftshifted; the last two
    may be one volume, ``{tomo_num: volume}`` or a function of ``(motl, row)``
    (:class:`stopgap_py.subtomo.filters.WedgeFilters`).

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

    for i in _by_tomogram(allmotl):
        phi0 = float(allmotl["phi"][i])
        psi0 = float(allmotl["psi"][i])
        the0 = float(allmotl["the"][i])
        cphi, cpsi, cthe = compose_search_eulers(anglist, phi0, psi0, the0)
        eulers = list(zip(cphi, cpsi, cthe))

        half = str(allmotl["halfset"][i])
        ref = refs.get(half, refs["A"])
        sub = subtomos[int(allmotl["subtomo_num"][i])]

        cs, cs2 = prepare_subtomo(sub, _filter(pfilt, allmotl, i), bpf)
        kw = {"tile": tile} if engine == "batched" else {}
        euler_b, score_b, shift_b = scorer(
            cs, cs2, ref, mask, ccmask, _filter(rfilt, allmotl, i), bpf, eulers, boxsize, **kw)

        new["phi"][i], new["psi"][i], new["the"][i] = euler_b
        new["x_shift"][i] = shift_b[0]
        new["y_shift"][i] = shift_b[1]
        new["z_shift"][i] = shift_b[2]
        new["score"][i] = score_b

    backend.free_pool()          # release per-particle rotation stacks between iterations
    return new


def average_iteration(allmotl, subtomos, mask, pfilt, rfilt, lpf_sphere,
                      cube_mask, lpf_bandpass, fthresh, symmetry="C1",
                      score_thresh=0.0, supersample=1):
    """Gold-standard averaging iteration → dict(ref_A, ref_B, fom, fsc, corr_fsc, counts).

    Chains the validated averaging pieces: per-particle accumulation into the reference
    frame (:func:`stopgap_py.subtomo.average.accumulate_particle`) split by half-set,
    Wiener reweighting, mask-corrected FSC and FOM weighting. Replaces the upstream
    parallel_average / final_average file-synchronized two-phase reduction with an
    in-process loop.

    ``pfilt`` and the weight ``rfilt`` (centred) are one volume for every particle, ``{tomo_num: volume}``,
    or a function of ``(motl, row)`` when tomograms differ in tilt range, defocus or exposure.
    ``ref_A``/``ref_B``/``fom`` come back **unsymmetrised**, as STOPGAP writes them: ``symmetry`` is used
    for the FSC only. Symmetrise them before aligning to them or comparing them with a symmetric map.
    ``supersample`` (STOPGAP's ``avg_ss``) sums on a finer grid and Fourier-crops the sum.
    """
    xp = backend.xp
    box = mask.shape
    fine = tuple(int(round(b * supersample)) for b in box)
    sums = {h: xp.zeros(fine, dtype=backend.FLOAT) for h in ("A", "B")}
    wsums = {h: xp.zeros(box, dtype=backend.FLOAT) for h in ("A", "B")}
    counts = {"A": 0, "B": 0}

    n = len(allmotl["motl_idx"])
    for i in _by_tomogram(allmotl):
        if float(allmotl["score"][i]) < score_thresh:
            continue
        h = str(allmotl["halfset"][i])
        if h not in sums:
            continue
        shift = (allmotl["x_shift"][i], allmotl["y_shift"][i], allmotl["z_shift"][i])
        euler = (allmotl["phi"][i], allmotl["psi"][i], allmotl["the"][i])
        aligned, rot_wfilt = accumulate_particle(
            subtomos[int(allmotl["subtomo_num"][i])], shift, euler, _filter(pfilt, allmotl, i), lpf_sphere,
            _filter(rfilt, allmotl, i), supersample)
        sums[h] = sums[h] + aligned
        wsums[h] = wsums[h] + rot_wfilt
        counts[h] += 1

    refs = {}
    for h in ("A", "B"):
        if counts[h] == 0:
            refs[h] = xp.zeros(box, dtype=backend.FLOAT)
            continue
        ref = fourier_resize(sums[h] / counts[h], box[0])
        wfilt = wsums[h] / counts[h]
        refs[h] = fourier_reweight(ref, wfilt, cube_mask, lpf_bandpass, fthresh)

    fsc = fsc_curve_fn(refs["A"], refs["B"], mask, symmetry)
    corr = corrected_fsc(refs["A"], refs["B"], mask, symmetry)       # final_average.m weights by this one
    fom = apply_fom_weighting(refs["A"], refs["B"], corr)
    return {"ref_A": refs["A"], "ref_B": refs["B"], "fom": fom, "fsc": fsc, "corr_fsc": corr,
            "counts": counts}


def align_iteration_multi(allmotl, subtomos, class_refs, mask, ccmask, rfilt, pfilt, bpf,
                          angincr, angiter, phi_angincr, phi_angiter, boxsize,
                          reassign=True, cone_search_type="complete", engine="batched", tile=128):
    """Multi-reference / multi-class alignment iteration → a new motl.

    ``class_refs`` = ``{class_id: {'A': volA, 'B': volB}}``. With ``reassign=True``
    (**multiref**) each particle is aligned to *every* class reference for its half-set and
    assigned to the highest-scoring class; with ``reassign=False`` (**multiclass**) it is
    aligned only to its current class. Sets orientation, FLCF-peak shift, score, and (multiref)
    the class. The per-particle scorer + subtomo prep are exactly the singleref path's, so a
    single-class ``class_refs`` reproduces :func:`align_iteration`.
    """
    n = len(allmotl["motl_idx"])
    anglist = calculate_cone_angle_list(angincr, angiter, phi_angincr, phi_angiter,
                                        cone_search_type)
    new = {f: np.array(allmotl[f], copy=True) for f in MOTL_FIELDS}
    scorer = best_orientation_fast_batched if engine == "batched" else best_orientation_fast
    if engine not in ("batched", "serial"):
        raise ValueError(f"engine must be 'batched' or 'serial', got {engine!r}")
    all_classes = sorted(class_refs)
    kw = {"tile": tile} if engine == "batched" else {}

    for i in _by_tomogram(allmotl):
        phi0 = float(allmotl["phi"][i]); psi0 = float(allmotl["psi"][i])
        the0 = float(allmotl["the"][i])
        cphi, cpsi, cthe = compose_search_eulers(anglist, phi0, psi0, the0)
        eulers = list(zip(cphi, cpsi, cthe))
        half = str(allmotl["halfset"][i])
        cur = int(allmotl["class"][i])
        cand = all_classes if reassign else [cur if cur in class_refs else all_classes[0]]
        cs, cs2 = prepare_subtomo(subtomos[int(allmotl["subtomo_num"][i])], _filter(pfilt, allmotl, i), bpf)
        weight = _filter(rfilt, allmotl, i)

        best = None                                   # (score, class, euler, shift)
        for c in cand:
            ref = class_refs[c].get(half, class_refs[c]["A"])
            eb, sb, shb = scorer(cs, cs2, ref, mask, ccmask, weight, bpf, eulers, boxsize, **kw)
            if best is None or sb > best[0]:
                best = (sb, c, eb, shb)
        new["score"][i], new["class"][i] = best[0], best[1]
        new["phi"][i], new["psi"][i], new["the"][i] = best[2]
        new["x_shift"][i], new["y_shift"][i], new["z_shift"][i] = best[3]

    backend.free_pool()
    return new


def average_iteration_multi(allmotl, subtomos, mask, pfilt, rfilt, lpf_sphere, cube_mask,
                            lpf_bandpass, fthresh, symmetry="C1", score_thresh=0.0, supersample=1):
    """Per-class gold-standard averaging → ``{class_id: dict(ref_A, ref_B, fom, fsc, counts)}``.

    Each class's particles are averaged with the validated single-class
    :func:`average_iteration`; classes do not interact.
    """
    n = len(allmotl["motl_idx"])
    out = {}
    for c in sorted({int(v) for v in allmotl["class"]}):
        idx = [i for i in range(n) if int(allmotl["class"][i]) == c]
        sub = {f: np.asarray(allmotl[f])[idx] for f in MOTL_FIELDS}
        out[c] = average_iteration(sub, subtomos, mask, pfilt, rfilt, lpf_sphere,
                                   cube_mask, lpf_bandpass, fthresh, symmetry, score_thresh, supersample)
    return out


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
