# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level subtomogram-averaging runner (M7b) — ties the resumable job ledger, MRC/motl
I/O and the in-process drivers into a runnable-from-disk subprogram.

For each incomplete job in the STAR param file: load the motl, references, mask and
subtomograms from disk, run an alignment iteration then an averaging iteration, write the
updated motl + reconstructed references, and mark the job complete (so an interrupted run
resumes). The band-pass comes from the parameter row, and the missing-wedge, exposure and CTF
filters from its wedge list (:mod:`stopgap_py.subtomo.filters`). Replaces STOPGAP's MPI + touch-file
orchestration with a single-process loop.
"""
from __future__ import annotations

import sys

import numpy as np

from .. import backend
from ..filters.edge import cube_mask
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl, write_motl
from ..io.params import JobLedger
from ..subtomo.driver import (align_iteration, align_iteration_multi, average_iteration,
                              average_iteration_multi)
from ..io.wedgelist import read_wedgelist
from ..subtomo.filters import WedgeFilters, alignment_bandpass, averaging_lowpass
from ..subtomo.reference import LaplacianView, prepare_references, split_single_halfset

SUBTOMO_BLOCK = "stopgap_subtomo_parameters"
STAGES = ["completed_ali", "completed_avg"]


def parse_mode(mode):
    """``[ali|avg]_[singleref|multiref|multiclass]`` → ``(do_align, subtype)``."""
    parts = str(mode).split("_", 1)
    typ = parts[0] if parts else "ali"
    subtype = parts[1] if len(parts) > 1 else "singleref"
    return typ == "ali", subtype


def _default_filters(box):
    """Simple filters when a job doesn't supply them (ones, and STOPGAP's edge taper)."""
    xp = backend.xp
    ones = xp.ones((box, box, box), dtype=backend.FLOAT)
    return {"pfilt": ones, "rfilt": ones, "bpf": ones, "lpf_sphere": ones,
            "cube_mask": cube_mask(box, 3)}


def _flag(row, name, default=0):
    v = row.get(name, default)
    return bool(int(float(default if v in ("", "none", None) else v)))


# STOPGAP parameters that change the result and are not ported → the values that leave them off
_NOT_PORTED = {
    "search_mode": ("hc",), "search_type": ("cone",), "scoring_fcn": ("flcf",), "rot_mode": ("linear",),
    "temperature": (0,), "subset": (100,), "score_weight": (0, 1),
    "ali_reffilter_name": (), "ali_particlefilter_name": (), "avg_reffilter_name": (),
    "avg_particlefilter_name": (),
}


def check_supported(row):
    """Stop on a parameter that this port would otherwise ignore."""
    bad = []
    for name, off in _NOT_PORTED.items():
        v = row.get(name)
        if v in (None, "", "none"):
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            pass
        if v not in off:
            bad.append(f"{name} = {row[name]}")
    if bad:
        raise ValueError("not supported by this port: " + ", ".join(bad))


def run_subtomo(param_path, paths, filters=None, block=SUBTOMO_BLOCK):
    """Run all incomplete subtomo jobs from ``param_path``, resuming as needed.

    ``paths(row)`` returns a dict of file paths for a job row:
    ``motl_in, motl_out, ref_a, ref_b, mask, ccmask, subtomo(num)->path,
    ref_out_a, ref_out_b, fom_out`` and, to account for the missing wedge, ``wedgelist``.
    ``filters`` overrides what the row and the wedge list give: ``rfilt``/``pfilt``/``bpf``
    (ifftshifted) for alignment; ``avg_rfilt``/``avg_pfilt`` (centred), ``lpf_sphere``, ``lpf`` and
    ``cube_mask`` for averaging. Returns the number of jobs run this call.
    """
    xp = backend.xp
    led = JobLedger(str(param_path), block, stages=STAGES)
    ran = 0
    while True:
        idx = led.next_job()
        if idx is None:
            break
        row = led.rows[idx]
        check_supported(row)
        pth = paths(row)

        motl = read_motl(pth["motl_in"])
        mask = read_mrc(pth["mask"], xp_out=True)
        ccmask = read_mrc(pth["ccmask"], xp_out=True)
        box = int(mask.shape[0])
        subtomos = {int(sn): read_mrc(pth["subtomo"](int(sn)), xp_out=True)
                    for sn in motl["subtomo_num"]}
        lpf_sphere, lpf = averaging_lowpass(box)
        filt = dict(_default_filters(box), bpf=alignment_bandpass(row, box), lpf_sphere=lpf_sphere, lpf=lpf)
        wedges = None
        if pth.get("wedgelist"):
            wedges = WedgeFilters(read_wedgelist(pth["wedgelist"]), box, binning=float(row.get("binning", 1)),
                                  calc_exp=_flag(row, "calc_exp", 1), calc_ctf=_flag(row, "calc_ctf", 1),
                                  cos_weight=float(row.get("cos_weight", 0) or 0))
            ali = wedges.bind(motl)
            filt.update(rfilt=ali.reference, pfilt=ali.particle)
        else:
            print("stopgap subtomo: no wedge list, so the missing wedge is not accounted for", file=sys.stderr)
        filt.update(filters or {})

        def average_filters(m):
            """Positional filter arguments of the averaging step for the motivelist it averages."""
            avg = wedges.bind(m, centred=True) if wedges else None
            return (filt.get("avg_pfilt", avg.particle if avg else xp.fft.fftshift(filt["pfilt"])),
                    filt.get("avg_rfilt", avg.reference if avg else xp.fft.fftshift(filt["rfilt"])),
                    filt["lpf_sphere"], filt["cube_mask"], filt["lpf"])

        search = {"cone_search_type": str(row["cone_search_type"])} if row.get("cone_search_type") in ("coarse", "complete") else {}
        supersample = int(float(row.get("avg_ss", 1) or 1))
        do_align, subtype = parse_mode(row.get("subtomo_mode", "ali_singleref"))
        ang = (int(row.get("angincr", 15)), int(row.get("angiter", 1)),
               int(row.get("phi_angincr", 15)), int(row.get("phi_angiter", 1)))
        fthresh = float(row.get("fthresh", 500.0))
        symmetry = str(row.get("symmetry", "C1"))
        score_thresh = float(row.get("score_thresh", 0.0))
        # one half-set label throughout: align to the mean reference, split at random for averaging
        single = len(set(np.asarray(motl["halfset"], dtype=str))) == 1
        laplacian = _flag(row, "apply_laplacian")
        ali_subtomos = LaplacianView(subtomos) if laplacian else subtomos

        def load(path_a, path_b):
            return prepare_references(read_mrc(path_a, xp_out=True), read_mrc(path_b, xp_out=True), mask, symmetry,
                                      ignore_halfsets=single or _flag(row, "ignore_halfsets"), laplacian=laplacian)

        def halves(m):
            return split_single_halfset(m, seed=int(row.get("iteration", 0))) if single else m

        if subtype == "singleref":
            new_motl = align_iteration(
                motl, ali_subtomos, load(pth["ref_a"], pth.get("ref_b", pth["ref_a"])), mask, ccmask,
                filt["rfilt"], filt["pfilt"], filt["bpf"], *ang, box, **search) if do_align else motl
            write_motl(pth["motl_out"], new_motl)
            led.complete(idx, "completed_ali")
            avg = average_iteration(
                halves(new_motl), subtomos, mask, *average_filters(new_motl), fthresh, symmetry=symmetry,
                score_thresh=score_thresh, supersample=supersample)
            write_mrc(pth["ref_out_a"], avg["ref_A"])
            write_mrc(pth["ref_out_b"], avg["ref_B"])
            write_mrc(pth["fom_out"], avg["fom"])
        else:  # multiref / multiclass — per-class references
            import os
            # classes come from the reference files present on disk (multiref starts all particles
            # in one class) unioned with any classes already in the motl (multiclass)
            classes = {int(c) for c in motl["class"]}
            c = 1
            while os.path.exists(pth["class_ref_in"](c, "A")):
                classes.add(c); c += 1
            classes = sorted(classes)
            class_refs = {c: load(pth["class_ref_in"](c, "A"), pth["class_ref_in"](c, "B")) for c in classes}
            new_motl = align_iteration_multi(
                motl, ali_subtomos, class_refs, mask, ccmask, filt["rfilt"], filt["pfilt"],
                filt["bpf"], *ang, box, reassign=(subtype == "multiref"), **search) if do_align else motl
            write_motl(pth["motl_out"], new_motl)
            led.complete(idx, "completed_ali")
            avgs = average_iteration_multi(
                halves(new_motl), subtomos, mask, *average_filters(new_motl), fthresh, symmetry=symmetry,
                score_thresh=score_thresh, supersample=supersample)
            for c, a in avgs.items():
                write_mrc(pth["class_ref_out"](c, "A"), a["ref_A"])
                write_mrc(pth["class_ref_out"](c, "B"), a["ref_B"])
                write_mrc(pth["class_fom_out"](c), a["fom"])
        led.complete(idx, "completed_avg")
        ran += 1
    return ran
