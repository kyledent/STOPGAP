# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level subtomogram-averaging runner (M7b) — ties the resumable job ledger, MRC/motl
I/O and the in-process drivers into a runnable-from-disk subprogram.

For each incomplete job in the STAR param file: load the motl, references, mask and
subtomograms from disk, run an alignment iteration then an averaging iteration, write the
updated motl + reconstructed references, and mark the job complete (so an interrupted run
resumes). Replaces STOPGAP's MPI + touch-file orchestration with a single-process loop.
"""
from __future__ import annotations

from .. import backend
from ..filters.edge import cube_mask
from ..geom.symmetry import symmetrize_volume
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl, write_motl
from ..io.params import JobLedger
from ..subtomo.driver import (align_iteration, align_iteration_multi, average_iteration,
                              average_iteration_multi)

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


def _load_reference(path, symmetry):
    """Read a half map and apply the point group, as ``load_subtomo_references.m`` does: averages are
    written unsymmetrised, so every reader has to symmetrise them."""
    return symmetrize_volume(read_mrc(path, xp_out=True), symmetry)


def run_subtomo(param_path, paths, filters=None, block=SUBTOMO_BLOCK):
    """Run all incomplete subtomo jobs from ``param_path``, resuming as needed.

    ``paths(row)`` returns a dict of file paths for a job row:
    ``motl_in, motl_out, ref_a, ref_b, mask, ccmask, subtomo(num)->path,
    ref_out_a, ref_out_b, fom_out``. ``filters`` overrides the defaults. Returns the number
    of jobs run this call.
    """
    led = JobLedger(str(param_path), block, stages=STAGES)
    ran = 0
    while True:
        idx = led.next_job()
        if idx is None:
            break
        row = led.rows[idx]
        pth = paths(row)

        motl = read_motl(pth["motl_in"])
        mask = read_mrc(pth["mask"], xp_out=True)
        ccmask = read_mrc(pth["ccmask"], xp_out=True)
        box = int(mask.shape[0])
        subtomos = {int(sn): read_mrc(pth["subtomo"](int(sn)), xp_out=True)
                    for sn in motl["subtomo_num"]}
        filt = dict(_default_filters(box), **(filters or {}))
        do_align, subtype = parse_mode(row.get("subtomo_mode", "ali_singleref"))
        ang = (int(row.get("angincr", 15)), int(row.get("angiter", 1)),
               int(row.get("phi_angincr", 15)), int(row.get("phi_angiter", 1)))
        fthresh = float(row.get("fthresh", 100.0))
        symmetry = str(row.get("symmetry", "C1"))

        if subtype == "singleref":
            ref_a = _load_reference(pth["ref_a"], symmetry)
            ref_b = _load_reference(pth.get("ref_b", pth["ref_a"]), symmetry)
            new_motl = align_iteration(
                motl, subtomos, {"A": ref_a, "B": ref_b}, mask, ccmask,
                filt["rfilt"], filt["pfilt"], filt["bpf"], *ang, box) if do_align else motl
            write_motl(pth["motl_out"], new_motl)
            led.complete(idx, "completed_ali")
            avg = average_iteration(
                new_motl, subtomos, mask, filt["pfilt"], filt["rfilt"], filt["lpf_sphere"],
                filt["cube_mask"], filt["bpf"], fthresh, symmetry=symmetry)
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
            class_refs = {c: {h: _load_reference(pth["class_ref_in"](c, h), symmetry) for h in "AB"}
                          for c in classes}
            new_motl = align_iteration_multi(
                motl, subtomos, class_refs, mask, ccmask, filt["rfilt"], filt["pfilt"],
                filt["bpf"], *ang, box, reassign=(subtype == "multiref")) if do_align else motl
            write_motl(pth["motl_out"], new_motl)
            led.complete(idx, "completed_ali")
            avgs = average_iteration_multi(
                new_motl, subtomos, mask, filt["pfilt"], filt["rfilt"], filt["lpf_sphere"],
                filt["cube_mask"], filt["bpf"], fthresh, symmetry=symmetry)
            for c, a in avgs.items():
                write_mrc(pth["class_ref_out"](c, "A"), a["ref_A"])
                write_mrc(pth["class_ref_out"](c, "B"), a["ref_B"])
                write_mrc(pth["class_fom_out"](c), a["fom"])
        led.complete(idx, "completed_avg")
        ran += 1
    return ran
