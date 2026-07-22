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
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl, write_motl
from ..io.params import JobLedger
from ..subtomo.driver import align_iteration, average_iteration

SUBTOMO_BLOCK = "stopgap_subtomo_parameters"
STAGES = ["completed_ali", "completed_avg"]


def _default_filters(box):
    """Simple filters when a job doesn't supply them (ones / sphere / taper)."""
    xp = backend.xp
    ones = xp.ones((box, box, box), dtype=backend.FLOAT)
    ax = xp.arange(box, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    d = xp.sqrt((x - box // 2) ** 2 + (y - box // 2) ** 2 + (z - box // 2) ** 2)
    cube = (0.5 * (1 + xp.cos(3.14159265 * xp.clip(d / (box // 2), 0, 1)))).astype(backend.FLOAT)
    return {"pfilt": ones, "rfilt": ones, "bpf": ones, "lpf_sphere": ones, "cube_mask": cube}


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
        ref_a = read_mrc(pth["ref_a"], xp_out=True)
        ref_b = read_mrc(pth.get("ref_b", pth["ref_a"]), xp_out=True)
        mask = read_mrc(pth["mask"], xp_out=True)
        ccmask = read_mrc(pth["ccmask"], xp_out=True)
        box = int(mask.shape[0])
        subtomos = {int(sn): read_mrc(pth["subtomo"](int(sn)), xp_out=True)
                    for sn in motl["subtomo_num"]}
        filt = dict(_default_filters(box), **(filters or {}))

        new_motl = align_iteration(
            motl, subtomos, {"A": ref_a, "B": ref_b}, mask, ccmask,
            filt["rfilt"], filt["pfilt"], filt["bpf"],
            int(row.get("angincr", 15)), int(row.get("angiter", 1)),
            int(row.get("phi_angincr", 15)), int(row.get("phi_angiter", 1)), box)
        write_motl(pth["motl_out"], new_motl)
        led.complete(idx, "completed_ali")

        avg = average_iteration(
            new_motl, subtomos, mask, filt["pfilt"], filt["rfilt"], filt["lpf_sphere"],
            filt["cube_mask"], filt["bpf"], float(row.get("fthresh", 100.0)),
            symmetry=str(row.get("symmetry", "C1")))
        write_mrc(pth["ref_out_a"], avg["ref_A"])
        write_mrc(pth["ref_out_b"], avg["ref_B"])
        write_mrc(pth["fom_out"], avg["fom"])
        led.complete(idx, "completed_avg")
        ran += 1
    return ran
