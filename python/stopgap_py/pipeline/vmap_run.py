# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level variance-map runner (M7b) — accumulate a phase-variance map from disk.

For each incomplete job: load the motl, reference and subtomograms, accumulate each particle's
amplitude-weighted phase-variance contribution against the reference (``vmap/vmap.py``),
Wiener-reweight the sum and write the variance map. Resumable via ``completed_vmap``.
"""
from __future__ import annotations

from .. import backend
from ..geom.symmetry import symmetrize_volume
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl
from ..io.params import JobLedger
from ..vmap.vmap import accumulate_vmap_particle, fourier_reweight_vmap
from .subtomo_run import _default_filters

VMAP_BLOCK = "stopgap_vmap_parameters"
STAGES = ["completed_vmap"]


def run_vmap(param_path, paths, filters=None, block=VMAP_BLOCK):
    """Run all incomplete vmap jobs. ``paths(row)`` → ``{motl_in, ref, mask, subtomo(num), vmap_out}``."""
    xp = backend.xp
    led = JobLedger(str(param_path), block, stages=STAGES)
    ran = 0
    while True:
        idx = led.next_job()
        if idx is None:
            break
        row = led.rows[idx]
        pth = paths(row)
        motl = read_motl(pth["motl_in"])
        # averages are written unsymmetrised; vmap_load_references.m symmetrises on load
        ref_ft = xp.fft.fftn(symmetrize_volume(read_mrc(pth["ref"], xp_out=True), str(row.get("symmetry", "C1"))))
        mask = read_mrc(pth["mask"], xp_out=True)
        box = int(mask.shape[0])
        subtomos = {int(sn): read_mrc(pth["subtomo"](int(sn)), xp_out=True)
                    for sn in motl["subtomo_num"]}
        filt = dict(_default_filters(box), **(filters or {}))

        acc = xp.zeros((box, box, box), dtype=backend.FLOAT)
        wei = xp.zeros((box, box, box), dtype=backend.FLOAT)
        n = len(motl["motl_idx"])
        for i in range(n):
            shift = (motl["x_shift"][i], motl["y_shift"][i], motl["z_shift"][i])
            euler = (motl["phi"][i], motl["psi"][i], motl["the"][i])
            vt, wt = accumulate_vmap_particle(
                subtomos[int(motl["subtomo_num"][i])], ref_ft, shift, euler,
                filt["pfilt"], filt["rfilt"], filt["bpf"], mask)
            acc = acc + vt
            wei = wei + wt
        vmap = fourier_reweight_vmap(acc / max(n, 1), wei / max(n, 1),
                                     filt["cube_mask"], filt["lpf_sphere"],
                                     float(row.get("fthresh", 100.0)))
        write_mrc(pth["vmap_out"], vmap)
        led.complete(idx, "completed_vmap")
        ran += 1
    return ran
