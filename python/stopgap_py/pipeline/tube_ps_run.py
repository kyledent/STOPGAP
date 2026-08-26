# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level tube / helical power-spectrum runner (M7b) — accumulate the layer-line spectrum.

For each incomplete job: load the motl, mask and subtomograms, accumulate each particle's
polar-unwrapped 2D-FFT amplitude (``tube_ps/tube_ps.py``), and write the summed power spectrum
(band-pass-filtered, plus the unfiltered spectrum). Resumable via ``completed_tps``.
"""
from __future__ import annotations

from .. import backend
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl
from ..io.params import JobLedger
from ..tube_ps.tube_ps import accumulate_tps_particle

TPS_BLOCK = "stopgap_tps_parameters"
STAGES = ["completed_tps"]


def run_tube_ps(param_path, paths, filters=None, block=TPS_BLOCK):
    """Run all incomplete tube-ps jobs. ``paths(row)`` → ``{motl_in, mask, subtomo(num),
    ps_out, ps_unfilt_out}``; ``tube_radius`` (default box/4) comes from the row."""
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
        mask = read_mrc(pth["mask"], xp_out=True)
        box = int(mask.shape[0])
        tube_radius = float(row.get("tube_radius", box // 4))
        bpf = (filters or {}).get("bpf", xp.ones((box, box, box), dtype=backend.FLOAT))
        subtomos = {int(sn): read_mrc(pth["subtomo"](int(sn)), xp_out=True)
                    for sn in motl["subtomo_num"]}

        amp_u = amp_f = None
        for i in range(len(motl["motl_idx"])):
            shift = (motl["x_shift"][i], motl["y_shift"][i], motl["z_shift"][i])
            euler = (motl["phi"][i], motl["psi"][i], motl["the"][i])
            au, af = accumulate_tps_particle(
                subtomos[int(motl["subtomo_num"][i])], shift, euler, bpf, mask, tube_radius, box)
            amp_u = au if amp_u is None else amp_u + au
            amp_f = af if amp_f is None else amp_f + af
        write_mrc(pth["ps_out"], amp_f)
        write_mrc(pth["ps_unfilt_out"], amp_u)
        led.complete(idx, "completed_tps")
        ran += 1
    return ran
