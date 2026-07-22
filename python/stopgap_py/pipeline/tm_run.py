# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level template-matching runner (M7b) — the picking subprogram, runnable from disk.

For each incomplete job in the STAR param file: load the tomogram, template, mask and angle
list, template-match the whole tomogram, extract peaks to a motive list, write the score /
orientation maps + the motl, and mark the job complete (resumable). Filters default to a
band-pass; real wedge/CTF/exposure filters (from a wedge list, via `generate_tm_filters`)
plug in through the ``filters`` hook.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..extract.extract_particles import extract_particles
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import write_motl
from ..io.params import JobLedger
from ..tm.matcher import match_tomogram
from ..tm.tiling import determine_tile_size

TM_BLOCK = "stopgap_tm_parameters"
STAGES = ["completed_tm"]


def _ones(shape):
    return backend.xp.ones(tuple(int(s) for s in shape), dtype=backend.FLOAT)


def run_tm(param_path, paths, filters=None, block=TM_BLOCK):
    """Run all incomplete TM jobs from ``param_path``, resuming as needed.

    ``paths(row)`` returns ``{tomogram, template, mask, anglist, smap_out, omap_out,
    motl_out}``. ``anglist`` is a ``(3, n_ang)`` array or a path to a CSV. ``filters`` may
    supply ``{tmpl_filt, tile_filt}`` (else band-pass/identity defaults). Returns jobs run.
    """
    led = JobLedger(str(param_path), block, stages=STAGES)
    ran = 0
    while True:
        idx = led.next_job()
        if idx is None:
            break
        row = led.rows[idx]
        pth = paths(row)

        tomo = read_mrc(pth["tomogram"], xp_out=True)
        template = read_mrc(pth["template"], xp_out=True)
        mask = read_mrc(pth["mask"], xp_out=True)
        anglist = pth["anglist"]
        if isinstance(anglist, str):
            anglist = np.loadtxt(anglist, delimiter=",").T   # CSV rows -> (3, n_ang)
        anglist = np.asarray(anglist, dtype=float)
        angles = [anglist[:, a] for a in range(anglist.shape[1])]

        tmpl_size = int(template.shape[0])
        tsp = int(row.get("tilesize", 2 * tmpl_size))
        _grid, _patch, tilesize, _pad = determine_tile_size(tomo.shape, tmpl_size, tsp)
        filt = filters or {}
        tmpl_filt = filt.get("tmpl_filt", _ones((tmpl_size,) * 3))
        tile_filt = filt.get("tile_filt", _ones(tuple(int(t) for t in tilesize)))

        smap, omap = match_tomogram(tomo, template, mask, tmpl_filt, tile_filt,
                                    angles, tmpl_size, tsp)
        write_mrc(pth["smap_out"], smap)
        write_mrc(pth["omap_out"], omap)

        motl = extract_particles(smap, omap, anglist,
                                 threshold=float(row.get("threshold", 0.25)),
                                 d_cut=float(row.get("d_cut", tmpl_size / 2)))
        write_motl(pth["motl_out"], motl)
        led.complete(idx, "completed_tm")
        ran += 1
    return ran
