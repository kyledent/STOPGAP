# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level template-matching runner (M7b) — the picking subprogram, runnable from disk.

For each incomplete job in the STAR param file: load the tomogram, template, mask and angle
list, template-match the whole tomogram, extract peaks to a motive list, write the score /
orientation maps + the motl, and mark the job complete (resumable). With a wedge list the filters are
its missing wedge (+ exposure and CTF on request) times the band-pass; without one, the band-pass alone.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..extract.extract_particles import extract_particles
from ..filters.bandpass import bandpass_3d
from ..geom.symmetry import symmetrize_volume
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
        # refresh_templates.m symmetrises the template on load
        template = symmetrize_volume(read_mrc(pth["template"], xp_out=True), str(row.get("symmetry", "C1")))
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
        if "tmpl_filt" in filt and "tile_filt" in filt:
            tmpl_filt, tile_filt = filt["tmpl_filt"], filt["tile_filt"]
        elif pth.get("wedgelist"):
            # real missing-wedge (+ optional CTF/exposure) filters from a wedge list
            from ..io.wedgelist import read_wedgelist, wedge_entry
            from ..tm.filters import build_tm_filters
            wl = read_wedgelist(pth["wedgelist"])
            entry = wedge_entry(wl, int(row.get("tomo_num", 1)))
            defocus = entry["defocus"][:, :2].mean(axis=1) if "defocus" in entry else None
            tmpl_filt, tile_filt = build_tm_filters(
                list(entry["tilt_angle"]), tmpl_size, tilesize,
                float(entry["pixelsize"]) * float(row.get("binning", 1)),
                lp_rad=float(row.get("lp_rad", 0) or tmpl_size / 4), lp_sigma=float(row.get("lp_sigma", 3)),
                hp_rad=float(row.get("hp_rad", 1)), hp_sigma=float(row.get("hp_sigma", 2)),
                exposure=list(entry.get("exposure", [])) or None, defocus=defocus,
                amp_contrast=float(entry.get("amp_contrast", 0.07)), cs=float(entry.get("cs", 2.7)),
                voltage=float(entry.get("voltage", 300)),
                full_size=int(max(4 * tmpl_size, *(entry.get(f"tomo_{a}", 0) for a in "xyz"))),
                calc_exp=bool(int(row.get("calc_exp", 0))), calc_ctf=bool(int(row.get("calc_ctf", 0))))
        elif float(row.get("lp_rad", 0) or 0) > 0 or float(row.get("hp_rad", 0) or 0) > 0:
            band = (float(row.get("lp_rad", 0) or tmpl_size // 2), float(row.get("lp_sigma", 3)),
                    float(row.get("hp_rad", 0) or 0), float(row.get("hp_sigma", 2)))
            tmpl_filt, tile_filt = bandpass_3d(tmpl_size, *band), bandpass_3d(tilesize, *band)
        else:
            tmpl_filt = _ones((tmpl_size,) * 3)
            tile_filt = _ones(tuple(int(t) for t in tilesize))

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
