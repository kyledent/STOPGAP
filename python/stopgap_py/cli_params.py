# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Parameter specs for the ``parse`` CLI leaves — the flag↔STAR-field map (the bash parsers' job).

Each task's parameters mirror the STOPGAP manual's names (``--lp-rad`` → ``lp_rad`` …); a spec is
``(flag, star_field, type, default, help)`` with ``default is None`` marking a required flag.
:func:`add_parse_args` adds a task's flags to an argparse sub-parser; :func:`build_param` turns the
parsed namespace into ``(block, fields, rows)`` for :func:`stopgap_py.io.params.write_params`, adding
the runner's completion-flag columns. Alignment jobs expand ``iteration`` into one row per iteration
from ``startidx`` (``update_subtomo_param.m`` semantics); param files append on the same name.
"""
from __future__ import annotations

from collections import namedtuple

from .pipeline.extract_run import EXTRACT_BLOCK, STAGES as EXTRACT_STAGES
from .pipeline.subtomo_run import SUBTOMO_BLOCK, STAGES as SUBTOMO_STAGES
from .pipeline.tm_run import TM_BLOCK, STAGES as TM_STAGES
from .pipeline.pca_run import PCA_BLOCK, STAGES as PCA_STAGES
from .pipeline.tube_ps_run import TPS_BLOCK, STAGES as TPS_STAGES
from .pipeline.vmap_run import VMAP_BLOCK, STAGES as VMAP_STAGES

Spec = namedtuple("Spec", "flag field type default help")

# Template matching — the fields that make a runnable tm param. Required: tmpl/mask/anglist/motl names.
TM_PARAMS = [
    Spec("--tomo-num", "tomo_num", int, 1, "tomogram number (matches the motl)"),
    Spec("--tmpl-name", "tmpl_name", str, None, "template root name (in tmpl/)"),
    Spec("--mask-name", "mask_name", str, None, "alignment mask name (in masks/)"),
    Spec("--anglist-name", "anglist_name", str, None, "angle-list name (csv in lists/)"),
    Spec("--smap-name", "smap_name", str, "smap", "scoring-map root name"),
    Spec("--omap-name", "omap_name", str, "omap", "orientation-map root name"),
    Spec("--motl-name", "motl_name", str, None, "output motivelist root name"),
    Spec("--wedgelist-name", "wedgelist_name", str, "none", "wedgelist name (in lists/; 'none' to skip)"),
    Spec("--binning", "binning", int, 1, "tomogram binning (scales the wedge list's pixel size)"),
    Spec("--tilesize", "tilesize", int, 64, "tomogram tile size"),
    Spec("--threshold", "threshold", float, 0.2, "peak-extraction score threshold"),
    Spec("--d-cut", "d_cut", float, 8.0, "min inter-particle distance (voxels)"),
    Spec("--lp-rad", "lp_rad", int, 0, "low-pass radius (Fourier px; 0 = template size / 4 with a wedge list, else none)"),
    Spec("--hp-rad", "hp_rad", int, 0, "high-pass radius (Fourier px)"),
    Spec("--calc-ctf", "calc_ctf", int, 0, "apply CTF filter (needs a wedgelist)"),
    Spec("--calc-exp", "calc_exp", int, 0, "apply exposure filter (needs a wedgelist)"),
]

# Subtomogram alignment/averaging — the manual's basic parameters.
SUBTOMO_PARAMS = [
    Spec("--mode", "subtomo_mode", str, "ali_singleref", "[ali|avg]_[singleref|multiref|multiclass]"),
    Spec("--motl-name", "motl_name", str, None, "motivelist root name (in lists/)"),
    Spec("--ref-name", "ref_name", str, None, "reference root name (in ref/)"),
    Spec("--mask-name", "mask_name", str, None, "alignment/FSC mask (in masks/)"),
    Spec("--ccmask-name", "ccmask_name", str, "ccmask", "cross-correlation mask"),
    Spec("--subtomo-name", "subtomo_name", str, "subtomo", "subtomogram root name"),
    Spec("--wedgelist-name", "wedgelist_name", str, "none", "wedgelist name (in lists/; 'none' to skip)"),
    Spec("--binning", "binning", int, 1, "binning factor"),
    Spec("--angincr", "angincr", float, 10.0, "out-of-plane angular increment (deg)"),
    Spec("--angiter", "angiter", int, 1, "out-of-plane angular iterations"),
    Spec("--phi-angincr", "phi_angincr", float, 10.0, "in-plane angular increment (deg)"),
    Spec("--phi-angiter", "phi_angiter", int, 1, "in-plane angular iterations"),
    Spec("--lp-rad", "lp_rad", int, 0, "low-pass radius for alignment (Fourier px; 0 = none)"),
    Spec("--lp-sigma", "lp_sigma", float, 3.0, "low-pass edge (Fourier px)"),
    Spec("--hp-rad", "hp_rad", int, 1, "high-pass radius for alignment (Fourier px)"),
    Spec("--hp-sigma", "hp_sigma", float, 2.0, "high-pass edge (Fourier px)"),
    Spec("--calc-exp", "calc_exp", int, 1, "0 = ignore the wedge list's exposure"),
    Spec("--calc-ctf", "calc_ctf", int, 1, "0 = ignore the wedge list's defocus"),
    Spec("--cos-weight", "cos_weight", float, 0.0, "weight tilts by cos(tilt) to this power"),
    Spec("--avg-ss", "avg_ss", int, 1, "supersampling factor for averaging"),
    Spec("--symmetry", "symmetry", str, "C1", "reference symmetry (Schoenflies)"),
    Spec("--score-thresh", "score_thresh", float, 0.0, "score threshold for averaging"),
    Spec("--fthresh", "fthresh", float, 800.0, "Fourier dynamic-range threshold"),
    Spec("--ignore-halfsets", "ignore_halfsets", int, 0, "1 = align both half-sets to their mean reference"),
    Spec("--apply-laplacian", "apply_laplacian", int, 0, "1 = align with Laplacian-filtered volumes"),
]

# Subtomogram extraction — cut a box at each motl position from the tomograms.
EXTRACT_PARAMS = [
    Spec("--motl-name", "motl_name", str, None, "motivelist root name (in lists/)"),
    Spec("--tomodir", "tomodir", str, "none", "tomogram directory ('none' = <root>/tomo)"),
    Spec("--subtomo-name", "subtomo_name", str, "subtomo", "output subtomogram root name"),
    Spec("--boxsize", "boxsize", int, None, "extraction box edge (voxels)"),
    Spec("--pixelsize", "pixelsize", float, 1.0, "pixel size (Å)"),
    Spec("--binning", "binning", int, 1, "positions ÷ binning to index the tomogram"),
    Spec("--iteration", "iteration", int, 1, "motl iteration to extract"),
    Spec("--output-format", "output_format", str, "mrc", "subtomogram format"),
]

# Variance map — accumulate a phase-variance map against a reference.
VMAP_PARAMS = [
    Spec("--motl-name", "motl_name", str, None, "motivelist root name (in lists/)"),
    Spec("--ref-name", "ref_name", str, None, "reference root name (in ref/)"),
    Spec("--mask-name", "mask_name", str, None, "mask (in masks/)"),
    Spec("--subtomo-name", "subtomo_name", str, "subtomo", "subtomogram root name"),
    Spec("--vmap-name", "vmap_name", str, "vmap", "output variance-map root name"),
    Spec("--iteration", "iteration", int, 1, "motl/reference iteration"),
    Spec("--fthresh", "fthresh", float, 100.0, "Fourier dynamic-range threshold"),
]

# Tube / helical power spectrum.
TPS_PARAMS = [
    Spec("--motl-name", "motl_name", str, None, "motivelist root name (in lists/)"),
    Spec("--mask-name", "mask_name", str, None, "mask (in masks/)"),
    Spec("--subtomo-name", "subtomo_name", str, "subtomo", "subtomogram root name"),
    Spec("--ps-name", "ps_name", str, "tps", "output power-spectrum root name"),
    Spec("--tube-radius", "tube_radius", float, None, "tube radius (voxels)"),
    Spec("--iteration", "iteration", int, 1, "motl iteration"),
]

# PCA classification (deprecated upstream) — SVD of aligned particles + k-means.
PCA_PARAMS = [
    Spec("--motl-name", "motl_name", str, None, "motivelist root name (in lists/)"),
    Spec("--mask-name", "mask_name", str, None, "mask (in masks/)"),
    Spec("--subtomo-name", "subtomo_name", str, "subtomo", "subtomogram root name"),
    Spec("--n-classes", "n_classes", int, 2, "number of k-means classes"),
    Spec("--n-eigs", "n_eigs", int, 10, "eigenvolumes to keep"),
    Spec("--eig-name", "eig_name", str, "eigvol", "eigenvolume root name"),
    Spec("--iteration", "iteration", int, 1, "motl iteration"),
]

_TASK = {
    "tm": (TM_PARAMS, TM_BLOCK, TM_STAGES),
    "subtomo": (SUBTOMO_PARAMS, SUBTOMO_BLOCK, SUBTOMO_STAGES),
    "extract": (EXTRACT_PARAMS, EXTRACT_BLOCK, EXTRACT_STAGES),
    "vmap": (VMAP_PARAMS, VMAP_BLOCK, VMAP_STAGES),
    "tube_ps": (TPS_PARAMS, TPS_BLOCK, TPS_STAGES),
    "pca": (PCA_PARAMS, PCA_BLOCK, PCA_STAGES),
}


def parseable(task):
    return task in _TASK


def add_parse_args(sp, task):
    """Add a task's parameter flags (+ iteration controls for subtomo) to a sub-parser."""
    params, _block, _stages = _TASK[task]
    for s in params:
        kw = {"dest": s.field, "type": s.type, "help": s.help}
        if s.default is None:
            kw["required"] = True
        else:
            kw["default"] = s.default
        sp.add_argument(s.flag, **kw)
    if task == "subtomo":
        sp.add_argument("--startidx", dest="startidx", type=int, default=1,
                        help="starting iteration index")
        sp.add_argument("--iteration", dest="iteration", type=int, default=1,
                        help="number of alignment iterations to queue")
    sp.add_argument("--append", action="store_true",
                    help="append to an existing param file (STOPGAP job-queue semantics)")
    sp.add_argument("--run", action="store_true", help="run the job(s) immediately after writing")
    sp.add_argument("--root", dest="rootdir", default=None, help="project root for --run")


def build_param(task, ns):
    """Namespace → ``(block, fields, rows)`` ready for write_params (completion flags added)."""
    params, block, stages = _TASK[task]
    base = {s.field: getattr(ns, s.field) for s in params}
    if task in ("tm", "extract", "vmap", "tube_ps", "pca"):   # single-row jobs (no iteration expansion)
        row = dict(base)
        for st in stages:
            row[st] = 0
        fields = [s.field for s in params] + list(stages)
        return block, fields, [row]
    # subtomo: expand iterations for alignment jobs (avg jobs are a single row)
    n = ns.iteration if ns.subtomo_mode.startswith("ali") else 1
    rows = []
    for k in range(n):
        r = dict(base)
        r["iteration"] = ns.startidx + k
        for st in stages:
            r[st] = 0
        rows.append(r)
    fields = [s.field for s in params] + ["iteration"] + list(stages)
    return block, fields, rows
