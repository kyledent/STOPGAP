# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""``stopgap`` command-line interface (design: STOPGAP/CLI_DESIGN.md).

Mirrors STOPGAP's model: a STAR **parameter file** is the unit of work (a resumable job queue),
run through a task runner. Param-file first — ``stopgap <task> run params.star`` runs/continues an
existing STOPGAP project; ``parse`` and the one-shot ``--flags`` form are conveniences that write
the same ``.star``. The cluster-era run-script/watcher/MPI/local-copy layers are replaced by
``--backend`` + the in-process resumable ``JobLedger``. Option names mirror the manual's parameter
names (``--lp-rad``, ``--angincr``, ``--mode``); a generated ``.star`` is 1:1 with the MATLAB parser.

argparse, stdlib-only. Task runners that have not landed yet raise a clear ``NotImplementedError``
naming their ROADMAP rung, so the command tree is complete and honest.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__, backend
from .constants import STAR_BLOCK_TO_SUBPROGRAM

TASKS = ("subtomo", "tm", "extract", "pca", "vmap", "tube_ps")
RUNNABLE = ("subtomo", "tm", "extract", "vmap", "tube_ps", "pca")   # all tasks have landed runners


# ── STAR-block dispatch (the MATLAB core's behaviour) ────────────────────────────────────────
def _peek_star_block(param_path):
    try:
        with open(param_path) as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if line.startswith("data_"):
                    return line[len("data_"):]
    except OSError:
        return None
    return None


def _default_paths(sub, rootdir):
    """STOPGAP-style path builder from a param row (the common lists/ref/masks/... layout)."""
    import os

    def j(*a):
        return os.path.join(rootdir, *a)

    def wedgelist(row):
        name = str(row.get("wedgelist_name", "none") or "none")
        return None if name == "none" else j("lists", name if name.endswith(".star") else f"{name}.star")

    if sub == "tm":
        def f(row):
            t = row.get("tomo_num", 1)
            return {"tomogram": j("tomo", f"{t}.mrc"),
                    "template": j("tmpl", f"{row.get('tmpl_name', 'template')}.mrc"),
                    "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                    "anglist": j("lists", f"{row.get('anglist_name', 'angles')}.csv"),
                    "wedgelist": wedgelist(row),
                    "smap_out": j("maps", f"{row.get('smap_name', 'smap')}_{t}.mrc"),
                    "omap_out": j("maps", f"{row.get('omap_name', 'omap')}_{t}.mrc"),
                    "motl_out": j("lists", f"{row.get('motl_name', 'motl')}_{t}.star")}
        return f

    if sub == "extract":
        def f(row):
            it = row.get("iteration", 1)
            mn = row.get("motl_name", "allmotl")
            td = row.get("tomodir", "none")
            base = j("tomo") if td in ("none", "", None) else \
                (td if os.path.isabs(str(td)) else j(str(td)))

            def tomo_path(tn):
                for ext in (".rec", ".mrc"):
                    p = os.path.join(base, f"{tn}{ext}")
                    if os.path.exists(p):
                        return p
                return os.path.join(base, f"{tn}.rec")
            return {"motl_in": j("lists", f"{mn}_{it}.star"),
                    "tomogram": tomo_path,
                    "subtomo_out": lambda num: j("subtomograms",
                                                 f"{row.get('subtomo_name', 'subtomo')}_{num}.mrc")}
        return f

    if sub == "vmap":
        def f(row):
            it = row.get("iteration", 1)
            return {"motl_in": j("lists", f"{row.get('motl_name', 'allmotl')}_{it}.star"),
                    "ref": j("ref", f"{row.get('ref_name', 'ref')}_{it}.mrc"),
                    "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                    "subtomo": lambda num: j("subtomograms", f"{row.get('subtomo_name', 'subtomo')}_{num}.mrc"),
                    "vmap_out": j("ref", f"{row.get('vmap_name', 'vmap')}_{it}.mrc")}
        return f

    if sub == "pca":
        def f(row):
            it = row.get("iteration", 1)
            mn = row.get("motl_name", "allmotl")
            return {"motl_in": j("lists", f"{mn}_{it}.star"),
                    "motl_out": j("lists", f"{mn}_{it + 1}.star"),
                    "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                    "subtomo": lambda num: j("subtomograms", f"{row.get('subtomo_name', 'subtomo')}_{num}.mrc"),
                    "eigvol": lambda k: j("ref", f"{row.get('eig_name', 'eigvol')}_{k}_{it}.mrc")}
        return f

    if sub == "tube_ps":
        def f(row):
            it = row.get("iteration", 1)
            pn = row.get("ps_name", "tps")
            return {"motl_in": j("lists", f"{row.get('motl_name', 'allmotl')}_{it}.star"),
                    "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                    "subtomo": lambda num: j("subtomograms", f"{row.get('subtomo_name', 'subtomo')}_{num}.mrc"),
                    "ps_out": j("spec", f"{pn}_{it}.mrc"),
                    "ps_unfilt_out": j("spec", f"{pn}_unfilt_{it}.mrc")}
        return f

    def f(row):
        it = row.get("iteration", 1)
        rn = row.get("ref_name", "ref")
        return {"motl_in": j("lists", f"{row.get('motl_name', 'allmotl')}_{it}.star"),
                "motl_out": j("lists", f"{row.get('motl_name', 'allmotl')}_{it + 1}.star"),
                "ref_a": j("ref", f"{rn}_A_{it}.mrc"),
                "ref_b": j("ref", f"{rn}_B_{it}.mrc"),
                "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                "ccmask": j("masks", f"{row.get('ccmask_name', 'ccmask')}.mrc"),
                "wedgelist": wedgelist(row),
                "subtomo": lambda num: j("subtomograms", f"{row.get('subtomo_name', 'subtomo')}_{num}.mrc"),
                "ref_out_a": j("ref", f"{rn}_A_{it + 1}.mrc"),
                "ref_out_b": j("ref", f"{rn}_B_{it + 1}.mrc"),
                "fom_out": j("ref", f"{rn}_{it + 1}.mrc"),
                # per-class references for multiref/multiclass
                "class_ref_in": lambda c, half: j("ref", f"{rn}_class{c}_{half}_{it}.mrc"),
                "class_ref_out": lambda c, half: j("ref", f"{rn}_class{c}_{half}_{it + 1}.mrc"),
                "class_fom_out": lambda c: j("ref", f"{rn}_class{c}_{it + 1}.mrc")}
    return f


def _run_task(task, paramfile, rootdir):
    import os
    rootdir = rootdir or os.path.dirname(os.path.abspath(paramfile)) or "."
    paths = _default_paths(task, rootdir)
    if task == "tm":
        from .pipeline.tm_run import run_tm
        ran = run_tm(paramfile, paths)
    elif task == "subtomo":
        from .pipeline.subtomo_run import run_subtomo
        ran = run_subtomo(paramfile, paths)
    elif task == "extract":
        from .pipeline.extract_run import run_extract
        ran = run_extract(paramfile, paths)
    elif task == "vmap":
        from .pipeline.vmap_run import run_vmap
        ran = run_vmap(paramfile, paths)
    elif task == "tube_ps":
        from .pipeline.tube_ps_run import run_tube_ps
        ran = run_tube_ps(paramfile, paths)
    elif task == "pca":
        from .pipeline.pca_run import run_pca
        ran = run_pca(paramfile, paths)
    else:
        raise NotImplementedError(
            f"'{task} run' has no runner yet — {task} exists as library functions "
            f"(stopgap_py.{task}); the resumable runner is its ROADMAP M7b rung. "
            f"tm and subtomo are runnable.")
    print(f"stopgap {task}: ran {ran} job(s)")
    return 0


# ── command handlers ─────────────────────────────────────────────────────────────────────────
def cmd_run(args):
    block = _peek_star_block(args.paramfile)
    task = STAR_BLOCK_TO_SUBPROGRAM.get(block or "")
    if task is None:
        raise SystemExit(f"cannot dispatch {args.paramfile!r}: unrecognised data_ block {block!r}")
    return _run_task(task, args.paramfile, args.rootdir)


def cmd_task_run(args):
    return _run_task(args._task, args.paramfile, args.rootdir)


def cmd_task_parse(args):
    from . import cli_params
    from .io.params import write_params, read_params
    if not cli_params.parseable(args._task):
        raise NotImplementedError(
            f"'{args._task} parse' has no parameter set yet (only tm/subtomo do). Hand-write the "
            f"param file per the manual's tables, or use 'stopgap {args._task} run <params.star>'.")
    block, fields, rows = cli_params.build_param(args._task, args)
    import os
    if getattr(args, "append", False) and os.path.exists(args.output):
        _f, old = read_params(args.output, block)
        rows = old + rows                          # STOPGAP job-queue append
    write_params(args.output, block, fields, rows)
    print(f"stopgap {args._task} parse: wrote {len(rows)} job(s) → {args.output}")
    if getattr(args, "run", False):                # one-shot: parse then run
        return _run_task(args._task, args.output, getattr(args, "rootdir", None))
    return 0


def cmd_import_emclarity(args):
    from .io.emclarity import read_subtomometa, geometry_to_motl, count_particles
    from .io.motl import write_motl
    geom = read_subtomometa(args.mat, cycle=args.cycle, geometry=args.geometry)
    motl, _ = geometry_to_motl(geom, transpose=args.transpose)
    write_motl(args.output, motl)
    print(f"stopgap import emclarity: {count_particles(geom)} particles from {len(geom)} "
          f"tomograms → {args.output}  (transpose={args.transpose})")
    return 0


def cmd_import_relion(args):
    """RELION 5 particles → motl: integer origins + sub-voxel remainder in the shifts."""
    import numpy as np
    from .io import relion as rl
    from .io.motl import write_motl
    parts, optics = rl.read_particles(args.star)
    if args.pixel_size:
        px = args.pixel_size
    elif "rlnTomoTiltSeriesPixelSize" in optics:
        px = float(optics["rlnTomoTiltSeriesPixelSize"][0])
    else:
        raise SystemExit("stopgap import relion: no data_optics pixel size; pass --pixel-size")
    sizes = rl.read_tomogram_sizes(args.tomograms)
    motl, tnums = rl.particles_to_motl(parts, px, sizes)
    b = float(args.bin)
    for i, t in enumerate(parts["rlnTomoName"]):
        size = np.asarray(sizes[t], dtype=np.float64)
        p = np.array([motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i]])
        # centre-to-centre: offset from the centre scales by 1/bin; binned size floor(size/bin)
        pb = (p - (size / 2.0 + 1.0)) / b + np.floor(size / b) / 2.0 + 1.0
        o = np.floor(pb)
        motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i] = o
        motl["x_shift"][i], motl["y_shift"][i], motl["z_shift"][i] = pb - o
    write_motl(args.output, motl)
    if args.tomo_list:
        with open(args.tomo_list, "w") as fh:
            for t, k in sorted(tnums.items(), key=lambda kv: kv[1]):
                fh.write(f"{k}\t{t}\n")
    print(f"stopgap import relion: {len(parts['rlnTomoName'])} particles from {len(tnums)} tomograms, "
          f"{px} Å/px, bin {args.bin} → {args.output}")
    return 0


def cmd_mask_sphere(args):
    import numpy as np
    from .io.mrc import write_mrc
    box = args.box
    ax = np.arange(box, dtype=np.float32) - box // 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(X * X + Y * Y + Z * Z)
    m = (r <= args.radius).astype(np.float32)         # sg_sphere: unit core within radius
    if args.sigma > 0:                                # + Gaussian taper of width sigma outside
        shell = r > args.radius
        m[shell] = np.exp(-((r[shell] - args.radius) ** 2) / (2 * args.sigma ** 2)).astype(np.float32)
    write_mrc(args.output, m)
    print(f"stopgap mask sphere: {box}³ radius={args.radius} sigma={args.sigma} → {args.output}")
    return 0


def cmd_fsc(args):
    import numpy as np
    from .io.mrc import read_mrc
    from .subtomo.fsc import fsc as fsc_fn, phase_randomized_fsc
    xp = backend.xp
    a = read_mrc(args.refA, xp_out=True)
    b = read_mrc(args.refB, xp_out=True)
    mask = read_mrc(args.mask, xp_out=True) if args.mask else xp.ones(a.shape, dtype=backend.FLOAT)
    box = int(a.shape[0])

    def res_at(shell):
        return f" ≈ {box * args.pixel_size / shell:.1f} Å" if (args.pixel_size and shell) else ""

    if args.phase_random:
        corr, curve, _mean_rfsc, diag = phase_randomized_fsc(
            a, b, mask, args.fourier_cutoff, n_repeats=args.n_repeats,
            symmetry=args.symmetry, boundary=args.boundary)
        print(f"stopgap fsc (phase-randomised, boundary={args.boundary}, cutoff shell "
              f"{args.fourier_cutoff}, {args.n_repeats} repeats): {box}³ symmetry={args.symmetry}"
              + (f" @ {args.pixel_size} Å/px" if args.pixel_size else ""))
        for thr, key in ((0.5, "sustained_0p5"), (0.143, "sustained_0p143")):
            sh = diag[key]
            print(f"  corrected FSC {thr} (sustained crossing): "
                  + (f"shell {sh}{res_at(sh)}" if sh else "not crossed"))
        unstable = diag["unstable_shells"]
        if len(unstable):
            dmin = float(diag["denom"][args.fourier_cutoff:].min())
            print(f"  ⚠ mask-leak instability: shells {list(map(int, unstable))} have 1-rFSC<0.15 "
                  f"(min correction denominator above cutoff = {dmin:.3f}); a softer/appropriate "
                  f"mask (σ≈2) or a higher cutoff is needed — see STOPGAP/DENOVO/FSC findings.")
        print("  corrected:", np.round(corr[:min(12, corr.size)], 3))
        return 0

    curve = backend.to_numpy(fsc_fn(a, b, mask, symmetry=args.symmetry))
    print(f"stopgap fsc: {box}³ symmetry={args.symmetry}"
          + (f" @ {args.pixel_size} Å/px" if args.pixel_size else ""))
    for thr in (0.5, 0.143):
        below = np.where(curve < thr)[0]
        shell = int(below[0]) if below.size else None
        print(f"  FSC {thr}: " + (f"shell {shell}{res_at(shell)}" if shell else "not crossed in range"))
    print("  curve:", np.round(curve[:min(12, curve.size)], 3))
    return 0


def cmd_motl_info(args):
    import numpy as np
    from .io.motl import read_motl
    motl = read_motl(args.motl)
    n = len(motl["motl_idx"])
    half = np.array([str(h) for h in motl["halfset"]])
    sc = np.array(motl["score"], dtype=float)
    print(f"stopgap motl info: {args.motl}")
    print(f"  {n} entries; halfset A/B = {(half == 'A').sum()}/{(half == 'B').sum()}")
    print(f"  tomograms = {sorted(set(int(t) for t in motl['tomo_num']))}")
    print(f"  score [{sc.min():.3f}, {sc.max():.3f}] median {np.median(sc):.3f}")
    print(f"  classes = {sorted(set(int(c) for c in motl['class']))}")
    return 0


def cmd_angles(args):
    import numpy as np
    from .subtomo.angles import calculate_cone_angle_list
    anglist = calculate_cone_angle_list(args.angincr, args.angiter, args.phi_angincr,
                                        args.phi_angiter, args.cone_search_type)
    arr = np.asarray(anglist, dtype=float)
    if arr.ndim == 2 and arr.shape[0] == 3:
        arr = arr.T
    np.savetxt(args.output, arr, delimiter=",", fmt="%.4f")
    print(f"stopgap angles: {len(arr)} orientations (angincr={args.angincr}) → {args.output}")
    return 0


def cmd_wedgelist_info(args):
    from .io.wedgelist import read_wedgelist
    wl = read_wedgelist(args.wedgelist)
    print(f"stopgap wedgelist info: {args.wedgelist}: {len(wl)} tomogram(s)")
    for e in wl[:10]:
        nt = len(e.get("tilt_angle", []))
        print(f"  tomo {e.get('tomo_num')}: {nt} tilts, pixelsize {e.get('pixelsize')}")
    return 0


def cmd_wedgelist_build(args):
    import numpy as np
    from .io.wedgelist import write_wedgelist
    if args.tilts:
        tilts = np.loadtxt(args.tilts).ravel()
    elif args.tilt_start is not None and args.tilt_end is not None:
        tilts = np.arange(args.tilt_start, args.tilt_end + args.tilt_step / 2.0, args.tilt_step)
    else:
        raise SystemExit("provide --tilts FILE or --tilt-start/--tilt-end (+ --tilt-step)")
    entry = {"tomo_num": args.tomo_num, "pixelsize": args.pixelsize,
             "tomo_x": args.tomo_x, "tomo_y": args.tomo_y, "tomo_z": args.tomo_z,
             "tilt_angle": tilts}
    extra = []
    if args.exposure:
        exp = np.loadtxt(args.exposure).ravel()
        if len(exp) != len(tilts):
            raise SystemExit(f"exposure has {len(exp)} values but there are {len(tilts)} tilts")
        entry["exposure"] = exp; extra.append("exposure")
    for f, val in (("voltage", args.voltage), ("cs", args.cs), ("amp_contrast", args.amp_contrast)):
        if val is not None:
            entry[f] = val; extra.append(f)
    write_wedgelist(args.output, [entry], extra_fields=extra)
    print(f"stopgap wedgelist build: tomo {args.tomo_num}, {len(tilts)} tilts "
          f"[{tilts.min():.0f}, {tilts.max():.0f}]° → {args.output}")
    return 0


# ── parser tree ───────────────────────────────────────────────────────────────────────────────
def build_parser():
    p = argparse.ArgumentParser(prog="stopgap", description="STOPGAP-python: subtomogram averaging.")
    p.add_argument("--version", action="version",
                   version=f"stopgap_py {__version__} ({backend.info()})")
    p.add_argument("--backend", choices=("numpy", "cupy"),
                   help="compute backend (else $STOPGAP_BACKEND / auto)")
    sub = p.add_subparsers(dest="command", required=True)

    # run: dispatch on the STAR data_ block (the MATLAB core)
    r = sub.add_parser("run", help="run a param file; dispatch on its data_ block")
    r.add_argument("paramfile"); r.add_argument("rootdir", nargs="?", default=None)
    r.set_defaults(func=cmd_run)

    # per-task: run + parse
    for task in TASKS:
        tp = sub.add_parser(task, help=f"{task} task"
                            + ("" if task in RUNNABLE else " (runner pending)"))
        tsub = tp.add_subparsers(dest="action", required=True)
        tr = tsub.add_parser("run", help=f"run/continue a {task} params.star (resumable)")
        tr.add_argument("paramfile"); tr.add_argument("rootdir", nargs="?", default=None)
        tr.set_defaults(func=cmd_task_run, _task=task)
        pa = tsub.add_parser("parse", help=f"write a {task} params.star from flags (mirrors the bash parser)")
        pa.add_argument("-o", "--output", required=True)
        from . import cli_params as _cp
        if _cp.parseable(task):
            _cp.add_parse_args(pa, task)
        pa.set_defaults(func=cmd_task_parse, _task=task)

    # import <format>
    imp = sub.add_parser("import", help="import external particle metadata → STOPGAP motl")
    isub = imp.add_subparsers(dest="fmt", required=True)
    emc = isub.add_parser("emclarity", help="emClarity subTomoMeta .mat → motl")
    emc.add_argument("mat"); emc.add_argument("-o", "--output", required=True)
    emc.add_argument("--cycle", default="cycle001"); emc.add_argument("--geometry", default="Avg_geometry")
    emc.add_argument("--transpose", action="store_true", help="use Rᵀ (invert) for the rotation convention")
    emc.set_defaults(func=cmd_import_emclarity)
    rln = isub.add_parser("relion", help="RELION 5 tomography particles STAR → motl")
    rln.add_argument("star", help="particles.star or a refinement's run_data.star")
    rln.add_argument("--tomograms", required=True, help="tomograms.star (rlnTomoSize*)")
    rln.add_argument("-o", "--output", required=True)
    rln.add_argument("--pixel-size", type=float, default=None,
                     help="tilt-series pixel size, Å (default: data_optics rlnTomoTiltSeriesPixelSize)")
    rln.add_argument("--bin", type=float, default=1.0,
                     help="binning of the tomograms the motl will index (centre-to-centre mapping)")
    rln.add_argument("--tomo-list", default=None, help="write 'tomo_num<TAB>rlnTomoName' here")
    rln.set_defaults(func=cmd_import_relion)

    # mask sphere
    mk = sub.add_parser("mask", help="mask generation")
    msub = mk.add_subparsers(dest="kind", required=True)
    sph = msub.add_parser("sphere", help="sg_sphere: radius + Gaussian taper")
    sph.add_argument("--box", type=int, required=True); sph.add_argument("--radius", type=float, required=True)
    sph.add_argument("--sigma", type=float, default=0.0); sph.add_argument("-o", "--output", required=True)
    sph.set_defaults(func=cmd_mask_sphere)

    # fsc
    f = sub.add_parser("fsc", help="Fourier shell correlation of two half-maps")
    f.add_argument("refA"); f.add_argument("refB"); f.add_argument("--mask", default=None)
    f.add_argument("--symmetry", default="C1"); f.add_argument("--pixel-size", type=float, default=None)
    f.add_argument("--phase-random", action="store_true",
                   help="mask-corrected FSC by phase randomisation (Chen & Henderson)")
    f.add_argument("--fourier-cutoff", type=int, default=5, help="randomisation cutoff shell (Fourier px)")
    f.add_argument("--n-repeats", type=int, default=5, help="phase-randomisation repeats")
    f.add_argument("--boundary", choices=("fixed", "stock"), default="fixed",
                   help="'fixed' = patched >= boundary; 'stock' reproduces the upstream cutoff-shell bug")
    f.set_defaults(func=cmd_fsc)

    # motl info
    m = sub.add_parser("motl", help="motivelist utilities")
    mm = m.add_subparsers(dest="op", required=True)
    mi = mm.add_parser("info", help="summarise a motivelist"); mi.add_argument("motl")
    mi.set_defaults(func=cmd_motl_info)

    # angles
    a = sub.add_parser("angles", help="generate a cone angular search list")
    a.add_argument("--angincr", type=float, required=True); a.add_argument("--angiter", type=int, default=1)
    a.add_argument("--phi-angincr", type=float, default=None); a.add_argument("--phi-angiter", type=int, default=1)
    a.add_argument("--cone-search-type", default="complete"); a.add_argument("-o", "--output", required=True)
    a.set_defaults(func=cmd_angles)

    # wedgelist info
    w = sub.add_parser("wedgelist", help="wedgelist utilities")
    ww = w.add_subparsers(dest="op", required=True)
    wi = ww.add_parser("info", help="summarise a wedgelist"); wi.add_argument("wedgelist")
    wi.set_defaults(func=cmd_wedgelist_info)
    wb = ww.add_parser("build", help="build a wedgelist from tilt geometry (sg_wedgelist_add_entry)")
    wb.add_argument("--tomo-num", type=int, default=1); wb.add_argument("--pixelsize", type=float, required=True)
    wb.add_argument("--tomo-x", type=int, required=True); wb.add_argument("--tomo-y", type=int, required=True)
    wb.add_argument("--tomo-z", type=int, required=True)
    wb.add_argument("--tilts", default=None, help="file of tilt angles (one per line)")
    wb.add_argument("--tilt-start", type=float, default=None); wb.add_argument("--tilt-end", type=float, default=None)
    wb.add_argument("--tilt-step", type=float, default=3.0)
    wb.add_argument("--exposure", default=None, help="file of per-tilt cumulative dose (e/Å²)")
    wb.add_argument("--voltage", type=float, default=None); wb.add_argument("--cs", type=float, default=None)
    wb.add_argument("--amp-contrast", type=float, default=None); wb.add_argument("-o", "--output", required=True)
    wb.set_defaults(func=cmd_wedgelist_build)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "backend", None):
        import os
        os.environ["STOPGAP_BACKEND"] = args.backend
    if args.command == "angles" and args.phi_angincr is None:
        args.phi_angincr = args.angincr
    try:
        return args.func(args) or 0
    except NotImplementedError as e:
        print(f"stopgap: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
