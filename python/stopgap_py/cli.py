# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Command-line entry point.

Dispatch mirrors upstream ``src/stopgap/stopgap.m``: a STOPGAP job is defined by a
STAR parameter file whose *data-block name* selects the subprogram. For backward
compatibility we accept the same param file and route on that block name; explicit
subcommands (``stopgap tm ...`` etc.) are also provided.

M0: the router and ``--version``/``--backend`` are wired; subprograms raise
``NotImplementedError`` until their ROADMAP rung lands.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__, backend
from .constants import STAR_BLOCK_TO_SUBPROGRAM

SUBPROGRAMS = ("tm", "subtomo", "extract", "pca", "vmap", "tube_ps")


def _peek_star_block(param_path: str) -> str | None:
    """Return the first ``data_<block>`` name in a STAR file (dispatch key)."""
    try:
        with open(param_path, "r") as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if line.startswith("data_"):
                    return line[len("data_"):]
    except OSError:
        return None
    return None


def _resolve_subprogram(args) -> str:
    if args.subprogram in SUBPROGRAMS:
        return args.subprogram
    if args.subprogram == "run":
        block = _peek_star_block(args.paramfile)
        sub = STAR_BLOCK_TO_SUBPROGRAM.get(block or "")
        if sub is None:
            raise SystemExit(
                f"cannot dispatch: param file {args.paramfile!r} has no recognised "
                f"data_ block (found {block!r})"
            )
        return sub
    raise SystemExit(f"unknown subprogram {args.subprogram!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stopgap", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version",
                   version=f"stopgap_py {__version__} ({backend.info()})")
    sub = p.add_subparsers(dest="subprogram", required=True)
    # `run` dispatches on the STAR data-block, like the MATLAB binary.
    r = sub.add_parser("run", help="dispatch on the param file's data_ block name")
    r.add_argument("paramfile")
    r.add_argument("rootdir", nargs="?", default=".")
    # explicit per-subprogram entry points
    for name in SUBPROGRAMS:
        s = sub.add_parser(name, help=f"{name} subprogram")
        s.add_argument("paramfile")
        s.add_argument("rootdir", nargs="?", default=".")
    return p


def _default_paths(sub, rootdir):
    """A best-effort STOPGAP-style path builder from a param row (customizable).

    Resolves standard names (``*_name`` fields) under ``rootdir/<subdir>/``. Real projects
    can pass their own ``paths(row)`` to :func:`stopgap_py.pipeline.tm_run.run_tm` /
    ``run_subtomo`` directly; this covers the common layout.
    """
    import os

    def j(*a):
        return os.path.join(rootdir, *a)

    if sub == "tm":
        def f(row):
            t = row.get("tomo_num", 1)
            return {"tomogram": j("tomo", f"{t}.mrc"),
                    "template": j("tmpl", f"{row.get('tmpl_name', 'template')}.mrc"),
                    "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                    "anglist": j("lists", f"{row.get('anglist_name', 'angles')}.csv"),
                    "smap_out": j("maps", f"{row.get('smap_name', 'smap')}_{t}.mrc"),
                    "omap_out": j("maps", f"{row.get('omap_name', 'omap')}_{t}.mrc"),
                    "motl_out": j("lists", f"{row.get('motl_name', 'motl')}_{t}.star")}
        return f
    # subtomo
    def f(row):
        it = row.get("iteration", 1)
        return {"motl_in": j("lists", f"{row.get('motl_name', 'allmotl')}_{it}.star"),
                "motl_out": j("lists", f"{row.get('motl_name', 'allmotl')}_{it + 1}.star"),
                "ref_a": j("ref", f"{row.get('ref_name', 'ref')}_A_{it}.mrc"),
                "ref_b": j("ref", f"{row.get('ref_name', 'ref')}_B_{it}.mrc"),
                "mask": j("masks", f"{row.get('mask_name', 'mask')}.mrc"),
                "ccmask": j("masks", f"{row.get('ccmask_name', 'ccmask')}.mrc"),
                "subtomo": lambda num: j("subtomograms", f"{row.get('subtomo_name', 'subtomo')}_{num}.mrc"),
                "ref_out_a": j("ref", f"{row.get('ref_name', 'ref')}_A_{it + 1}.mrc"),
                "ref_out_b": j("ref", f"{row.get('ref_name', 'ref')}_B_{it + 1}.mrc"),
                "fom_out": j("ref", f"{row.get('ref_name', 'ref')}_{it + 1}.mrc")}
    return f


def main(argv=None) -> int:
    import os

    args = build_parser().parse_args(argv)
    sub = _resolve_subprogram(args)
    rootdir = getattr(args, "rootdir", ".") or os.path.dirname(os.path.abspath(args.paramfile))
    paths = _default_paths(sub, rootdir)

    if sub == "tm":
        from .pipeline.tm_run import run_tm
        ran = run_tm(args.paramfile, paths)
    elif sub == "subtomo":
        from .pipeline.subtomo_run import run_subtomo
        ran = run_subtomo(args.paramfile, paths)
    else:
        raise NotImplementedError(
            f"subprogram {sub!r} has no runner yet (extract/pca/vmap/tube_ps are library "
            f"functions; see stopgap_py.{sub}). tm and subtomo are runnable.")
    print(f"stopgap {sub}: ran {ran} job(s)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
