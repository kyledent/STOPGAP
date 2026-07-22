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


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    sub = _resolve_subprogram(args)
    raise NotImplementedError(
        f"subprogram {sub!r} not yet implemented (M0 scaffold). "
        f"See STOPGAP/ROADMAP.md for the milestone that lands it."
    )


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
