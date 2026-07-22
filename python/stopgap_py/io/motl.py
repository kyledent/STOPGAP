# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""STOPGAP motive list (motl) I/O — faithful port of sg_motl_read2 / sg_motl_write2.

The motl is a STAR ``data_stopgap_motivelist`` loop block with **16 fields in a fixed
order** (:data:`stopgap_py.constants.MOTL_FIELDS`). In memory it is a struct-of-arrays:
a ``dict`` mapping each field name to an ``int32``/``float32`` numpy array, except
``halfset`` which is an array of single chars ('A'/'B').

Writer parity (``sg_motl_write2.m``): rows sorted by ``(motl_idx, class)``; per-field
fixed width — int ``%Md`` with ``M = ceil(log10(max|v|+1))``, float ``%(M+6).4f``, char
``%-Lc`` with ``L = max len``; each field emitted as one leading space + value, with an
extra trailing space on the middle fields (so field 1→2 is single-spaced and 2→3…→16 are
double-spaced — reproduced exactly). Header is ``\\ndata_stopgap_motivelist\\n\\nloop_\\n``
then ``_<field>\\n`` × 16 then a blank line.
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import (
    MOTL_CHAR_FIELDS,
    MOTL_FIELDS,
    MOTL_FLOAT_DECIMALS,
    MOTL_INT_FIELDS,
    MOTL_STAR_BLOCK,
)

_INT = np.int32
_FLOAT = np.float32


def _field_dtype(name):
    if name in MOTL_CHAR_FIELDS:
        return "U1"
    return _INT if name in MOTL_INT_FIELDS else _FLOAT


def empty_motl(n):
    """A zero-filled motl of ``n`` rows (halfset defaults to 'A'), like sg_initialize_motl2."""
    motl = {}
    for f in MOTL_FIELDS:
        if f in MOTL_CHAR_FIELDS:
            motl[f] = np.array(["A"] * n, dtype="U1")
        else:
            motl[f] = np.zeros(n, dtype=_field_dtype(f))
    return motl


def read_motl(path):
    """Read a STOPGAP motl STAR file → dict of arrays (struct-of-arrays)."""
    with open(path, "r") as fh:
        lines = [ln.split("#", 1)[0] for ln in fh]

    # locate the data block, then its loop_ field list, then the data rows
    i = 0
    n = len(lines)
    while i < n and lines[i].strip() != f"data_{MOTL_STAR_BLOCK}":
        i += 1
    if i == n:
        raise ValueError(f"no data_{MOTL_STAR_BLOCK} block in {path}")
    while i < n and lines[i].strip() != "loop_":
        i += 1
    i += 1
    fields = []
    while i < n and lines[i].strip().startswith("_"):
        fields.append(lines[i].strip()[1:])
        i += 1
    if tuple(fields) != MOTL_FIELDS:
        raise ValueError(
            f"motl fields {fields} != expected 16-field order {MOTL_FIELDS}"
        )

    rows = []
    for ln in lines[i:]:
        toks = ln.split()
        if not toks:
            continue
        if len(toks) != len(MOTL_FIELDS):
            raise ValueError(f"motl row has {len(toks)} cols, expected 16: {ln!r}")
        rows.append(toks)

    motl = {}
    cols = list(zip(*rows)) if rows else [()] * len(MOTL_FIELDS)
    for f, col in zip(MOTL_FIELDS, cols):
        if f in MOTL_CHAR_FIELDS:
            motl[f] = np.array(col, dtype="U1")
        elif f in MOTL_INT_FIELDS:
            motl[f] = np.array([int(round(float(c))) for c in col], dtype=_INT)
        else:
            motl[f] = np.array([float(c) for c in col], dtype=_FLOAT)
    return motl


def _sort_indices(motl):
    # sortrows on [motl_idx, class] (columns 1 then 2), stable
    return np.lexsort((motl["class"], motl["motl_idx"]))


def _int_width(vals):
    mx = float(np.max(np.abs(vals))) if len(vals) else 0.0
    return int(math.ceil(math.log10(mx + 1)))


def write_motl(path, motl, skip_header=False):
    """Write a motl dict to a STOPGAP STAR file, byte-faithful to sg_motl_write2."""
    if set(motl) != set(MOTL_FIELDS):
        raise ValueError("motl must have exactly the 16 STOPGAP fields")
    order = _sort_indices(motl)
    n = len(order)

    # per-field format string
    fmt = {}
    for f in MOTL_FIELDS:
        vals = np.asarray(motl[f])[order]
        if f in MOTL_CHAR_FIELDS:
            ml = max((len(str(v)) for v in vals), default=1)
            fmt[f] = f"%-{ml}s"  # %-Lc on single chars == left-justified string
        elif f in MOTL_INT_FIELDS:
            fmt[f] = f"%{_int_width(vals)}d"
        else:
            fmt[f] = f"%{_int_width(vals) + 6}.{MOTL_FLOAT_DECIMALS}f"

    sorted_vals = {f: np.asarray(motl[f])[order] for f in MOTL_FIELDS}

    with open(path, "w") as fh:
        if not skip_header:
            fh.write(f"\ndata_{MOTL_STAR_BLOCK}\n\n")
            fh.write("loop_\n")
            for f in MOTL_FIELDS:
                fh.write(f"_{f}\n")
            fh.write("\n")
        last = len(MOTL_FIELDS) - 1
        for r in range(n):
            parts = []
            for j, f in enumerate(MOTL_FIELDS):
                v = sorted_vals[f][r]
                if f in MOTL_CHAR_FIELDS:
                    s = fmt[f] % str(v)
                elif f in MOTL_INT_FIELDS:
                    s = fmt[f] % int(v)
                else:
                    s = fmt[f] % float(v)
                suffix = "" if j == 0 else ("\n" if j == last else " ")
                parts.append(" " + s + suffix)
            fh.write("".join(parts))
