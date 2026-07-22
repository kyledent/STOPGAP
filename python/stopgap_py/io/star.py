# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Minimal STAR loop I/O — the shared substrate of motl / wedgelist / template lists.

Faithful to ``stopgap_star_read.m`` in the ways that matter for parsing: **loop-type
blocks only**, ``#`` comments stripped everywhere, a named ``data_<block>`` selected,
``_<field>`` header lines, whitespace-split data rows. Values are returned as raw
strings; typed readers (motl, wedgelist) coerce them.
"""
from __future__ import annotations


def _uncomment(line: str) -> str:
    return line.split("#", 1)[0]


def read_star_loop(path, block=None):
    """Read a STAR ``loop_`` block → ``(fields, rows)``.

    ``fields`` is the list of field names (without the leading ``_``); ``rows`` is a
    list of token-lists (strings). If ``block`` is given, the matching ``data_<block>``
    is selected; otherwise the first data block is used.
    """
    with open(path, "r") as fh:
        lines = [_uncomment(ln) for ln in fh]
    n = len(lines)

    i = 0
    if block is not None:
        target = f"data_{block}"
        while i < n and lines[i].strip() != target:
            i += 1
        if i == n:
            raise ValueError(f"no {target} block in {path}")
    else:
        while i < n and not lines[i].strip().startswith("data_"):
            i += 1
        if i == n:
            raise ValueError(f"no data_ block in {path}")

    while i < n and lines[i].strip() != "loop_":
        i += 1
    if i == n:
        raise ValueError(f"no loop_ in block of {path}")
    i += 1

    fields = []
    while i < n and lines[i].strip().startswith("_"):
        fields.append(lines[i].strip()[1:].split()[0])
        i += 1

    rows = []
    for ln in lines[i:]:
        toks = ln.split()
        if not toks:
            continue
        if toks[0].startswith("data_"):  # next block ends this loop
            break
        rows.append(toks)
    return fields, rows


def columns(path, block=None):
    """Read a loop block → ``dict`` of ``field -> list[str]`` (column-major)."""
    fields, rows = read_star_loop(path, block)
    cols = {f: [] for f in fields}
    for r in rows:
        if len(r) != len(fields):
            raise ValueError(f"row has {len(r)} cols, expected {len(fields)}: {r}")
        for f, v in zip(fields, r):
            cols[f].append(v)
    return fields, cols
