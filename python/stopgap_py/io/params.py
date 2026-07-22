# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""STAR parameter files + a resumable job ledger.

A STOPGAP job is driven by a STAR ``loop_`` param file whose **rows are the job queue**:
each row carries per-stage completion flags (``completed_ali`` / ``completed_p_avg`` /
``completed_f_avg`` for subtomo; ``completed_p_tm`` / ``completed_final_tm`` for TM).
Re-running resumes from the first incomplete row (``update_*_param.m`` semantics).

:class:`JobLedger` reproduces that in-process: load the rows, hand out the next incomplete
job, mark stages complete, and rewrite the param file so an interrupted run resumes. This
replaces the filesystem touch-file/lock coordination for a single-process driver.
"""
from __future__ import annotations

from .star import columns


def _coerce(v):
    """Auto-type a STAR token: int, float, or leave as string."""
    try:
        i = int(v)
        return i
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def read_params(path, block=None):
    """Read a param STAR loop → (fields, rows) with rows as auto-typed dicts."""
    fields, cols = columns(path, block)
    n = len(next(iter(cols.values()))) if cols else 0
    rows = [{f: _coerce(cols[f][r]) for f in fields} for r in range(n)]
    return fields, rows


def write_params(path, block, fields, rows):
    """Write rows back to a STAR ``loop_`` block (fixed field order)."""
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v)

    with open(path, "w") as fh:
        fh.write(f"\ndata_{block}\n\n loop_\n")
        for f in fields:
            fh.write(f"_{f}\n")
        for row in rows:
            fh.write(" " + "  ".join(fmt(row[f]) for f in fields) + "\n")


class JobLedger:
    """Resumable per-row, per-stage job queue over a STAR param file.

    ``stages`` is the ordered list of completion-flag field names (a row is *done* when its
    final stage flag is truthy). ``next_job`` returns the first not-done row; ``complete``
    sets a stage flag and (optionally) rewrites the file so a restart resumes.
    """

    def __init__(self, path, block=None, stages=("completed_f_avg",)):
        self.path = str(path)
        self.stages = list(stages)
        self.fields, self.rows = read_params(self.path, block)
        self.block = block
        # ensure the stage flags exist (default 0)
        for st in self.stages:
            if st not in self.fields:
                self.fields.append(st)
                for row in self.rows:
                    row.setdefault(st, 0)

    def _done(self, row):
        return bool(int(row.get(self.stages[-1], 0)))

    def next_job(self):
        """Index of the first not-done row, or ``None`` if all complete."""
        for i, row in enumerate(self.rows):
            if not self._done(row):
                return i
        return None

    def stage_done(self, idx, stage):
        return bool(int(self.rows[idx].get(stage, 0)))

    def complete(self, idx, stage, write=True):
        """Mark ``rows[idx]``'s ``stage`` complete; rewrite the param file if ``write``."""
        if stage not in self.stages:
            raise ValueError(f"{stage!r} not in stages {self.stages}")
        self.rows[idx][stage] = 1
        if write:
            self.flush()

    def flush(self):
        write_params(self.path, self.block, self.fields, self.rows)

    def pending(self):
        """List of indices of not-done rows."""
        return [i for i, row in enumerate(self.rows) if not self._done(row)]
