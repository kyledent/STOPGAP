# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level subtomogram-extraction runner (M7b) — cut particles from tomograms, from disk.

For each incomplete job in the STAR param file: read the motivelist, and for every tomogram it
references (``tomo_num``), read that tomogram once and cut a ``boxsize`` cube at each particle's
position (``extract/extract.py``: floor + edge-clamp + z-normalise), writing
``[subtomo_name]_[subtomo_num].[vol_ext]``. Resumable via the ``completed_extract`` flag. Replaces
the upstream per-core file-synchronised extraction with an in-process loop; one tomogram is held at
a time so memory stays bounded.
"""
from __future__ import annotations

import numpy as np

from ..extract.extract import extract_subtomo
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl
from ..io.params import JobLedger

EXTRACT_BLOCK = "stopgap_extract_parameters"
STAGES = ["completed_extract"]


def run_extract(param_path, paths, block=EXTRACT_BLOCK):
    """Run all incomplete extraction jobs from ``param_path``, resuming as needed.

    ``paths(row)`` returns ``{motl_in, tomogram(tomo_num), subtomo_out(subtomo_num)}``. ``boxsize``
    and ``binning`` (positions ÷ binning) come from the row. Returns the number of jobs run.
    """
    led = JobLedger(str(param_path), block, stages=STAGES)
    ran = 0
    while True:
        idx = led.next_job()
        if idx is None:
            break
        row = led.rows[idx]
        pth = paths(row)
        motl = read_motl(pth["motl_in"])
        boxsize = int(row.get("boxsize", 32))
        binning = float(row.get("binning", 1) or 1)
        n = len(motl["motl_idx"])

        written = 0
        for tnum in sorted({int(t) for t in motl["tomo_num"]}):
            tomo = read_mrc(pth["tomogram"](tnum), xp_out=True)
            for i in range(n):
                if int(motl["tomo_num"][i]) != tnum:
                    continue
                pos = np.array([motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i]]) / binning
                sub = extract_subtomo(tomo, pos, boxsize)
                write_mrc(pth["subtomo_out"](int(motl["subtomo_num"][i])), sub)
                written += 1
            del tomo
        led.complete(idx, "completed_extract")
        ran += 1
    return ran
