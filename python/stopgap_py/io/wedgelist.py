# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Wedge-list I/O — faithful port of sg_wedgelist_read (compact mode).

The wedgelist STAR block ``data_stopgap_wedgelist`` has **one row per (tomo, tilt)**.
Compact mode (the default) groups rows by ``tomo_num`` into one entry per tomogram:
per-tomo scalar fields taken from the first row, per-tilt fields collected into arrays,
and a synthesised ``defocus`` = column-stack of ``(defocus1, defocus2, astig_ang)``.

Returned as a list of dicts (one per tomogram); scalar fields are Python floats, array
fields are float32 numpy arrays, ``defocus`` is an ``(n_tilt, 3)`` array when the three
component columns are present.
"""
from __future__ import annotations

import numpy as np

from .star import columns

WEDGE_BLOCK = "stopgap_wedgelist"

# field name -> 'single' (per-tomo scalar) | 'array' (per-tilt)
WEDGE_FIELD_KIND = {
    "tomo_num": "single", "pixelsize": "single",
    "tomo_x": "single", "tomo_y": "single", "tomo_z": "single",
    "z_shift": "single",
    "tilt_angle": "array", "defocus": "array",
    "defocus1": "array", "defocus2": "array", "astig_ang": "array",
    "pshift": "array", "exposure": "array",
    "voltage": "single", "amp_contrast": "single", "cs": "single",
}


def read_wedgelist(path, mode="compact"):
    """Read a wedgelist STAR → list of per-tomogram dicts (compact) or per-row (full)."""
    fields, cols = columns(path, WEDGE_BLOCK)
    fcol = {f: np.array([float(v) for v in cols[f]], dtype=np.float32) for f in fields}
    n = len(next(iter(fcol.values()))) if fcol else 0

    if mode == "full":
        return [{f: fcol[f][r] for f in fields} for r in range(n)]
    if mode != "compact":
        raise ValueError("mode must be 'compact' or 'full'")

    tomo_num = fcol["tomo_num"]
    out = []
    for t in np.unique(tomo_num):
        idx = np.where(tomo_num == t)[0]
        entry = {}
        for f in fields:
            kind = WEDGE_FIELD_KIND.get(f, "array")
            if kind == "single":
                entry[f] = float(fcol[f][idx[0]])
            else:
                entry[f] = fcol[f][idx]
        if all(k in fcol for k in ("defocus1", "defocus2", "astig_ang")):
            entry["defocus"] = np.column_stack(
                [fcol["defocus1"][idx], fcol["defocus2"][idx], fcol["astig_ang"][idx]]
            ).astype(np.float32)
        out.append(entry)
    return out
