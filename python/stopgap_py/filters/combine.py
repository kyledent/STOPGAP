# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Combined filter assembly — faithful port of generate_tm_filters.m.

The **template/reference** filter degrades the reference to match the data:
``tmpl_filt = bin_wedge * bpf [* exp_filt] [* ctf_filt]``. The **tile/particle** filter
only whitens to the same band + missing wedge: ``tile_filt = tile_bin_wedge * tile_bpf``.
All operands are in the ifftshifted (FFT) layout.
"""
from __future__ import annotations

from .. import backend


def template_filter(bin_wedge, bpf, exp_filt=None, ctf_filt=None):
    """Assemble the template/reference filter (wedge x bpf [x exposure] [x ctf])."""
    xp = backend.xp
    f = xp.asarray(bin_wedge, dtype=backend.FLOAT) * xp.asarray(bpf, dtype=backend.FLOAT)
    if exp_filt is not None:
        f = f * xp.asarray(exp_filt, dtype=backend.FLOAT)
    if ctf_filt is not None:
        f = f * xp.asarray(ctf_filt, dtype=backend.FLOAT)
    return f.astype(backend.FLOAT)


def tile_filter(tile_bin_wedge, tile_bpf):
    """Assemble the tile/particle filter (wedge x bpf)."""
    xp = backend.xp
    return (xp.asarray(tile_bin_wedge, dtype=backend.FLOAT)
            * xp.asarray(tile_bpf, dtype=backend.FLOAT)).astype(backend.FLOAT)
