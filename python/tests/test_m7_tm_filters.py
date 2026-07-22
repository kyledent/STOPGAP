# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b: compose real wedge/CTF/exposure TM filters and confirm the matcher still localizes
a planted template through a missing wedge (functional; the filter *components* are
oracle-validated in M2, this checks the composition + pipeline)."""
import numpy as np

from stopgap_py import backend
from stopgap_py.tm.filters import build_tm_filters
from stopgap_py.tm.matcher import match_tomogram
from stopgap_py.tm.tiling import determine_tile_size
from stopgap_py.extract.extract_particles import extract_particles


def test_wedge_filters_and_matching():
    xp = backend.xp
    tmpl_size, tomo_box, tsp = 16, 40, 32
    ax = xp.arange(tmpl_size, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    template = (xp.exp(-((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) / 6) + 0.1 * xp.sin(x))
    mask = (xp.sqrt((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) < 7).astype(backend.FLOAT)

    # limited tilt range -> genuine missing wedge; per-tilt dose for the exposure filter
    tilts = list(range(-60, 61, 15))
    exposure = [3.5 * (i + 1) for i in range(len(tilts))]
    _g, _p, tilesize, _pad = determine_tile_size((tomo_box,) * 3, tmpl_size, tsp)

    tmpl_filt, tile_filt = build_tm_filters(
        tilts, tmpl_size, tilesize, pixelsize=1.96,
        lp_rad=6, lp_sigma=2, hp_rad=1, hp_sigma=1,
        exposure=exposure, calc_exp=True)

    # filters are valid, ifftshifted, in [0, ~1]
    tf = backend.to_numpy(tmpl_filt)
    assert tf.shape == (tmpl_size,) * 3 and np.isfinite(tf).all()
    assert backend.to_numpy(tile_filt).shape == tuple(int(t) for t in tilesize)

    # plant the template and match through the wedge filters
    g = xp.arange(tomo_box, dtype=backend.FLOAT)
    gx, gy, _ = xp.meshgrid(g, g, g, indexing="ij")
    tomo = backend.to_numpy(0.1 * xp.sin(gx / 3) + 0.1 * xp.cos(gy / 4))
    tomo[13:29, 13:29, 13:29] += backend.to_numpy(template)
    tomo = xp.asarray(tomo.astype(np.float32))

    angles = [np.array([0.0, 0.0, 0.0]), np.array([30.0, 0.0, 0.0])]
    smap, omap = match_tomogram(tomo, template, mask, tmpl_filt, tile_filt,
                                angles, tmpl_size, tsp)
    motl = extract_particles(smap, omap, np.array([[0, 30], [0, 0], [0, 0]], float),
                             threshold=0.1, d_cut=8)
    assert len(motl["motl_idx"]) >= 1
    best = int(np.argmax(motl["score"]))
    pos = (motl["orig_x"][best], motl["orig_y"][best], motl["orig_z"][best])
    assert all(abs(p - 21) <= 2 for p in pos), pos
