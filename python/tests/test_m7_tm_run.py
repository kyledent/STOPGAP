# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b end-to-end: run the template-matching subprogram from an on-disk project."""
import numpy as np

from stopgap_py import backend
from stopgap_py.io.mrc import read_mrc, write_mrc
from stopgap_py.io.motl import read_motl
from stopgap_py.io.params import write_params
from stopgap_py.pipeline.tm_run import run_tm, TM_BLOCK, STAGES


def _build(root, tomo_box=40, tmpl=16):
    xp = backend.xp
    ax = xp.arange(tmpl, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    template = (xp.exp(-((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) / 6) + 0.1 * xp.sin(x))
    d = xp.sqrt((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2)
    mask = (d < 7).astype(backend.FLOAT)
    write_mrc(str(root / "template.mrc"), template)
    write_mrc(str(root / "mask.mrc"), mask)
    # tomogram = background + planted template at 13:29 (0-based), centre ~20
    gax = xp.arange(tomo_box, dtype=backend.FLOAT)
    gx, gy, _ = xp.meshgrid(gax, gax, gax, indexing="ij")
    tomo = (0.1 * xp.sin(gx / 3) + 0.1 * xp.cos(gy / 4)).astype(backend.FLOAT)
    tomo = backend.to_numpy(tomo)
    tomo[13:29, 13:29, 13:29] += backend.to_numpy(template)
    write_mrc(str(root / "tomo.mrc"), tomo.astype(np.float32))
    # angle list: a few orientations incl. identity
    np.savetxt(str(root / "angles.csv"),
               np.array([[0, 0, 0], [30, 0, 0], [12, 37, 84]], dtype=float), delimiter=",")
    write_params(str(root / "param.star"), TM_BLOCK,
                 ["tomo_num", "tilesize", "threshold", "d_cut"] + STAGES,
                 [{"tomo_num": 1, "tilesize": 32, "threshold": 0.3, "d_cut": 8,
                   "completed_tm": 0}])


def _paths(root):
    r = str(root)
    def f(row):
        return {"tomogram": f"{r}/tomo.mrc", "template": f"{r}/template.mrc",
                "mask": f"{r}/mask.mrc", "anglist": f"{r}/angles.csv",
                "smap_out": f"{r}/smap.mrc", "omap_out": f"{r}/omap.mrc",
                "motl_out": f"{r}/picks.star"}
    return f


def test_run_tm_end_to_end_and_resume(tmp_path):
    _build(tmp_path)
    assert run_tm(str(tmp_path / "param.star"), _paths(tmp_path)) == 1
    for out in ("smap.mrc", "omap.mrc", "picks.star"):
        assert (tmp_path / out).exists(), out
    # a particle was picked near the planted template centre (~20,20,20), 1-based
    motl = read_motl(str(tmp_path / "picks.star"))
    assert len(motl["motl_idx"]) >= 1
    best = int(np.argmax(motl["score"]))
    pos = (motl["orig_x"][best], motl["orig_y"][best], motl["orig_z"][best])
    assert all(abs(p - 21) <= 2 for p in pos), pos    # 1-based centre ~21
    # resume: re-run does no work
    assert run_tm(str(tmp_path / "param.star"), _paths(tmp_path)) == 0
