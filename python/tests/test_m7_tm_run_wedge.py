# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b: run_tm builds real missing-wedge filters from a wedge list on disk."""
import numpy as np

from stopgap_py import backend
from stopgap_py.io.mrc import write_mrc
from stopgap_py.io.motl import read_motl
from stopgap_py.io.params import write_params
from stopgap_py.pipeline.tm_run import run_tm, TM_BLOCK, STAGES


def _write_wedgelist(path, tilts, expo):
    lines = ["", "data_stopgap_wedgelist", "", "loop_"]
    fields = ["tomo_num", "pixelsize", "tomo_x", "tomo_y", "tomo_z", "z_shift",
              "tilt_angle", "defocus1", "defocus2", "astig_ang", "pshift", "exposure",
              "voltage", "amp_contrast", "cs"]
    lines += [f"_{f}" for f in fields]
    for t, e in zip(tilts, expo):
        lines.append(f" 1 1.96 40 40 40 0 {t} 30000 29000 0 0 {e} 300 0.07 2.7")
    open(path, "w").write("\n".join(lines) + "\n")


def _build(root):
    xp = backend.xp
    ax = xp.arange(16, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    tmpl = (xp.exp(-((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) / 6) + 0.1 * xp.sin(x))
    write_mrc(str(root / "template.mrc"), tmpl)
    write_mrc(str(root / "mask.mrc"),
              (xp.sqrt((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) < 7).astype(backend.FLOAT))
    g = xp.arange(40, dtype=backend.FLOAT)
    gx, gy, _ = xp.meshgrid(g, g, g, indexing="ij")
    tomo = backend.to_numpy(0.1 * xp.sin(gx / 3) + 0.1 * xp.cos(gy / 4))
    tomo[13:29, 13:29, 13:29] += backend.to_numpy(tmpl)
    write_mrc(str(root / "tomo.mrc"), tomo.astype(np.float32))
    np.savetxt(str(root / "angles.csv"), np.array([[0, 0, 0], [30, 0, 0]], float), delimiter=",")
    tilts = list(range(-60, 61, 15))
    _write_wedgelist(str(root / "wedge.star"), tilts, [3.5 * (i + 1) for i in range(len(tilts))])
    write_params(str(root / "param.star"), TM_BLOCK,
                 ["tomo_num", "tilesize", "threshold", "d_cut", "calc_exp", "lp_rad"] + STAGES,
                 [{"tomo_num": 1, "tilesize": 32, "threshold": 0.1, "d_cut": 8,
                   "calc_exp": 1, "lp_rad": 6, "completed_tm": 0}])


def test_run_tm_with_wedgelist(tmp_path):
    _build(tmp_path)
    r = str(tmp_path)
    def paths(row):
        return {"tomogram": f"{r}/tomo.mrc", "template": f"{r}/template.mrc",
                "mask": f"{r}/mask.mrc", "anglist": f"{r}/angles.csv",
                "wedgelist": f"{r}/wedge.star",
                "smap_out": f"{r}/smap.mrc", "omap_out": f"{r}/omap.mrc",
                "motl_out": f"{r}/picks.star"}
    assert run_tm(str(tmp_path / "param.star"), paths) == 1
    motl = read_motl(f"{r}/picks.star")
    best = int(np.argmax(motl["score"]))
    pos = (motl["orig_x"][best], motl["orig_y"][best], motl["orig_z"][best])
    assert all(abs(p - 21) <= 2 for p in pos), pos          # found through the real wedge filters
