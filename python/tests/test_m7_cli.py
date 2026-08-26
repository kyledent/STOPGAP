# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b: the CLI dispatches to the TM runner and runs a job from the default layout."""
import numpy as np

from stopgap_py import backend, cli
from stopgap_py.io.mrc import write_mrc
from stopgap_py.io.motl import read_motl
from stopgap_py.io.params import write_params
from stopgap_py.pipeline.tm_run import TM_BLOCK, STAGES


def _project(root):
    xp = backend.xp
    for d in ("tomo", "tmpl", "masks", "lists", "maps"):
        (root / d).mkdir()
    ax = xp.arange(16, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    tmpl = (xp.exp(-((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) / 6) + 0.1 * xp.sin(x))
    d = xp.sqrt((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2)
    write_mrc(str(root / "tmpl" / "template.mrc"), tmpl)
    write_mrc(str(root / "masks" / "mask.mrc"), (d < 7).astype(backend.FLOAT))
    g = xp.arange(40, dtype=backend.FLOAT)
    gx, gy, _ = xp.meshgrid(g, g, g, indexing="ij")
    tomo = backend.to_numpy(0.1 * xp.sin(gx / 3) + 0.1 * xp.cos(gy / 4))
    tomo[13:29, 13:29, 13:29] += backend.to_numpy(tmpl)
    write_mrc(str(root / "tomo" / "1.mrc"), tomo.astype(np.float32))
    np.savetxt(str(root / "lists" / "angles.csv"),
               np.array([[0, 0, 0], [30, 0, 0]], dtype=float), delimiter=",")
    write_params(str(root / "param.star"), TM_BLOCK,
                 ["tomo_num", "tmpl_name", "mask_name", "anglist_name", "smap_name",
                  "omap_name", "motl_name", "tilesize", "threshold", "d_cut"] + STAGES,
                 [{"tomo_num": 1, "tmpl_name": "template", "mask_name": "mask",
                   "anglist_name": "angles", "smap_name": "smap", "omap_name": "omap",
                   "motl_name": "picks", "tilesize": 32, "threshold": 0.3, "d_cut": 8,
                   "completed_tm": 0}])


def test_cli_runs_tm(tmp_path, capsys):
    _project(tmp_path)
    rc = cli.main(["tm", "run", str(tmp_path / "param.star"), str(tmp_path)])
    assert rc == 0
    assert "ran 1 job" in capsys.readouterr().out
    motl = read_motl(str(tmp_path / "lists" / "picks_1.star"))
    assert len(motl["motl_idx"]) >= 1
    # dispatch by STAR block name works too
    assert cli.main(["run", str(tmp_path / "param.star"), str(tmp_path)]) == 0  # resumes: 0 jobs
