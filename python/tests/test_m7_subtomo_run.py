# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b end-to-end: run the subtomo subprogram from an on-disk project (param + MRC + motl),
with resume. Functional integration of the whole M7b stack."""
import numpy as np

from stopgap_py import backend
from stopgap_py.io.mrc import write_mrc
from stopgap_py.io.motl import empty_motl, write_motl
from stopgap_py.io.params import write_params
from stopgap_py.pipeline.subtomo_run import run_subtomo, SUBTOMO_BLOCK, STAGES


def _build_project(root, box=24, n=4):
    xp = backend.xp
    ax = xp.arange(box, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    ref = (xp.exp(-((x - 12) ** 2 + (y - 11) ** 2 + (z - 13) ** 2) / 12) + 0.15 * xp.sin(x / 3))
    d = xp.sqrt((x - 12) ** 2 + (y - 12) ** 2 + (z - 12) ** 2)
    mask = (d < 9).astype(backend.FLOAT)
    ccmask = (d < 6).astype(backend.FLOAT)
    write_mrc(str(root / "ref_A.mrc"), ref); write_mrc(str(root / "ref_B.mrc"), ref)
    write_mrc(str(root / "mask.mrc"), mask); write_mrc(str(root / "ccmask.mrc"), ccmask)
    rng = np.random.default_rng(0)
    motl = empty_motl(n)
    for i in range(n):
        motl["motl_idx"][i] = i + 1; motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A" if i % 2 == 0 else "B"; motl["score"][i] = 1.0
        sub = backend.to_numpy(ref) + rng.standard_normal((box, box, box)).astype(np.float32) * 0.25
        write_mrc(str(root / f"subtomo_{i+1}.mrc"), sub.astype(np.float32))
    write_motl(str(root / "motl_1.star"), motl)
    write_params(str(root / "param.star"), SUBTOMO_BLOCK,
                 ["iteration", "angincr", "angiter"] + STAGES,
                 [{"iteration": 1, "angincr": 15, "angiter": 1,
                   "completed_ali": 0, "completed_avg": 0}])


def _paths(root):
    def f(row):
        r = str(root)
        return {
            "motl_in": f"{r}/motl_1.star", "motl_out": f"{r}/motl_2.star",
            "ref_a": f"{r}/ref_A.mrc", "ref_b": f"{r}/ref_B.mrc",
            "mask": f"{r}/mask.mrc", "ccmask": f"{r}/ccmask.mrc",
            "subtomo": lambda num: f"{r}/subtomo_{num}.mrc",
            "ref_out_a": f"{r}/out_A.mrc", "ref_out_b": f"{r}/out_B.mrc",
            "fom_out": f"{r}/fom.mrc",
        }
    return f


def test_run_subtomo_end_to_end_and_resume(tmp_path):
    _build_project(tmp_path)
    ran = run_subtomo(str(tmp_path / "param.star"), _paths(tmp_path))
    assert ran == 1
    for out in ("motl_2.star", "out_A.mrc", "out_B.mrc", "fom.mrc"):
        assert (tmp_path / out).exists(), out
    # resume: re-running does no work (job marked complete, persisted in param.star)
    assert run_subtomo(str(tmp_path / "param.star"), _paths(tmp_path)) == 0
