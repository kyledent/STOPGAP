# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI: the command tree builds, ready leaves work, and pending runners fail cleanly (exit 2)."""
import numpy as np
import pytest

from stopgap_py.cli import build_parser, main
from stopgap_py.geom.euler import euler2matrix
from stopgap_py.io.emclarity import CLASS, HALF_SET, POSITION, ROTATION, SCORE, STRIDE

sio = pytest.importorskip("scipy.io")


def test_parser_has_all_tasks_and_utilities():
    p = build_parser()
    # the subcommands registered on the top-level parser
    choices = p._subparsers._group_actions[0].choices
    for cmd in ("run", "subtomo", "tm", "extract", "pca", "vmap", "tube_ps",
                "import", "mask", "fsc", "motl", "angles", "wedgelist"):
        assert cmd in choices


def test_version_ok(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert "stopgap_py" in capsys.readouterr().out


def test_mask_sphere(tmp_path):
    from stopgap_py.io.mrc import read_mrc
    out = str(tmp_path / "sph.mrc")
    assert main(["mask", "sphere", "--box", "32", "--radius", "8", "--sigma", "2", "-o", out]) == 0
    v = np.asarray(read_mrc(out))
    assert v.shape == (32, 32, 32)
    assert v[16, 16, 16] == pytest.approx(1.0)        # unit core
    assert v[0, 0, 0] < 1e-3                           # tapered to ~0 at the corner


def test_import_emclarity_then_motl_info(tmp_path, capsys):
    # a tiny synthetic subTomoMeta with two active + one IGNORE particle
    def row(pos, R, half, cls=1):
        r = np.zeros(STRIDE)
        r[POSITION] = pos; r[ROTATION] = R.flatten(order="F")
        r[HALF_SET] = half; r[SCORE] = 0.5; r[CLASS] = cls
        return r
    rows = np.array([row([1, 2, 3], euler2matrix(10, 20, 30), 1),
                     row([4, 5, 6], euler2matrix(40, 50, 60), 2),
                     row([0, 0, 0], np.eye(3), 1, -9999)])
    mat = str(tmp_path / "m.mat")
    sio.savemat(mat, {"subTomoMeta": {"cycle001": {"Avg_geometry": {"t1": rows}}}})
    out = str(tmp_path / "motl.star")
    assert main(["import", "emclarity", mat, "-o", out]) == 0
    assert "2 particles" in capsys.readouterr().out          # IGNORE culled
    assert main(["motl", "info", out]) == 0
    assert "2 entries" in capsys.readouterr().out


def test_angles_writes_csv(tmp_path):
    out = str(tmp_path / "ang.csv")
    assert main(["angles", "--angincr", "30", "--angiter", "1", "-o", out]) == 0
    arr = np.loadtxt(out, delimiter=",")
    assert arr.ndim == 2 and arr.shape[1] == 3


def test_pending_runner_exits_2(tmp_path, capsys):
    assert main(["extract", "run", str(tmp_path / "x.star")]) == 2
    assert "no runner yet" in capsys.readouterr().err
