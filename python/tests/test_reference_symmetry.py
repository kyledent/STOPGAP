# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Averages are written unsymmetrised, so the runners must symmetrise what they load. An alignment
against a C1 reference still runs and still gives an FSC, so check the volumes themselves."""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.geom.symmetry import symmetrize_volume
from stopgap_py.io.motl import empty_motl, write_motl
from stopgap_py.io.mrc import read_mrc, write_mrc
from stopgap_py.io.params import write_params
from stopgap_py.pipeline import subtomo_run, tm_run, vmap_run

tn, N = backend.to_numpy, 24


class _Stop(Exception):
    pass


def _volume(seed):
    ax = np.arange(N) - N // 2
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    c = np.random.default_rng(seed).uniform(-5, 5, (5, 3))
    return sum(np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - d) ** 2) / 6) for a, b, d in c).astype(np.float32)


def _project(root, block, stages, **row):
    for k, v in {"ref_A": _volume(1), "ref_B": _volume(2), "mask": np.ones((N,) * 3, np.float32),
                 "sub": _volume(3)}.items():
        write_mrc(str(root / f"{k}.mrc"), v)
    motl = empty_motl(1)
    motl["motl_idx"][0] = motl["subtomo_num"][0] = motl["class"][0] = 1
    motl["halfset"][0] = "A"
    write_motl(str(root / "motl.star"), motl)
    row = {"iteration": 1, **row, **{s: 0 for s in stages}}
    write_params(str(root / "param.star"), block, list(row), [row])
    f = lambda n: str(root / n)
    return lambda _: {"motl_in": f("motl.star"), "ref_a": f("ref_A.mrc"), "ref_b": f("ref_B.mrc"), "ref": f("ref_A.mrc"),
                      "template": f("ref_A.mrc"), "tomogram": f("sub.mrc"), "mask": f("mask.mrc"), "ccmask": f("mask.mrc"),
                      "anglist": f("none.csv"), "subtomo": lambda n: f("sub.mrc"),
                      "class_ref_in": lambda c, h: f(f"ref_{h}.mrc" if c == 1 else "absent.mrc")}


def _sixfold(v):
    """Correlation of a volume with itself turned by 60 degrees about z, inside the box's sphere."""
    ax = np.arange(N) - N // 2
    r = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    return np.corrcoef(tn(v)[r < 9], tn(rotate_vol(v, (60.0, 0.0, 0.0)))[r < 9])[0, 1]


def _capture(monkeypatch, module, name, position):
    got = {}

    def fake(*args, **kw):
        got["v"] = args[position]
        raise _Stop
    monkeypatch.setattr(module, name, fake)
    return got


def _expected(root, h, sym):
    raw = read_mrc(str(root / f"ref_{h}.mrc"), xp_out=True)
    out = tn(symmetrize_volume(raw, sym))
    assert np.abs(out - tn(raw)).max() > 0.1               # the test volume is not already symmetric
    return out


@pytest.mark.parametrize("mode,func", [("ali_singleref", "align_iteration"),
                                       ("ali_multiref", "align_iteration_multi")])
def test_alignment_references_are_symmetrised(tmp_path, monkeypatch, mode, func):
    paths = _project(tmp_path, subtomo_run.SUBTOMO_BLOCK, subtomo_run.STAGES, symmetry="C6", subtomo_mode=mode)
    got = _capture(monkeypatch, subtomo_run, func, 2)
    with pytest.raises(_Stop):
        subtomo_run.run_subtomo(str(tmp_path / "param.star"), paths)
    refs = got["v"] if func == "align_iteration" else got["v"][1]
    for h in "AB":
        assert _sixfold(read_mrc(str(tmp_path / f"ref_{h}.mrc"))) < 0.8 < 0.98 < _sixfold(refs[h])


def test_c1_references_are_untouched(tmp_path, monkeypatch):
    paths = _project(tmp_path, subtomo_run.SUBTOMO_BLOCK, subtomo_run.STAGES, subtomo_mode="ali_singleref")
    got = _capture(monkeypatch, subtomo_run, "align_iteration", 2)
    with pytest.raises(_Stop):
        subtomo_run.run_subtomo(str(tmp_path / "param.star"), paths)
    assert _sixfold(got["v"]["A"]) < 0.9                       # 0.83 here; a symmetrised one is > 0.98


def test_variance_map_reference_is_symmetrised(tmp_path, monkeypatch):
    paths = _project(tmp_path, vmap_run.VMAP_BLOCK, vmap_run.STAGES, symmetry="C6")
    got = _capture(monkeypatch, vmap_run, "accumulate_vmap_particle", 1)
    with pytest.raises(_Stop):
        vmap_run.run_vmap(str(tmp_path / "param.star"), paths)
    np.testing.assert_allclose(np.fft.ifftn(tn(got["v"])).real, _expected(tmp_path, "A", "C6"), atol=1e-5)


def test_matching_template_is_symmetrised(tmp_path, monkeypatch):
    paths = _project(tmp_path, tm_run.TM_BLOCK, tm_run.STAGES, symmetry="C6")
    np.savetxt(str(tmp_path / "none.csv"), np.zeros((2, 3)), delimiter=",")
    got = _capture(monkeypatch, tm_run, "match_tomogram", 1)
    with pytest.raises(_Stop):
        tm_run.run_tm(str(tmp_path / "param.star"), paths)
    np.testing.assert_allclose(tn(got["v"]), _expected(tmp_path, "A", "C6"), atol=1e-6)
