# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Filters of a subtomogram run: what the parameter row and the wedge list ask for is what gets applied."""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.cli import _default_paths, main
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.filters.ctf import generate_ctf_3d, scaled_1d_ctf
from stopgap_py.filters.exposure import generate_exposure_filter
from stopgap_py.filters.wedge import generate_wedge_slices
from stopgap_py.geom.grids import frequency_array
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl, read_motl, write_motl
from stopgap_py.io.mrc import read_mrc, write_mrc
from stopgap_py.io.params import write_params
from stopgap_py.pipeline import subtomo_run, tm_run
from stopgap_py.subtomo.filters import WedgeFilters, alignment_bandpass

tn, N = backend.to_numpy, 24
TILTS = np.arange(-60.0, 61.0, 12.0)


def _entry(num=1, tilts=TILTS, **kw):
    k = len(tilts)
    return {"tomo_num": num, "pixelsize": 2.0, "tomo_x": 400, "tomo_y": 400, "tomo_z": 200, "tilt_angle": np.asarray(tilts),
            "defocus": np.column_stack([np.linspace(2, 3, k), np.linspace(2.2, 3.2, k), np.zeros(k)]),
            "exposure": 3.0 * np.arange(1, k + 1), "pshift": np.zeros(k), "voltage": 300.0, "amp_contrast": 0.07,
            "cs": 2.7, **kw}


def _motl(n, tomo=1):
    m = empty_motl(n)
    m["motl_idx"][:] = m["subtomo_num"][:] = np.arange(1, n + 1)
    m["tomo_num"][:], m["score"][:] = tomo, 1.0
    m["halfset"][:] = np.resize(np.array(["A", "B"], dtype=object), n)
    return m


def test_reference_filter_is_wedge_times_exposure_times_ctf():
    """Against the slice filters that are checked against STOPGAP's own output."""
    e, px = _entry(), 4.0
    w = generate_wedge_slices(N, list(TILTS), shift=False)
    freq = frequency_array((N,) * 3, px)
    exp = tn(generate_exposure_filter(N, w["slice_idx"], w["wedge_weight"], freq, e["exposure"]))
    c, f1 = scaled_1d_ctf(e["defocus"][:, :2].mean(axis=1), 0.07, 2.7, 300, px, 400, N)
    ctf = tn(generate_ctf_3d(N, w["slice_idx"], w["wedge_weight"], freq, c, f1))
    f = WedgeFilters([e], N, binning=2)
    np.testing.assert_allclose(tn(f.particle_filter(1)), tn(w["bin_wedge"]))
    np.testing.assert_allclose(tn(f.reference_filter(1)), tn(w["bin_wedge"]) * exp * ctf, atol=2e-5)
    plain = WedgeFilters([e], N, binning=2, calc_exp=False, calc_ctf=False)
    np.testing.assert_allclose(tn(plain.reference_filter(1)), tn(w["bin_wedge"]))


def test_columns_missing_from_the_wedge_list_are_not_used():
    e = _entry()
    del e["defocus"], e["exposure"]
    f = WedgeFilters([e], N)
    assert not f.calc_ctf and not f.calc_exp
    assert set(np.unique(tn(f.reference_filter(1)))) == {0.0, 1.0}


def test_local_defocus_is_the_depth_along_the_beam_in_micrometres():
    f, e = WedgeFilters([_entry(tilts=[0.0, 90.0, 30.0], defocus=np.full((3, 1), 3.0))], N, binning=4), None
    e = f.entries[0]                                                                  # 8 Å per voxel
    np.testing.assert_allclose(f.local_defocus(e, (0, 50, 0)), 3.0)                   # along the tilt axis: none
    np.testing.assert_allclose(f.local_defocus(e, (0, 0, 100)), 3 - 0.08 * np.array([1, 0, np.cos(np.pi / 6)]), atol=1e-12)
    np.testing.assert_allclose(f.local_defocus(e, (100, 0, 0)), 3 + 0.08 * np.array([0, 1, 0.5]), atol=1e-12)


def test_bound_filters_follow_position_and_tomogram():
    f = WedgeFilters([_entry(1), _entry(2, tilts=np.arange(-40.0, 41.0, 8.0))], N, binning=8)
    m = _motl(4)
    m["tomo_num"][:] = [1, 1, 2, 2]
    m["orig_z"][:] = [0, 400, 0, 0]
    b, centred = f.bind(m), f.bind(m, centred=True)
    got = [tn(b.reference(m, i)) for i in range(4)]
    assert np.abs(got[0] - got[1]).max() > 0.05                                       # 400 voxels of depth apart
    np.testing.assert_array_equal(got[2], got[3])
    assert (tn(b.particle(m, 0)) > 0).sum() > (tn(b.particle(m, 2)) > 0).sum()        # 60 against 40 degrees
    np.testing.assert_allclose(np.fft.fftshift(got[1]), tn(centred.reference(m, 1)), atol=1e-6)


def test_bandpass_of_a_row():
    np.testing.assert_allclose(tn(alignment_bandpass({"lp_rad": 6, "lp_sigma": 2, "hp_rad": 1, "hp_sigma": 2}, N)),
                               tn(bandpass_3d(N, 6, 2, 1, 2)))
    assert np.all(tn(alignment_bandpass({}, N)) == 1)
    b = tn(alignment_bandpass({"lp_rad": 0, "hp_rad": 1}, N))
    assert b[0, 0, N // 2] == pytest.approx(1) and b[0, 0, 0] == 0                    # 0 means no low-pass


def _project(root, wedge=TILTS, n=4, **row):
    """STOPGAP's folder layout, particles in tomogram 7 made with its missing wedge."""
    for d in ("lists", "ref", "masks", "subtomograms"):
        (root / d).mkdir()
    ax = np.arange(N) - N // 2
    r = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    c = np.random.default_rng(0).uniform(-5, 5, (10, 3))
    truth = sum(np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - d) ** 2) / 3) for a, b, d in c).astype(np.float32)
    rng, m = np.random.default_rng(1), _motl(n, tomo=7)
    f = np.fft.ifftshift(tn(generate_wedge_slices(N, list(wedge))["bin_wedge"]))
    for i in range(n):
        pose = (40.0 * i, 70.0, 20.0 + 30 * i)
        m["phi"][i], m["psi"][i], m["the"][i] = pose[0], pose[1], pose[2] - 5
        v = tn(rotate_vol(truth, pose)) + 0.1 * rng.standard_normal(truth.shape)
        write_mrc(str(root / "subtomograms" / f"subtomo_{i + 1}.mrc"),
                  np.fft.ifftn(np.fft.fftn(v) * f).real.astype(np.float32))
    write_motl(str(root / "lists" / "allmotl_1.star"), m)
    for h in "AB":
        write_mrc(str(root / "ref" / f"ref_{h}_1.mrc"), (truth + 0.05 * rng.standard_normal(truth.shape)).astype(np.float32))
    write_mrc(str(root / "masks" / "mask.mrc"), np.clip(10 - r, 0, 1).astype(np.float32))
    write_mrc(str(root / "masks" / "ccmask.mrc"), (r < 4).astype(np.float32))
    assert main(["wedgelist", "build", "--tomo-num", "7", "--pixelsize", "2", "--tomo-x", "64", "--tomo-y", "64", "--tomo-z", "64",
                 "--tilt-start", str(wedge[0]), "--tilt-end", str(wedge[-1]), "--tilt-step", str(wedge[1] - wedge[0]),
                 "-o", str(root / "lists" / "wedgelist.star")]) == 0
    row = {"iteration": 1, "angincr": 5, "angiter": 1, "phi_angincr": 5, "phi_angiter": 1, **row,
           **{s: 0 for s in subtomo_run.STAGES}}
    write_params(str(root / "p.star"), subtomo_run.SUBTOMO_BLOCK, list(row), [row])
    return truth


def _run(root):
    return subtomo_run.run_subtomo(str(root / "p.star"), _default_paths("subtomo", str(root)))


@pytest.mark.parametrize("mode", ["ali_singleref", "ali_multiclass"])
def test_wedge_list_and_bandpass_reach_the_run(tmp_path, monkeypatch, mode):
    truth = _project(tmp_path, wedgelist_name="wedgelist.star", lp_rad=7, hp_rad=1, subtomo_mode=mode)
    if mode == "ali_multiclass":
        for h in "AB":
            write_mrc(str(tmp_path / "ref" / f"ref_class1_{h}_1.mrc"), truth)
        m = read_motl(str(tmp_path / "lists" / "allmotl_1.star"))
        m["class"][:] = 1
        write_motl(str(tmp_path / "lists" / "allmotl_1.star"), m)
    seen = {}
    for name in ("align_iteration", "align_iteration_multi", "average_iteration", "average_iteration_multi"):
        real = getattr(subtomo_run, name)
        monkeypatch.setattr(subtomo_run, name, lambda *a, _r=real, _n=name, **k: (seen.setdefault(_n, a), _r(*a, **k))[1])
    assert _run(tmp_path) == 1
    ali, avg = (seen[f"{k}_iteration" + ("_multi" if mode == "ali_multiclass" else "")] for k in ("align", "average"))
    wedge = tn(generate_wedge_slices(N, list(TILTS))["bin_wedge"])
    rfilt, pfilt, bpf = ali[5:8]
    np.testing.assert_allclose(np.fft.fftshift(tn(rfilt(ali[0], 0))), wedge, atol=1e-6)
    np.testing.assert_allclose(np.fft.fftshift(tn(pfilt(ali[0], 0))), wedge, atol=1e-6)
    np.testing.assert_allclose(tn(bpf), tn(bandpass_3d(N, 7, 3, 1, 3)))
    np.testing.assert_allclose(tn(avg[4](avg[0], 0)), wedge, atol=1e-6)
    assert tn(avg[7])[0, 0, 8] == pytest.approx(1)                 # the average keeps what lp_rad = 7 removed
    motl = read_motl(str(tmp_path / "lists" / "allmotl_2.star"))
    np.testing.assert_allclose(motl["the"], [20, 50, 80, 110], atol=1e-3)
    if mode == "ali_singleref":
        out = read_mrc(str(tmp_path / "ref" / "ref_2.mrc"))
        assert np.corrcoef(tn(out).ravel(), truth.ravel())[0, 1] > 0.8


def test_run_without_a_wedge_list_says_so(tmp_path, capsys):
    _project(tmp_path, wedgelist_name="none")
    _run(tmp_path)
    assert "missing wedge is not accounted for" in capsys.readouterr().err


def test_tomogram_missing_from_the_wedge_list_stops_the_run(tmp_path):
    _project(tmp_path, wedgelist_name="wedgelist")
    p = tmp_path / "lists" / "allmotl_1.star"
    m = read_motl(str(p))
    m["tomo_num"][1] = 9
    write_motl(str(p), m)
    with pytest.raises(ValueError, match="tomogram 9 is not in the wedge list"):
        _run(tmp_path)


def test_unsupported_parameters_stop_the_run(tmp_path):
    _project(tmp_path, score_weight=0.01, search_mode="shc")
    with pytest.raises(ValueError, match="search_mode = shc, score_weight = 0.01"):
        _run(tmp_path)
    subtomo_run.check_supported({"search_mode": "hc", "score_weight": 1, "subset": 100, "rot_mode": "linear",
                                 "temperature": 0, "ali_reffilter_name": "none", "scoring_fcn": "flcf"})


def test_parsed_parameters_reach_the_file_and_the_paths(tmp_path):
    out = str(tmp_path / "s.star")
    assert main(["subtomo", "parse", "-o", out, "--motl-name", "m", "--ref-name", "r", "--mask-name", "k", "--wedgelist-name", "w",
                 "--lp-rad", "9", "--calc-ctf", "0"]) == 0
    from stopgap_py.io.params import JobLedger
    row = JobLedger(out, subtomo_run.SUBTOMO_BLOCK, stages=subtomo_run.STAGES).rows[0]
    assert (row["lp_rad"], row["calc_ctf"], row["calc_exp"]) == (9, 0, 1)
    for task in ("subtomo", "tm"):
        paths = _default_paths(task, "/p")
        assert paths(row)["wedgelist"] == "/p/lists/w.star"
        assert paths({"wedgelist_name": "none"})["wedgelist"] is None


def test_matching_uses_the_right_tomogram_and_the_bandpass(tmp_path, monkeypatch):
    from stopgap_py.io.wedgelist import write_wedgelist
    f = lambda k: str(tmp_path / k)
    v = np.random.default_rng(0).standard_normal((40, 40, 40)).astype(np.float32)
    write_mrc(f("tomo.mrc"), v); write_mrc(f("tmpl.mrc"), v[:16, :16, :16]); write_mrc(f("mask.mrc"), np.ones((16,) * 3, np.float32))
    base = {"pixelsize": 2.0, "tomo_x": 40, "tomo_y": 40, "tomo_z": 40}
    write_wedgelist(f("w.star"), [dict(base, tomo_num=1, tilt_angle=np.arange(-20, 21, 10)),
                                  dict(base, tomo_num=2, tilt_angle=np.arange(-60, 61, 10))])
    got = []

    class Stop(Exception):
        pass

    def fake(tomo, tmpl, mask, tmpl_filt, tile_filt, *a, **k):
        got.append(tn(tmpl_filt))
        raise Stop
    monkeypatch.setattr(tm_run, "match_tomogram", fake)

    def run(num, wedge, **row):
        row = {"tomo_num": num, "tilesize": 32, **row, "completed_tm": 0}
        write_params(f("t.star"), tm_run.TM_BLOCK, list(row), [row])
        tm_run.run_tm(f("t.star"), lambda _: {"tomogram": f("tomo.mrc"), "template": f("tmpl.mrc"), "mask": f("mask.mrc"),
                                              "anglist": np.zeros((3, 1)), "wedgelist": f("w.star") if wedge else None})
    for num in (1, 2):
        with pytest.raises(Stop):
            run(num, True, lp_rad=0)
    assert (got[1] > 0).sum() > 1.5 * (got[0] > 0).sum() > 0        # each its own wedge; lp_rad = 0 is the default, not empty
    with pytest.raises(ValueError, match="tomogram 3"):
        run(3, True)
    with pytest.raises(Stop):
        run(1, False, lp_rad=5, hp_rad=1)
    np.testing.assert_allclose(got[2], tn(bandpass_3d(16, 5, 3, 1, 2)))
