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


def test_run_rejects_unknown_star_block(tmp_path):
    # all six tasks now have runners; the remaining clean-error path is an unrecognised param block
    p = tmp_path / "bad.star"
    p.write_text("\ndata_not_a_stopgap_block\n\n loop_\n_x\n 1\n")
    with pytest.raises(SystemExit):
        main(["run", str(p)])


def test_subtomo_parse_expands_iterations(tmp_path):
    from stopgap_py.io.params import read_params
    out = str(tmp_path / "sub.star")
    assert main(["subtomo", "parse", "--mode", "ali_singleref", "--motl-name", "allmotl",
                 "--ref-name", "ref", "--mask-name", "mask", "--angincr", "15",
                 "--startidx", "1", "--iteration", "3", "-o", out]) == 0
    fields, rows = read_params(out)
    assert [r["iteration"] for r in rows] == [1, 2, 3]        # one row per alignment iteration
    assert all(r["completed_ali"] == 0 and r["completed_avg"] == 0 for r in rows)
    assert rows[0]["subtomo_mode"] == "ali_singleref" and rows[0]["angincr"] == 15


def test_parse_append_accumulates(tmp_path):
    from stopgap_py.io.params import read_params
    out = str(tmp_path / "tm.star")
    base = ["tm", "parse", "--tmpl-name", "t", "--mask-name", "m", "--anglist-name", "a",
            "--motl-name", "p", "-o", out]
    assert main(base + ["--tomo-num", "1"]) == 0
    assert main(base + ["--tomo-num", "2", "--append"]) == 0
    _f, rows = read_params(out)
    assert [r["tomo_num"] for r in rows] == [1, 2]           # job queue appended


def test_tm_parse_then_run_roundtrip(tmp_path):
    from stopgap_py.io.mrc import write_mrc
    from stopgap_py.io.motl import read_motl
    from stopgap_py import backend
    xp = backend.xp
    for d in ("tomo", "tmpl", "masks", "lists", "maps"):
        (tmp_path / d).mkdir()
    ax = xp.arange(16, dtype=backend.FLOAT)
    x, y, z = xp.meshgrid(ax, ax, ax, indexing="ij")
    tmpl = xp.exp(-((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2) / 6) + 0.1 * xp.sin(x)
    dd = xp.sqrt((x - 8.5) ** 2 + (y - 8.5) ** 2 + (z - 8.5) ** 2)
    write_mrc(str(tmp_path / "tmpl" / "template.mrc"), tmpl)
    write_mrc(str(tmp_path / "masks" / "mask.mrc"), (dd < 7).astype(backend.FLOAT))
    g = xp.arange(40, dtype=backend.FLOAT)
    gx, gy, _ = xp.meshgrid(g, g, g, indexing="ij")
    tomo = backend.to_numpy(0.1 * xp.sin(gx / 3) + 0.1 * xp.cos(gy / 4))
    tomo[13:29, 13:29, 13:29] += backend.to_numpy(tmpl)
    write_mrc(str(tmp_path / "tomo" / "1.mrc"), tomo.astype(np.float32))
    np.savetxt(str(tmp_path / "lists" / "angles.csv"),
               np.array([[0, 0, 0], [30, 0, 0]], dtype=float), delimiter=",")
    param = str(tmp_path / "param.star")
    assert main(["tm", "parse", "--tomo-num", "1", "--tmpl-name", "template", "--mask-name", "mask",
                 "--anglist-name", "angles", "--motl-name", "picks", "--tilesize", "32",
                 "--threshold", "0.3", "--d-cut", "8", "-o", param]) == 0
    assert main(["tm", "run", param, str(tmp_path)]) == 0
    assert len(read_motl(str(tmp_path / "lists" / "picks_1.star"))["motl_idx"]) >= 1


def test_extract_parse_then_run(tmp_path):
    from stopgap_py.io.mrc import write_mrc, read_mrc
    from stopgap_py.io.motl import empty_motl, write_motl
    for d in ("tomo", "lists", "subtomograms"):
        (tmp_path / d).mkdir()
    g = np.arange(40, dtype=np.float32)
    gx, gy, _ = np.meshgrid(g, g, g, indexing="ij")
    tomo = (0.1 * np.sin(gx / 3) + 0.1 * np.cos(gy / 4)).astype(np.float32)
    tomo[18:22, 18:22, 18:22] += 1.0
    write_mrc(str(tmp_path / "tomo" / "1.rec"), tomo)
    m = empty_motl(2)
    for i, (x, y, z) in enumerate([(20, 20, 20), (10, 15, 25)]):
        m["motl_idx"][i] = i + 1; m["subtomo_num"][i] = i + 1; m["tomo_num"][i] = 1
        m["halfset"][i] = "A" if i % 2 == 0 else "B"
        m["orig_x"][i] = x; m["orig_y"][i] = y; m["orig_z"][i] = z
        m["score"][i] = 1.0; m["class"][i] = 1
    write_motl(str(tmp_path / "lists" / "picks_1.star"), m)
    param = str(tmp_path / "ex.star")
    assert main(["extract", "parse", "--motl-name", "picks", "--boxsize", "16",
                 "--iteration", "1", "-o", param, "--run", "--root", str(tmp_path)]) == 0
    subs = sorted((tmp_path / "subtomograms").glob("*.mrc"))
    assert [p.name for p in subs] == ["subtomo_1.mrc", "subtomo_2.mrc"]
    assert np.asarray(read_mrc(str(subs[0]))).shape == (16, 16, 16)


def test_wedgelist_build_roundtrip(tmp_path):
    from stopgap_py.io.wedgelist import read_wedgelist
    out = str(tmp_path / "wedge.star")
    assert main(["wedgelist", "build", "--tomo-num", "2", "--pixelsize", "4.716",
                 "--tomo-x", "1024", "--tomo-y", "1024", "--tomo-z", "400",
                 "--tilt-start", "-60", "--tilt-end", "60", "--tilt-step", "3",
                 "--voltage", "300", "--cs", "2.7", "--amp-contrast", "0.07", "-o", out]) == 0
    wl = read_wedgelist(out)
    assert len(wl) == 1
    e = wl[0]
    assert int(e["tomo_num"]) == 2 and len(e["tilt_angle"]) == 41
    assert e["tilt_angle"].min() == -60 and e["tilt_angle"].max() == 60
    assert e["voltage"] == pytest.approx(300) and e["cs"] == pytest.approx(2.7)


def test_pca_runner_classifies(tmp_path):
    from stopgap_py.io.mrc import write_mrc
    from stopgap_py.io.motl import empty_motl, write_motl, read_motl
    box = 16

    def struct(centers, s=2.0):
        ax = np.arange(box)
        X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
        return sum(np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * s ** 2))
                   for c in centers).astype(np.float32)
    for sub in ("lists", "ref", "masks", "subtomograms"):
        (tmp_path / sub).mkdir()
    ax = np.arange(box) - box // 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    dd = np.sqrt(X * X + Y * Y + Z * Z)
    write_mrc(str(tmp_path / "masks" / "mask.mrc"), (dd < 0.45 * box).astype(np.float32))
    ref1, ref2 = struct([(8, 8, 8)]), struct([(5, 8, 8), (11, 8, 8)])
    truth, m = [1, 1, 1, 1, 2, 2, 2, 2], empty_motl(8)
    for i in range(8):
        base = ref1 if truth[i] == 1 else ref2
        write_mrc(str(tmp_path / "subtomograms" / f"subtomo_{i + 1}.mrc"),
                  base + np.random.default_rng(i).normal(0, 0.08, base.shape))
        m["motl_idx"][i] = i + 1; m["subtomo_num"][i] = i + 1
        m["halfset"][i] = "A" if i % 2 == 0 else "B"; m["class"][i] = 1
    write_motl(str(tmp_path / "lists" / "allmotl_1.star"), m)
    assert main(["pca", "parse", "--motl-name", "allmotl", "--mask-name", "mask", "--n-classes",
                 "2", "--n-eigs", "5", "--eig-name", "eig", "-o", str(tmp_path / "p.star"),
                 "--run", "--root", str(tmp_path)]) == 0
    labels = [int(v) for v in read_motl(str(tmp_path / "lists" / "allmotl_2.star"))["class"]]
    # k-means labels are arbitrary up to permutation: the two groups must be cleanly separated
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and set(labels[:4]) != set(labels[4:])
    assert (tmp_path / "ref" / "eig_1_1.mrc").exists()


def test_vmap_and_tube_ps_runners(tmp_path):
    from stopgap_py.io.mrc import write_mrc
    from stopgap_py.io.motl import empty_motl, write_motl
    box = 16
    ax = np.arange(box) - box // 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    d = np.sqrt(X * X + Y * Y + Z * Z)
    ref = np.exp(-(d ** 2) / (2 * 3.0 ** 2)).astype(np.float32)
    for sub in ("lists", "ref", "masks", "subtomograms", "spec"):
        (tmp_path / sub).mkdir()
    write_mrc(str(tmp_path / "ref" / "ref_1.mrc"), ref)
    write_mrc(str(tmp_path / "masks" / "mask.mrc"), (d < 0.42 * box).astype(np.float32))
    m = empty_motl(4)
    for i in range(4):
        write_mrc(str(tmp_path / "subtomograms" / f"subtomo_{i + 1}.mrc"),
                  ref + np.random.default_rng(i).normal(0, 0.1, ref.shape))
        m["motl_idx"][i] = i + 1; m["subtomo_num"][i] = i + 1
        m["halfset"][i] = "A" if i % 2 == 0 else "B"; m["class"][i] = 1
    write_motl(str(tmp_path / "lists" / "allmotl_1.star"), m)
    assert main(["vmap", "parse", "--motl-name", "allmotl", "--ref-name", "ref", "--mask-name",
                 "mask", "-o", str(tmp_path / "v.star"), "--run", "--root", str(tmp_path)]) == 0
    assert (tmp_path / "ref" / "vmap_1.mrc").exists()
    assert main(["tube_ps", "parse", "--motl-name", "allmotl", "--mask-name", "mask",
                 "--tube-radius", "4", "-o", str(tmp_path / "t.star"), "--run",
                 "--root", str(tmp_path)]) == 0
    assert (tmp_path / "spec" / "tps_1.mrc").exists()


def test_fsc_cli_plain_and_phase_random(tmp_path):
    from stopgap_py.io.mrc import write_mrc
    box = 24
    ax = np.arange(box) - box // 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    d = np.sqrt(X * X + Y * Y + Z * Z)
    struct = np.exp(-(d ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    rng = np.random.default_rng(0)
    write_mrc(str(tmp_path / "a.mrc"), (struct + rng.normal(0, 0.1, struct.shape)).astype(np.float32))
    write_mrc(str(tmp_path / "b.mrc"), (struct + rng.normal(0, 0.1, struct.shape)).astype(np.float32))
    write_mrc(str(tmp_path / "m.mrc"), (d < 0.42 * box).astype(np.float32))
    A, B, M = (str(tmp_path / n) for n in ("a.mrc", "b.mrc", "m.mrc"))
    assert main(["fsc", A, B, "--mask", M]) == 0                                     # plain
    assert main(["fsc", A, B, "--mask", M, "--phase-random", "--fourier-cutoff", "4",
                 "--n-repeats", "3"]) == 0                                            # fixed boundary
    assert main(["fsc", A, B, "--mask", M, "--phase-random", "--fourier-cutoff", "4",
                 "--boundary", "stock", "--n-repeats", "3"]) == 0                     # stock boundary


def test_subtomo_multiref_run_from_disk(tmp_path):
    from stopgap_py.io.mrc import write_mrc
    from stopgap_py.io.motl import empty_motl, write_motl, read_motl
    from stopgap_py.io.params import write_params
    from stopgap_py.pipeline.subtomo_run import SUBTOMO_BLOCK, STAGES
    box = 24

    def struct(centers, s=2.5):
        ax = np.arange(box)
        X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
        v = sum(np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / (2 * s ** 2))
                for c in centers)
        return v.astype(np.float32)
    for d in ("lists", "ref", "masks", "subtomograms"):
        (tmp_path / d).mkdir()
    ref1, ref2 = struct([(12, 12, 12)]), struct([(8, 12, 12), (16, 12, 12)])
    for c, r in ((1, ref1), (2, ref2)):
        for h in "AB":
            write_mrc(str(tmp_path / "ref" / f"ref_class{c}_{h}_1.mrc"), r)
    ax = np.arange(box) - box // 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    dd = np.sqrt(X * X + Y * Y + Z * Z)
    write_mrc(str(tmp_path / "masks" / "mask.mrc"), (dd < 0.42 * box).astype(np.float32))
    write_mrc(str(tmp_path / "masks" / "ccmask.mrc"), (dd < 0.28 * box).astype(np.float32))
    m, truth = empty_motl(6), [1, 1, 1, 2, 2, 2]
    for i in range(6):
        base = ref1 if truth[i] == 1 else ref2
        write_mrc(str(tmp_path / "subtomograms" / f"subtomo_{i + 1}.mrc"),
                  base + np.random.default_rng(i).normal(0, 0.05, base.shape))
        m["motl_idx"][i] = i + 1; m["subtomo_num"][i] = i + 1
        m["halfset"][i] = "A" if i % 2 == 0 else "B"; m["class"][i] = 1   # all start class 1
    write_motl(str(tmp_path / "lists" / "allmotl_1.star"), m)
    param = str(tmp_path / "param.star")
    write_params(param, SUBTOMO_BLOCK,
                 ["subtomo_mode", "motl_name", "ref_name", "mask_name", "ccmask_name",
                  "subtomo_name", "angincr", "angiter", "phi_angincr", "phi_angiter",
                  "iteration"] + STAGES,
                 [{"subtomo_mode": "ali_multiref", "motl_name": "allmotl", "ref_name": "ref",
                   "mask_name": "mask", "ccmask_name": "ccmask", "subtomo_name": "subtomo",
                   "angincr": 30, "angiter": 1, "phi_angincr": 30, "phi_angiter": 1,
                   "iteration": 1, "completed_ali": 0, "completed_avg": 0}])
    assert main(["subtomo", "run", param, str(tmp_path)]) == 0
    nm = read_motl(str(tmp_path / "lists" / "allmotl_2.star"))
    assigned = [int(nm["class"][i]) for i in range(6)]
    assert sum(a == t for a, t in zip(assigned, truth)) >= 5      # classified by alignment
    assert (tmp_path / "ref" / "ref_class2_A_2.mrc").exists()     # per-class average written


def test_import_relion_poses_positions_bin(tmp_path, capsys):
    from stopgap_py.io.motl import read_motl
    from stopgap_py.io.relion import relion_matrix
    star = tmp_path / "run_data.star"
    star.write_text(
        "data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnTomoTiltSeriesPixelSize #2\n1 2.0\n\n"
        "data_particles\n\nloop_\n_rlnTomoName #1\n_rlnCenteredCoordinateXAngst #2\n"
        "_rlnCenteredCoordinateYAngst #3\n_rlnCenteredCoordinateZAngst #4\n_rlnAngleRot #5\n"
        "_rlnAngleTilt #6\n_rlnAnglePsi #7\n_rlnRandomSubset #8\n_rlnTomoParticleName #9\n"
        "ta 13.0 -8.0 4.0 20.0 70.0 -40.0 1 ta/1\ntb 0.0 0.0 0.0 -150.0 120.0 10.0 2 tb/1\n")
    tomos = tmp_path / "tomograms.star"
    tomos.write_text("data_global\n\nloop_\n_rlnTomoName #1\n_rlnTomoSizeX #2\n_rlnTomoSizeY #3\n"
                     "_rlnTomoSizeZ #4\nta 100 80 40\ntb 64 64 32\n")
    out, lst = str(tmp_path / "allmotl_1.star"), str(tmp_path / "tomos.txt")
    assert main(["import", "relion", str(star), "--tomograms", str(tomos), "-o", out,
                 "--bin", "2", "--tomo-list", lst]) == 0
    m = read_motl(out)
    # ta: offset (6.5, -4, 2) px at bin 1 → (3.25, -2, 1) at bin 2; binned centre = 50/2+1, 40/2+1, 20/2+1
    pos = [m[k][0] + m[s][0] for k, s in (("orig_x", "x_shift"), ("orig_y", "y_shift"), ("orig_z", "z_shift"))]
    assert np.allclose(pos, [3.25 + 26, -2 + 21, 1 + 11], atol=1e-4)
    assert float(m["orig_x"][0]).is_integer() and 0 <= m["x_shift"][0] < 1
    for i, ang in enumerate([(20.0, 70.0, -40.0), (-150.0, 120.0, 10.0)]):
        assert np.allclose(euler2matrix(m["phi"][i], m["psi"][i], m["the"][i]), relion_matrix(*ang), atol=2e-3)
    assert list(m["halfset"]) == ["A", "B"]
    assert open(lst).read() == "1\tta\n2\ttb\n"
    assert "2 particles from 2 tomograms" in capsys.readouterr().out
