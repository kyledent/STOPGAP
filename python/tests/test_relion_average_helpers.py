# SPDX-License-Identifier: GPL-3.0-or-later
"""Known-answer tests for the scoring and placement helpers of examples/relion_average.py."""
import importlib.util
import pathlib

import numpy as np
import pytest

_P = pathlib.Path(__file__).resolve().parents[2] / "examples" / "relion_average.py"
if not _P.exists():
    pytest.skip("examples/ not present", allow_module_level=True)
_S = importlib.util.spec_from_file_location("relion_average", _P)
ra = importlib.util.module_from_spec(_S)
_S.loader.exec_module(ra)


def test_downward_crossings_lists_a_dip_and_the_real_limit():
    f = np.array([1, 0.9, 0.4, 0.9, 0.8, 0.6, 0.3, 0.1])           # dip at shell 2, limit at shell 6
    assert ra.first_below(f, 0.5, 100, 2.0) == 100.0               # the dip alone
    assert ra.downward_crossings(f, 0.5, 100, 2.0) == [100.0, pytest.approx(200 / 6)]
    assert ra.downward_crossings(np.ones(8), 0.5, 100, 2.0) == []


@pytest.mark.parametrize("tomo_bin,out_bin", [(1, 1), (1, 2), (2, 2), (2, 4), (3, 6)])
def test_place_recovers_the_position(tomo_bin, out_bin):
    p = np.random.default_rng(1).uniform(50, 4000, (200, 3))
    centre, resid, crop = ra.place(p, tomo_bin, out_bin)
    assert np.allclose((centre + resid) * tomo_bin, p) and resid.min() >= 0 and resid.max() < 1
    assert crop * tomo_bin == out_bin


def test_configs_and_offset_variants():
    assert ra.parse_configs(None, "main,T") == [("base", {"ss": 1.0, "ft": 1000.0, "weight": "default"}, ["main", "T"])]
    c = ra.parse_configs("ss2+ft20:main,d0.5_-1_0;noexp", "main")
    assert c[0][1] == {"ss": 2.0, "ft": 20.0, "weight": "default"} and c[0][2] == ["main", "d0.5_-1_0"]
    assert c[1] == ("noexp", {"ss": 1.0, "ft": 1000.0, "weight": "noexp"}, ["main"])
    assert ra.parse_variant("d0.5_-1_0") == ((0.5, -1.0, 0.0), False)
    for bad in ("sharp", "ss2:nowhere"):
        with pytest.raises(ValueError):
            ra.parse_configs(bad, "main")


def test_place_rejects_a_non_multiple():
    with pytest.raises(ValueError):
        ra.place(np.zeros((1, 3)), 2, 3)


def test_lowpass_keeps_low_shells_and_removes_high_ones():
    n, px, x = 48, 2.0, np.arange(48)
    lo = np.cos(2 * np.pi * 3 * x / n)[:, None, None] * np.ones((n, n, n))
    hi = np.cos(2 * np.pi * 18 * x / n)[:, None, None] * np.ones((n, n, n))
    assert np.allclose(ra.lowpass(lo + hi, n * px / 10, px), lo, atol=1e-5)   # cut-off at shell 10


def test_lowpassed_cc_finds_a_signal_buried_in_noise():
    n, rng = 48, np.random.default_rng(0)
    m = ra.soft_sphere(n, 14, 4)
    sig = ra.lowpass(rng.standard_normal((n,) * 3), 16.0, 2.0)
    sig /= sig.std()
    a, b = (sig + 12 * rng.standard_normal((n,) * 3) for _ in range(2))
    assert ra.cc(a, b, m) < 0.1
    assert ra.cc(ra.lowpass(a, 16.0, 2.0), ra.lowpass(b, 16.0, 2.0), m) > 0.3


def test_checkpoint_round_trip_and_key(tmp_path):
    f = tmp_path / "t.rec"
    f.write_bytes(b"x" * 64)
    c = np.arange(12).reshape(4, 3)
    k = ra.checkpoint_key(str(f), c, 8, 4, "float16")
    assert k == ra.checkpoint_key(str(f), c.astype(np.int32), 8, 4, np.float16)
    others = {ra.checkpoint_key(str(f), c + 1, 8, 4, "float16"), ra.checkpoint_key(str(f), c, 16, 4, "float16"),
              ra.checkpoint_key(str(f), c, 8, 4, "float32")}
    f.write_bytes(b"x" * 65)
    others.add(ra.checkpoint_key(str(f), c, 8, 4, "float16"))
    assert k not in others and len(others) == 4
    boxes = [np.full((4, 4, 4), i, np.float16) for i in range(3)]
    out = tmp_path / "b.npy"
    ra.save_boxes(str(out), boxes)
    got = np.load(out)
    assert got.dtype == np.float16 and np.array_equal(got, np.stack(boxes))
    assert not list(tmp_path.glob("*.part"))
