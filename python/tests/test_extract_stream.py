# SPDX-License-Identifier: GPL-3.0-or-later
"""Streaming z-ordered extraction: same boxes as extract_subtomo, one sequential pass, Fourier crop."""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.extract.extract import extract_subtomo
from stopgap_py.extract.stream import extract_streamed, fourier_crop

mrcfile = pytest.importorskip("mrcfile")


def _tomo(tmp_path, shape_zyx=(40, 36, 44), seed=0):
    rng = np.random.default_rng(seed)
    vol = rng.standard_normal(shape_zyx).astype(np.float32)
    p = tmp_path / "t.mrc"
    with mrcfile.new(str(p)) as m:
        m.set_data(vol)
    return p, np.transpose(vol, (2, 1, 0))                    # xyz copy for the reference path


@pytest.mark.parametrize("window", [None, 16, 64])
def test_streamed_equals_extract_subtomo(tmp_path, window):
    p, xyz = _tomo(tmp_path)
    rng = np.random.default_rng(3)
    # interior, edge-clipped and out-of-order centres (1-based xyz)
    centres = np.array([[22, 18, 20], [3, 4, 2], [44, 36, 40], [10, 30, 35], [30, 10, 5],
                        [22, 18, 21]] + [list(rng.integers(1, 37, 3)) for _ in range(10)])
    boxes = extract_streamed(str(p), centres, 12, window=window, chunk=5, log=None)
    for c, b in zip(centres, boxes):
        ref = backend.to_numpy(extract_subtomo(xyz, c.astype(float), 12))
        assert np.allclose(b, ref, atol=1e-5), c


def test_fourier_crop_keeps_centre_and_band():
    n = 32
    x = np.zeros((n,) * 3, np.float32)
    x[n // 2, n // 2, n // 2] = 1.0
    y = fourier_crop(x, n // 2)
    assert np.unravel_index(np.argmax(y), y.shape) == (n // 4,) * 3
    # a low-frequency wave survives a crop exactly (up to the (n_out/n_in)^3 scale)
    g = np.indices((n,) * 3)[0]
    w = np.cos(2 * np.pi * 2 * g / n).astype(np.float32)
    yw = fourier_crop(w, n // 2)
    g2 = np.indices((n // 2,) * 3)[0]
    assert np.allclose(yw / yw.max(), np.cos(2 * np.pi * 2 * g2 / (n // 2)), atol=1e-5)


def test_streamed_with_crop(tmp_path):
    p, xyz = _tomo(tmp_path, (48, 48, 48))
    c = np.array([[24, 25, 23]])
    b = extract_streamed(str(p), c, 16, box_out=8, log=None)[0]
    ref = fourier_crop(backend.to_numpy(extract_subtomo(xyz, c[0].astype(float), 16)), 8)
    assert b.shape == (8, 8, 8) and np.allclose(b, ref, atol=1e-5)


def test_streamed_float16_storage(tmp_path):
    p, xyz = _tomo(tmp_path)
    c = np.array([[22, 18, 20], [5, 30, 10]])
    b32 = extract_streamed(str(p), c, 12, log=None)
    b16 = extract_streamed(str(p), c, 12, window=12, log=None, out_dtype=np.float16)
    for x, y in zip(b32, b16):
        assert y.dtype == np.float16 and np.allclose(x, y.astype(np.float32), atol=4e-3)


@pytest.mark.parametrize("mode_dtype", [np.float32, np.float16])
def test_streamed_reads_past_extended_header_and_any_dtype(tmp_path, mode_dtype):
    rng = np.random.default_rng(5)
    vol = rng.standard_normal((30, 28, 26)).astype(mode_dtype)
    p = tmp_path / "x.mrc"
    with mrcfile.new(str(p)) as m:
        m.set_data(vol)
        m.set_extended_header(np.zeros(37, dtype=[("v", "i4")]))   # 148 bytes before the data
    with mrcfile.open(str(p), permissive=True) as m:
        assert int(m.header.nsymbt) == 148
    xyz = np.transpose(vol.astype(np.float32), (2, 1, 0))
    c = np.array([[13, 14, 15], [2, 27, 29]])
    for ci, b in zip(c, extract_streamed(str(p), c, 10, window=10, chunk=3, log=None)):
        ref = backend.to_numpy(extract_subtomo(xyz, ci.astype(float), 10))
        assert np.allclose(b, ref, atol=1e-5)


def test_streamed_copies_only_the_box(tmp_path):
    """Per-box memory must not scale with the plane size (the full-plane copy regression)."""
    import tracemalloc
    p, _ = _tomo(tmp_path, (48, 512, 512))                    # 1 MB planes
    c = np.array([[256, 256, z] for z in range(9, 40, 3)])
    tracemalloc.start()
    extract_streamed(str(p), c, 16, window=16, chunk=1, log=None)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ring = 16 * 512 * 512 * 4                                 # the plane buffer itself
    assert peak < ring + 6 * 2**20, peak - ring               # a full-plane copy adds 16 MB per box


def test_ring_region_wraps():
    from stopgap_py.extract.stream import _ring_region
    buf = np.arange(8 * 3 * 3, dtype=np.float32).reshape(8, 3, 3)
    got = _ring_region(buf, 6, 10, 1, 3, 0, 2)                # planes 6,7 then slots 0,1
    assert np.array_equal(got, buf[[6, 7, 0, 1], 1:3, 0:2])
