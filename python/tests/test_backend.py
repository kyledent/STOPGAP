# SPDX-License-Identifier: GPL-3.0-or-later
"""Backend sanity + numpy<->cupy parity (the first cross-backend rung).

The parity test is skipped when no CUDA GPU is present, so the suite is green on
CPU-only machines and *also* validates the GPU path on the local box.
"""
import numpy as np
import pytest

from stopgap_py import backend


def test_fp32_defaults():
    assert backend.FLOAT == np.float32
    assert backend.COMPLEX == np.complex64


def test_active_backend_name():
    assert backend.name in ("numpy", "cupy")
    assert isinstance(backend.info(), str)


def test_to_numpy_is_host():
    a = backend.asarray(np.arange(6).reshape(2, 3))
    h = backend.to_numpy(a)
    assert isinstance(h, np.ndarray)
    assert h.dtype == np.float32
    np.testing.assert_array_equal(h, np.arange(6).reshape(2, 3))


def _cupy_or_skip():
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA device")
        return cp
    except Exception:
        pytest.skip("cupy not available")


def test_numpy_cupy_fft_parity():
    """An fft-based op must agree host vs device within fp32 tolerance.

    This exercises exactly the primitive the FLCF hot loop is built on, so a
    backend mismatch here would surface before any algorithm is ported.
    """
    cp = _cupy_or_skip()
    rng = np.random.default_rng(0)
    a = rng.standard_normal((16, 16, 16)).astype(np.float32)

    cpu = np.real(np.fft.ifftn(np.fft.fftn(a) * np.conj(np.fft.fftn(a)))).astype(np.float32)
    d = cp.asarray(a)
    gpu = cp.asnumpy(cp.real(cp.fft.ifftn(cp.fft.fftn(d) * cp.conj(cp.fft.fftn(d)))))

    # fp32 FFT round-off across 4096 elements
    np.testing.assert_allclose(gpu, cpu, rtol=1e-4, atol=1e-3 * np.abs(cpu).max())
