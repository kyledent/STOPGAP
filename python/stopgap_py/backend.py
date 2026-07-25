# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt),
# reimplemented in Python + GPU for research purposes. See NOTICE and LICENSE.
"""Array-backend selection: numpy (CPU) or cupy (GPU), single-precision throughout.

STOPGAP casts every volume to ``single`` on read (``read_vol.m``), so the port is
fp32 by default. The backend is chosen once, at import, and every numeric module
pulls its array library from here via :func:`get_array_module` so a single switch
moves the whole pipeline between CPU and GPU.

Usage
-----
    from stopgap_py import backend
    xp = backend.xp                 # numpy or cupy module
    a = xp.zeros((4, 4), backend.FLOAT)   # fp32

Selection order:
1. ``STOPGAP_BACKEND`` env var (``numpy`` | ``cupy``), if set;
2. cupy if importable and a device is present;
3. numpy otherwise.

``backend.to_numpy(a)`` always returns a host numpy array (``cupy.asnumpy`` when
on GPU) — use it at I/O boundaries and in tests that compare against oracle dumps.
"""
from __future__ import annotations

import os

import numpy as _np

# Single precision everywhere — matches STOPGAP's `single` casts.
FLOAT = _np.float32
COMPLEX = _np.complex64
INT = _np.int32


def _select():
    """Return (module, name) for the active backend."""
    requested = os.environ.get("STOPGAP_BACKEND", "").strip().lower()
    if requested == "numpy":
        return _np, "numpy"
    if requested in ("cupy", "gpu"):
        import cupy as _cp  # hard error if explicitly requested but missing

        return _cp, "cupy"
    if requested not in ("", "auto"):
        raise ValueError(
            f"STOPGAP_BACKEND={requested!r} not understood "
            "(use 'numpy', 'cupy', or 'auto')"
        )
    # auto
    try:
        import cupy as _cp

        if _cp.cuda.runtime.getDeviceCount() > 0:
            return _cp, "cupy"
    except Exception:
        pass
    return _np, "numpy"


xp, name = _select()
is_gpu = name == "cupy"


def get_array_module(*arrays):
    """numpy/cupy dispatch for the given arrays (like ``cupy.get_array_module``).

    With no arguments returns the active backend module. Lets a function stay
    backend-agnostic when it may be handed either a host or device array.
    """
    if is_gpu and arrays:
        import cupy as _cp

        return _cp.get_array_module(*arrays)
    return xp


def to_numpy(a):
    """Return ``a`` as a host numpy array, copying off the GPU if needed."""
    if is_gpu:
        import cupy as _cp

        if isinstance(a, _cp.ndarray):
            return _cp.asnumpy(a)
    return _np.asarray(a)


def asarray(a, dtype=FLOAT):
    """Move ``a`` onto the active backend with the given dtype (fp32 default)."""
    return xp.asarray(a, dtype=dtype)


def free_pool() -> None:
    """Release cupy's cached memory pool blocks back to the driver (no-op on numpy).

    cupy retains freed device memory in a pool for reuse, so a large transient (e.g. the
    global-align reference bank, ~9 GB at N=4700) keeps its footprint reserved after it goes
    out of scope. Calling this at a stage boundary hands that memory back before the next
    stage allocates, avoiding the fragmentation that otherwise slows the first post-bank
    iteration (P-8: it recovered the ~340 s first-refine outlier). Safe to call anytime.
    """
    if is_gpu:
        import cupy as _cp

        _cp.get_default_memory_pool().free_all_blocks()
        _cp.get_default_pinned_memory_pool().free_all_blocks()


def info() -> str:
    """One-line human-readable backend description (for logs / --version)."""
    detail = ""
    if is_gpu:
        try:
            import cupy as _cp

            dev = _cp.cuda.Device()
            props = _cp.cuda.runtime.getDeviceProperties(dev.id)
            detail = f" [{props['name'].decode()}, cc {props['major']}.{props['minor']}]"
        except Exception:  # pragma: no cover - diagnostic only
            detail = ""
    return f"stopgap_py backend={name}{detail}, float={_np.dtype(FLOAT).name}"
