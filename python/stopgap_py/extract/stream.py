# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Extract many boxes from a tomogram too large for memory, reading it once, in z order.

STOPGAP's extraction (``extract_subtomo``) holds the whole tomogram. A full-field bin-1 tomogram
(4096 x 4096 x 1500 float32, ~100 GB) does not fit, and cutting each box straight from a memory map
re-reads the same file blocks once per box (a 256^3 box touches 256 planes, ~4 MB of each). Here
the boxes are sorted by z and the tomogram is read plane by plane into a ring buffer of ``window``
planes, so every byte is read once and sequentially. Each box is cut from the buffer, normalised
over its in-tomogram region, zero-padded where it leaves the tomogram (as ``extract_subtomo``
does), optionally Fourier-cropped (binned) on the device, and returned on the host.

Box placement is STOPGAP's: the box of size ``n`` around 1-based integer centre ``c`` covers
``c - n//2 .. c + n - n//2 - 1`` (``extract_coords``), so voxel ``c`` lands on box index ``n//2``.
Fourier cropping ``n_in -> n_out`` keeps that index's position (``n_in//2 -> n_out//2`` when
``n_in = bin * n_out``).
"""
from __future__ import annotations

import os
import time

import numpy as np

from .. import backend


def _pread_into(fd, arr, pos):
    """Fill ``arr`` from file offset ``pos`` (looping over short reads)."""
    mv = memoryview(arr).cast("B")
    done = 0
    while done < len(mv):
        n = os.preadv(fd, [mv[done:]], pos + done)
        if n <= 0:
            raise EOFError(f"short read at offset {pos + done}")
        done += n


def _ring_region(buf, z0, z1, y0, y1, x0, x1):
    """Planes ``z0..z1-1`` (stored at slot ``z % window``) cropped to ``[y0:y1, x0:x1]``.

    Only the box is copied. (Indexing the planes first — ``buf[idx][:, y, x]`` — copies every
    full plane before cropping: 17 GB per 256-plane box of a 4096² tomogram.)
    """
    w = buf.shape[0]
    s0, n = z0 % w, z1 - z0
    if s0 + n <= w:
        return buf[s0:s0 + n, y0:y1, x0:x1].copy()
    k = w - s0
    return np.concatenate([buf[s0:w, y0:y1, x0:x1], buf[0:n - k, y0:y1, x0:x1]], axis=0)


def _rates(nbytes, t_io, t_all, nbox):
    return (f"read {nbytes / 1e9 / max(t_io, 1e-9):.2f} GB/s over {t_io:.0f} s of I/O, "
            f"{(t_all - t_io) / max(nbox, 1):.3f} s/box otherwise")


def fourier_crop(vol, n_out):
    """Fourier-crop a cubic volume (xyz) to ``n_out`` on the device → host float32."""
    xp = backend.xp
    n_in = vol.shape[0]
    if n_out == n_in:
        return backend.to_numpy(vol).astype(np.float32)
    v = xp.asarray(vol, dtype=xp.float32)
    F = xp.fft.fftshift(xp.fft.fftn(v))
    lo = n_in // 2 - n_out // 2
    F = F[lo:lo + n_out, lo:lo + n_out, lo:lo + n_out]
    out = xp.fft.ifftn(xp.fft.ifftshift(F)).real * (float(n_out) / n_in) ** 3
    return backend.to_numpy(out).astype(np.float32)


def extract_streamed(path, centres, box_in, box_out=None, window=None, chunk=16, log=print,
                     out_dtype=np.float32):
    """Boxes around integer 1-based ``centres`` (N, 3 xyz) of the MRC at ``path``.

    Returns a list of ``box_out``-cubed xyz arrays in input order (``box_out`` defaults to
    ``box_in``), stored as ``out_dtype`` (float32; float16 halves host memory for large sets — the
    boxes are normalised, so its ~5e-4 relative step is far below the voxel noise). ``window``
    planes (default ``box_in + 128``) are held at once.
    """
    import mrcfile
    box_out = box_out or box_in
    window = max(int(window or box_in + 128), box_in)
    centres = np.asarray(centres, dtype=np.int64).reshape(-1, 3)
    half = box_in // 2
    with mrcfile.mmap(path, mode="r", permissive=True) as m:  # header only: shape, dtype, offset
        nz, ny, nx = m.data.shape
        dtype = m.data.dtype
        offset = 1024 + int(m.header.nsymbt)
    plane_bytes = ny * nx * dtype.itemsize
    # Planes are read with plain sequential reads, not through the memory map: mapped pages count
    # as the process's resident memory (a 100 GB tomogram walked through a map reports ~100 GB), and
    # POSIX_FADV_DONTNEED hands each block's page cache back, which matters on a shared host.
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = np.empty((window, ny, nx), dtype=np.float32)
        have_lo, have_hi = 0, 0                              # planes [lo, hi) are in the buffer
        order = np.argsort(centres[:, 2], kind="stable")
        out = [None] * len(centres)
        t0, nread, t_io = time.perf_counter(), 0, 0.0
        for done, i in enumerate(order):
            c0 = centres[i] - 1                              # 0-based centre voxel
            lo = c0 - half
            hi = lo + box_in                                 # exclusive
            zlo, zhi = max(lo[2], 0), min(hi[2], nz)
            if zhi > have_hi or zlo < have_lo:               # advance the ring
                if zlo < have_lo or zlo >= have_hi:
                    have_lo = have_hi = zlo                  # nothing reusable
                have_lo = max(have_lo, zlo)
                target = min(nz, have_lo + window)
                z = have_hi
                while z < target:
                    z1 = min(target, z + chunk)
                    tr = time.perf_counter()
                    raw = np.empty((z1 - z, ny, nx), dtype=dtype)
                    _pread_into(fd, raw, offset + z * plane_bytes)
                    block = raw.astype(np.float32, copy=False)
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, offset + z * plane_bytes, (z1 - z) * plane_bytes,
                                         os.POSIX_FADV_DONTNEED)
                    slots = np.arange(z, z1) % window
                    buf[slots] = block
                    nread += z1 - z
                    t_io += time.perf_counter() - tr
                    z = z1
                have_hi = target
            # in-tomogram region of the box, xyz
            a = np.maximum(lo, 0)
            b = np.minimum(hi, (nx, ny, nz))
            reg = _ring_region(buf, a[2], b[2], a[1], b[1], a[0], b[0])        # (z, y, x)
            reg = np.transpose(reg, (2, 1, 0)).astype(np.float32)               # → xyz
            mu, sd = float(reg.mean()), float(reg.std(ddof=1)) if reg.size > 1 else 1.0
            sub = np.zeros((box_in,) * 3, dtype=np.float32)
            s = a - lo
            sub[s[0]:s[0] + reg.shape[0], s[1]:s[1] + reg.shape[1], s[2]:s[2] + reg.shape[2]] = \
                (reg - mu) / (sd if sd > 0 else 1.0)
            out[i] = (fourier_crop(sub, box_out) if box_out != box_in else sub).astype(out_dtype, copy=False)
            if log and (done + 1) % 500 == 0:
                dt = time.perf_counter() - t0
                log(f"    {done + 1}/{len(order)} boxes, {nread}/{nz} planes read; "
                    + _rates(nread * plane_bytes, t_io, dt, done + 1))
        if log:
            dt = time.perf_counter() - t0
            log(f"    {len(order)} boxes in {dt:.0f} s, {nread} planes ({nread * plane_bytes / 1e9:.1f} GB); "
                + _rates(nread * plane_bytes, t_io, dt, len(order)))
    finally:
        os.close(fd)
    return out
