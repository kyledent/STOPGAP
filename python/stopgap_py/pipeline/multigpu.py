# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Single-workstation multi-GPU data-parallel alignment (M7d).

STOPGAP scales by spawning one single-threaded MPI rank per core over a shared filesystem
(``GPU_REVIEW.md`` §1). The GPU analogue on one workstation: **split the particle list across
the available GPUs**, run the batched per-GPU engine (:func:`stopgap_py.subtomo.driver.align_iteration`)
on each disjoint subset, and merge. Particle alignments are independent, so the merged motl is
**identical** to the single-GPU result (the batched engine is bit-identical to serial; the split
only changes which device does which rows).

Implementation notes:
- **``multiprocessing`` with the ``spawn`` context** — a CUDA context does not survive ``fork``,
  so workers must be spawned fresh. Each worker pins its device with ``cupy.cuda.Device(dev_id).use()``
  where ``dev_id`` indexes the **visible** device set (0…n−1), so it respects any outer
  ``CUDA_VISIBLE_DEVICES`` the job sandbox set (no absolute-id assumptions). Each worker loads only
  its **subtomogram subset from disk** (no large-array pickling; the subtomos never touch the parent).
- Shared references/masks/filters are small; they are passed as host numpy arrays and moved onto
  each worker's device.
- Contiguous row ranges are assigned per device, so the merge is a simple in-order concatenation.

This replaces STOPGAP's packet/rank decomposition + mkdir-lock file sync with an in-process fan-out;
the file-sync path is kept only as an HPC multi-node fallback (not implemented here).
"""
from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from ..constants import MOTL_FIELDS


def gpu_count():
    """Number of visible CUDA devices (0 if cupy/CUDA unavailable)."""
    try:
        import cupy as cp
        return int(cp.cuda.runtime.getDeviceCount())
    except Exception:
        return 0


def _split_ranges(n, g):
    """Contiguous, near-even row ranges — ``g`` slices covering ``range(n)``."""
    return [(int(a[0]), int(a[-1]) + 1) for a in np.array_split(np.arange(n), g) if len(a)]


def _sub_motl(motl, lo, hi):
    return {f: np.asarray(motl[f])[lo:hi] for f in MOTL_FIELDS}


def _align_worker(dev_id, chunk_idx, subtomo_files, motl_sub, arrs, angparams,
                  boxsize, engine, tile, q):
    """Top-level (picklable) worker: pin ``dev_id``, load its subtomos, align, return the sub-motl."""
    os.environ["STOPGAP_BACKEND"] = "cupy"
    import cupy as cp
    cp.cuda.Device(dev_id).use()          # pin to the dev_id-th VISIBLE device (sandbox-safe)
    from .. import backend
    from ..io.mrc import read_mrc
    from ..subtomo.driver import align_iteration
    xp = backend.xp

    refs = {k: xp.asarray(v, dtype=backend.FLOAT) for k, v in arrs["refs"].items()}
    mask = xp.asarray(arrs["mask"], dtype=backend.FLOAT)
    ccmask = xp.asarray(arrs["ccmask"], dtype=backend.FLOAT)
    rfilt = xp.asarray(arrs["rfilt"], dtype=backend.FLOAT)
    pfilt = xp.asarray(arrs["pfilt"], dtype=backend.FLOAT)
    bpf = xp.asarray(arrs["bpf"], dtype=backend.FLOAT)

    nums = [int(motl_sub["subtomo_num"][i]) for i in range(len(motl_sub["motl_idx"]))]
    subs = {num: read_mrc(subtomo_files[num], xp_out=True) for num in set(nums)}

    new = align_iteration(motl_sub, subs, refs, mask, ccmask, rfilt, pfilt, bpf,
                          *angparams, boxsize, engine=engine, tile=tile)
    q.put((chunk_idx, {f: backend.to_numpy(new[f]) for f in MOTL_FIELDS}))


def align_iteration_multigpu(motl, subtomo_files, refs, mask, ccmask, rfilt, pfilt, bpf,
                             angincr, angiter, phi_angincr, phi_angiter, boxsize,
                             device_ids=None, engine="batched", tile=128):
    """Data-parallel :func:`align_iteration` across GPUs → merged motl (M7d).

    ``subtomo_files``: ``{subtomo_num: path}`` — each worker loads only the files for its rows.
    ``refs``: ``{'A': arr, 'B': arr}`` (host or device arrays). ``device_ids``: list of physical
    GPU ids (default all visible). Returns a motl dict identical to a single-GPU
    ``align_iteration`` (particles are independent; the split only reassigns rows to devices).
    """
    from .. import backend
    tn = backend.to_numpy
    if device_ids is None:
        device_ids = list(range(max(1, gpu_count())))
    g = len(device_ids)
    n = len(motl["motl_idx"])

    arrs = {
        "refs": {k: tn(v).astype(np.float32) for k, v in refs.items()},
        "mask": tn(mask).astype(np.float32), "ccmask": tn(ccmask).astype(np.float32),
        "rfilt": tn(rfilt).astype(np.float32), "pfilt": tn(pfilt).astype(np.float32),
        "bpf": tn(bpf).astype(np.float32),
    }
    subtomo_files = {int(k): v for k, v in subtomo_files.items()}
    angparams = (angincr, angiter, phi_angincr, phi_angiter)
    ranges = _split_ranges(n, g)

    if g == 1:                              # single GPU: run in-process (no spawn overhead)
        from ..subtomo.driver import align_iteration
        from ..io.mrc import read_mrc
        xp = backend.xp
        if backend.is_gpu:
            xp.cuda.Device(device_ids[0]).use()   # pin the requested card (both stay visible)
        nums = set(int(motl["subtomo_num"][i]) for i in range(n))
        subs = {num: read_mrc(subtomo_files[num], xp_out=True) for num in nums}
        return align_iteration(_sub_motl(motl, 0, n), subs,
                               {k: xp.asarray(v) for k, v in arrs["refs"].items()},
                               xp.asarray(arrs["mask"]), xp.asarray(arrs["ccmask"]),
                               xp.asarray(arrs["rfilt"]), xp.asarray(arrs["pfilt"]),
                               xp.asarray(arrs["bpf"]), *angparams, boxsize,
                               engine=engine, tile=tile)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for ci, (lo, hi) in enumerate(ranges):
        dev = device_ids[ci % g]
        p = ctx.Process(target=_align_worker,
                        args=(dev, ci, subtomo_files, _sub_motl(motl, lo, hi), arrs,
                              angparams, boxsize, engine, tile, q))
        p.start()
        procs.append(p)

    parts = {}
    for _ in range(len(ranges)):
        ci, sub = q.get()
        parts[ci] = sub
    for p in procs:
        p.join()

    return {f: np.concatenate([parts[ci][f] for ci in range(len(ranges))]) for f in MOTL_FIELDS}
