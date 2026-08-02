# SPDX-License-Identifier: GPL-3.0-or-later
"""M7d: the multi-GPU data-parallel aligner must equal the single-GPU result.

Splitting particles across devices only reassigns which GPU aligns which rows; alignment is
per-particle independent, so the merged motl must match the single-device run. This drives the
real spawn/split/merge machinery (2 workers pinned to device 0) against the in-process 1-device
path. Requires a CUDA device; skipped otherwise."""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.io.motl import empty_motl
from stopgap_py.io.mrc import write_mrc
from stopgap_py.pipeline.multigpu import align_iteration_multigpu, gpu_count

pytestmark = pytest.mark.skipif(gpu_count() == 0, reason="multi-GPU driver needs a CUDA device")


def _dist(box):
    xp = backend.xp
    x, y, z = xp.meshgrid(*[xp.arange(box, dtype=backend.FLOAT)] * 3, indexing="ij")
    return xp.sqrt((x - box // 2) ** 2 + (y - box // 2) ** 2 + (z - box // 2) ** 2)


def test_multigpu_align_matches_single(tmp_path):
    xp = backend.xp
    box, npart = 24, 6
    rng = np.random.RandomState(3)
    # write subtomos to disk (workers load from disk)
    files = {}
    for i in range(1, npart + 1):
        p = tmp_path / f"ptcl_{i:06d}.mrc"
        write_mrc(str(p), xp.asarray(rng.standard_normal((box,) * 3), dtype=backend.FLOAT))
        files[i] = str(p)

    ref = xp.asarray(rng.standard_normal((box,) * 3), dtype=backend.FLOAT)
    mask = xp.asarray(rng.standard_normal((box,) * 3) > -0.3, dtype=backend.FLOAT)
    ccmask = (_dist(box) < 6).astype(backend.FLOAT)
    ones = xp.ones((box,) * 3, dtype=backend.FLOAT)

    motl = empty_motl(npart)
    for i in range(npart):
        motl["motl_idx"][i] = i + 1
        motl["subtomo_num"][i] = i + 1
        motl["halfset"][i] = "A"
        motl["phi"][i], motl["psi"][i], motl["the"][i] = 10.0, 20.0, 30.0

    kw = dict(refs={"A": ref}, mask=mask, ccmask=ccmask, rfilt=ones, pfilt=ones, bpf=ones,
              angincr=20, angiter=2, phi_angincr=20, phi_angiter=2, boxsize=box, tile=32)
    one = align_iteration_multigpu(motl, files, device_ids=[0], **kw)
    two = align_iteration_multigpu(motl, files, device_ids=[0, 0], **kw)   # 2 workers, 1 card

    for f in ("phi", "psi", "the", "x_shift", "y_shift", "z_shift", "score"):
        assert np.array_equal(one[f], two[f]), f"{f} differs between 1-device and 2-worker split"
