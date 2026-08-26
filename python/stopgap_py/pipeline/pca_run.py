# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Top-level PCA-classification runner (M7b) — deprecated upstream, kept for parity.

For each incomplete job: load the motl and aligned subtomograms, build the data matrix (masked,
mean-normalised voxels × particles) from particles brought into the reference frame by their
motl poses, take its SVD (:func:`stopgap_py.pca.pca.covar_svd`), project particles onto the top
eigenvolumes and k-means the eigen-coordinates into classes, writing the class labels back to the
motl and the eigenvolumes. Resumable via ``completed_pca``.

STOPGAP deprecates PCA in favour of multi-reference alignment (see ``subtomo run --mode
ali_multiref``); this runner is provided for completeness. Classification is RNG-dependent
(k-means; D-14 class): parity is by cluster agreement, not exact labels.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..constants import MOTL_FIELDS
from ..geom.rotate import rotate_cubic
from ..geom.shift import shift_vol
from ..io.mrc import read_mrc, write_mrc
from ..io.motl import read_motl, write_motl
from ..io.params import JobLedger
from ..pca.pca import covar_svd, eigenvolume, kmeans_cluster

PCA_BLOCK = "stopgap_pca_parameters"
STAGES = ["completed_pca"]


def run_pca(param_path, paths, block=PCA_BLOCK):
    """Run all incomplete PCA jobs. ``paths(row)`` → ``{motl_in, motl_out, mask, subtomo(num),
    eigvol(k)}``; ``n_classes`` and ``n_eigs`` come from the row."""
    xp = backend.xp
    led = JobLedger(str(param_path), block, stages=STAGES)
    ran = 0
    while True:
        idx = led.next_job()
        if idx is None:
            break
        row = led.rows[idx]
        pth = paths(row)
        motl = read_motl(pth["motl_in"])
        mask = read_mrc(pth["mask"], xp_out=True)
        box = int(mask.shape[0])
        n_classes = int(row.get("n_classes", 2))
        n = len(motl["motl_idx"])
        n_eigs = min(int(row.get("n_eigs", 10)), max(n - 1, 1))
        # Fortran-order masked-voxel indices (matches eigenvolume's placement)
        m_flat = np.flatnonzero(backend.to_numpy(mask).ravel(order="F") > 0)

        cols = []
        for i in range(n):
            sub = read_mrc(pth["subtomo"](int(motl["subtomo_num"][i])), xp_out=True)
            x, y, z = (float(motl[k][i]) for k in ("x_shift", "y_shift", "z_shift"))
            phi, psi, the = (float(motl[k][i]) for k in ("phi", "psi", "the"))
            aligned = rotate_cubic(shift_vol(sub, [-x, -y, -z]), [-psi, -phi, -the])
            v = backend.to_numpy(aligned).ravel(order="F")[m_flat].astype(np.float64)
            v = (v - v.mean()) / (v.std(ddof=1) or 1.0)
            cols.append(v)
        data = np.stack(cols, axis=1)                       # (voxels × particles)

        U, _s = covar_svd(data, n_eigs)
        coords = data.T @ backend.to_numpy(U)               # (particles × n_eigs)
        labels = kmeans_cluster(coords, n_classes)

        new = {f: np.array(motl[f], copy=True) for f in MOTL_FIELDS}
        new["class"] = np.asarray(labels, dtype=float)
        write_motl(pth["motl_out"], new)
        for k in range(n_eigs):
            write_mrc(pth["eigvol"](k + 1), eigenvolume(U[:, k], mask > 0, box))
        led.complete(idx, "completed_pca")
        ran += 1
    return ran
