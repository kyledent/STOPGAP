# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""PCA classification — covariance/SVD path (ports of pca_covar_calculate_svd.m and the
kmeans clustering of sg_pca_kmeans_cluster.m).

The eigen-decomposition of the covariance matrix (voxels x particles) gives eigenvolumes
(left singular vectors, U) and singular values. **Parity notes:**
- singular values are deterministic → exact;
- eigenvectors carry a per-column **sign** ambiguity (SVD is only unique up to sign for
  distinct singular values, and up to rotations within degenerate subspaces) → compare
  sign-aligned;
- `kmeans` uses an RNG (MATLAB `kmeans(...,'replicates',5)`) → clustering is a D-14-class
  divergence (label permutation + RNG); parity is via cluster *agreement*, not exact labels.
"""
from __future__ import annotations

import numpy as np

from .. import backend


def covar_svd(covarmat, n_eigs=None):
    """SVD of the covariance matrix → (U, singular_values). ``svd(covarmat,'econ')``.

    ``U[:, j]`` are the eigenvolume vectors (before placing into the mask). Returns the
    first ``n_eigs`` columns if given.
    """
    xp = backend.xp
    A = xp.asarray(covarmat, dtype=backend.FLOAT)
    U, s, _ = xp.linalg.svd(A, full_matrices=False)      # econ
    if n_eigs is not None:
        U = U[:, :n_eigs]
        s = s[:n_eigs]
    return U, s


def eigenvolume(u_col, m_idx, boxsize):
    """Place an eigenvector into masked voxels and z-normalize. ``pca_covar_calculate_svd``.

    ``m_idx`` is a boolean mask (any layout); the eigenvector fills ``m_idx`` voxels
    (Fortran/column-major order to match MATLAB), then ``(v-mean)/std`` over those voxels.
    """
    xp = backend.xp
    u_col = backend.to_numpy(u_col).astype(np.float32)
    shape = (int(boxsize),) * 3 if np.isscalar(boxsize) else tuple(int(b) for b in boxsize)
    m = backend.to_numpy(m_idx).astype(bool)
    flat = np.zeros(int(np.prod(shape)), dtype=np.float32)
    order_idx = np.flatnonzero(m.ravel(order="F"))
    vals = (u_col - u_col.mean()) / u_col.std(ddof=1)
    flat[order_idx] = vals
    return backend.asarray(flat.reshape(shape, order="F"))


def align_sign(u, u_ref):
    """Flip each column of ``u`` to match the sign convention of ``u_ref`` (for parity)."""
    xp = backend.xp
    u = xp.asarray(u); u_ref = xp.asarray(u_ref)
    dots = (u * u_ref).sum(axis=0)
    return u * xp.sign(dots)[None, :]


def kmeans_cluster(eigenval, n_classes, seed=0, replicates=5):
    """k-means over eigen-coordinates → labels. RNG-dependent (see module note).

    Uses scikit-learn if available (n_init=replicates), else a small numpy Lloyd fallback.
    Labels are arbitrary up to permutation and depend on the RNG — NOT bit-parity with
    MATLAB; compare partitions via agreement.
    """
    X = backend.to_numpy(eigenval).astype(np.float64)
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_classes, n_init=replicates, random_state=seed).fit(X)
        return km.labels_ + 1                             # 1-based like MATLAB
    except Exception:
        rng = np.random.default_rng(seed)
        cent = X[rng.choice(len(X), n_classes, replace=False)]
        for _ in range(100):
            d = ((X[:, None, :] - cent[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            new = np.array([X[lab == k].mean(0) if np.any(lab == k) else cent[k]
                            for k in range(n_classes)])
            if np.allclose(new, cent):
                break
            cent = new
        return lab + 1
