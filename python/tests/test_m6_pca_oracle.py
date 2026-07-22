# SPDX-License-Identifier: GPL-3.0-or-later
"""M6 oracle parity: PCA covariance SVD vs MATLAB (pca_covar_calculate_svd).

Oracle: cd parity && ./oracle_console.sh rungs/pca_svd.sgcmds dumps/pca_svd
Singular values are deterministic (exact); eigenvectors match up to the per-column sign
gauge (DIVERGENCE D-17). k-means clustering is RNG-dependent and not asserted bit-exact.
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.pca import pca

MAT = pathlib.Path(__file__).resolve().parents[2] / "parity" / "dumps" / "pca_svd" / "pca_svd_oracle.mat"


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def test_singular_values_exact():
    m = _load()
    _, s = pca.covar_svd(m["covar"].astype(np.float32))
    np.testing.assert_allclose(backend.to_numpy(s), m["sv"].ravel(), atol=1e-4)


def test_eigenvectors_match_up_to_sign():
    m = _load()
    U, _ = pca.covar_svd(m["covar"].astype(np.float32))
    Uref = m["U"].astype(np.float64)
    Ua = backend.to_numpy(pca.align_sign(U, backend.asarray(Uref.astype(np.float32))))
    np.testing.assert_allclose(Ua.astype(np.float64), Uref, atol=1e-4)


def test_kmeans_partitions_data():
    # not bit-parity (RNG); just that it produces a valid n_classes partition
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.3, (20, 2)), rng.normal(3, 0.3, (20, 2))])
    labels = pca.kmeans_cluster(X, 2, seed=0)
    assert set(labels) <= {1, 2} and len(set(labels)) == 2
