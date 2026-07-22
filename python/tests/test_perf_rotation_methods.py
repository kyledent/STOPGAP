# SPDX-License-Identifier: GPL-3.0-or-later
"""D-16 / P-6: the fast rotation (map_coordinates) must equal the faithful gather
reference (and hence the oracle) to round-off — including worst-case boundaries.
Speed is measured/benchmarked separately (see PERFORMANCE.md); this asserts equivalence.
"""
import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import rotate

EULERS = [(0, 0, 0), (37, 12, 84), (30, 45, 90), (10, 80, 5), (135, 225, 60)]


@pytest.mark.parametrize("eul", EULERS)
def test_fast_equals_gather(eul):
    xp = backend.xp
    rng = np.random.default_rng(0)
    vol = xp.asarray(rng.standard_normal((20, 20, 20)).astype(np.float32))
    fast = backend.to_numpy(rotate.rotate_vol(vol, eul, method="fast"))
    gather = backend.to_numpy(rotate.rotate_vol(vol, eul, method="gather"))
    np.testing.assert_allclose(fast, gather, atol=1e-5)


@pytest.mark.parametrize("eul", EULERS)
def test_fast_equals_gather_worst_case_boundary(eul):
    # all-ones: maximal contrast at the domain edge (where hard-zero vs soft-blend differ)
    xp = backend.xp
    vol = xp.ones((20, 20, 20), dtype=backend.FLOAT)
    fast = backend.to_numpy(rotate.rotate_vol(vol, eul, method="fast"))
    gather = backend.to_numpy(rotate.rotate_vol(vol, eul, method="gather"))
    np.testing.assert_allclose(fast, gather, atol=1e-5)


def test_identity_bit_exact_both_methods():
    xp = backend.xp
    vol = xp.asarray(np.arange(20 ** 3, dtype=np.float32).reshape(20, 20, 20))
    for method in ("fast", "gather"):
        got = backend.to_numpy(rotate.rotate_vol(vol, (0, 0, 0), method=method))
        np.testing.assert_array_equal(got, backend.to_numpy(vol))
