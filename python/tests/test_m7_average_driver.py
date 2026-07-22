# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b integration test: the in-process averaging driver runs a gold-standard iteration
and reconstructs the reference with a sensible FSC (functional, not oracle-parity)."""
import numpy as np

from stopgap_py import backend
from stopgap_py.filters.bandpass import bandpass_3d
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo import driver

BOX = 24


def _ref():
    xp = backend.xp
    x, y, z = xp.meshgrid(*[xp.arange(BOX, dtype=backend.FLOAT)] * 3, indexing="ij")
    return (xp.exp(-((x - 12) ** 2 + (y - 11) ** 2 + (z - 13) ** 2) / 12)
            + 0.15 * xp.sin(x / 3)).astype(backend.FLOAT)


def _dist():
    xp = backend.xp
    x, y, z = xp.meshgrid(*[xp.arange(BOX, dtype=backend.FLOAT)] * 3, indexing="ij")
    return xp.sqrt((x - 12) ** 2 + (y - 12) ** 2 + (z - 12) ** 2)


def _motl(n):
    m = empty_motl(n)
    for i in range(n):
        m["motl_idx"][i] = i + 1
        m["subtomo_num"][i] = i + 1
        m["halfset"][i] = "A" if i % 2 == 0 else "B"
        m["score"][i] = 1.0
    return m


def test_average_reconstructs_reference():
    xp = backend.xp
    ref = _ref()
    rng = np.random.default_rng(0)
    n = 8
    subtomos = {}
    for i in range(n):
        noise = xp.asarray(rng.standard_normal((BOX, BOX, BOX)).astype(np.float32)) * 0.3
        subtomos[i + 1] = (ref + noise).astype(backend.FLOAT)

    d = _dist()
    mask = (d < 9).astype(backend.FLOAT)
    ones = xp.ones((BOX, BOX, BOX), dtype=backend.FLOAT)
    cube = (0.5 * (1 + xp.cos(np.pi * xp.clip(d / 11, 0, 1)))).astype(backend.FLOAT)
    lpf_bp = bandpass_3d(BOX, 10, 2, 0, 1)

    out = driver.average_iteration(
        _motl(n), subtomos, mask, pfilt=ones, rfilt=ones, lpf_sphere=ones,
        cube_mask=cube, lpf_bandpass=lpf_bp, fthresh=100.0, symmetry="C1")

    assert out["counts"] == {"A": 4, "B": 4}
    # each half-map correlates with the (masked) reference
    rn = backend.to_numpy(ref) * backend.to_numpy(mask)
    for h in ("ref_A", "ref_B"):
        hm = backend.to_numpy(out[h]) * backend.to_numpy(mask)
        cc = (hm * rn).sum() / np.sqrt((hm ** 2).sum() * (rn ** 2).sum())
        assert cc > 0.6, f"{h} cc={cc}"
    # FSC starts high at low resolution and is a valid curve
    fsc = out["fsc"]
    assert fsc[0] > 0.5 and len(fsc) == BOX // 2
    # FOM map produced
    assert backend.to_numpy(out["fom"]).shape == (BOX, BOX, BOX)
