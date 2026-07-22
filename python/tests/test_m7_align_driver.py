# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b integration test: the in-process alignment driver runs a full iteration and
recovers a known alignment (functional, not an oracle-parity test — it exercises the
validated pieces chained together)."""
import numpy as np

from stopgap_py import backend
from stopgap_py.geom.rotate import rotate_vol
from stopgap_py.io.motl import empty_motl
from stopgap_py.subtomo import driver


def _asymmetric_ref(box=24):
    xp = backend.xp
    x, y, z = xp.meshgrid(*[xp.arange(box, dtype=backend.FLOAT)] * 3, indexing="ij")
    # an off-centre blob + gradient -> orientation is well defined
    return (xp.exp(-((x - 13) ** 2 + (y - 11) ** 2 + (z - 12.5) ** 2) / 10)
            + 0.15 * xp.sin(x / 3) + 0.1 * y / box).astype(backend.FLOAT)


def _dist(box):
    xp = backend.xp
    x, y, z = xp.meshgrid(*[xp.arange(box, dtype=backend.FLOAT)] * 3, indexing="ij")
    return xp.sqrt((x - box // 2) ** 2 + (y - box // 2) ** 2 + (z - box // 2) ** 2)


def _motl(phi=0.0, psi=0.0, the=0.0):
    m = empty_motl(1)
    m["motl_idx"][0] = 1; m["tomo_num"][0] = 1; m["subtomo_num"][0] = 1
    m["halfset"][0] = "A"
    m["phi"][0], m["psi"][0], m["the"][0] = phi, psi, the
    return m


def test_alignment_recovers_identity():
    xp = backend.xp
    box = 24
    ref = _asymmetric_ref(box)
    subtomo = ref                                   # identity: best orientation is no-rotation
    d = _dist(box)
    mask = xp.exp(-(d ** 2) / 60).astype(backend.FLOAT)
    mask = xp.where(mask < np.exp(-2), xp.asarray(0, dtype=backend.FLOAT), mask)
    ccmask = (d < 6).astype(backend.FLOAT)
    ones = xp.ones((box, box, box), dtype=backend.FLOAT)

    motl = _motl()
    new = driver.align_iteration(
        motl, {1: subtomo}, {"A": ref}, mask, ccmask,
        rfilt=ones, pfilt=ones, bpf=ones,
        angincr=15, angiter=1, phi_angincr=15, phi_angiter=1, boxsize=box)

    # the driver ran and wrote a result
    assert new["score"][0] > 0.5                    # strong self-correlation
    # the recovered orientation, applied to the reference, matches the subtomo well
    rec = rotate_vol(ref, (new["phi"][0], new["psi"][0], new["the"][0]))
    cc = float((backend.to_numpy(rec) * backend.to_numpy(subtomo)).sum()
               / np.sqrt((backend.to_numpy(rec) ** 2).sum() * (backend.to_numpy(subtomo) ** 2).sum()))
    assert cc > 0.9


def test_alignment_improves_perturbed_orientation():
    # subtomo is the reference rotated by a small in-plane angle; the search around the
    # (wrong) starting orientation should find an orientation that aligns ref -> subtomo.
    xp = backend.xp
    box = 24
    ref = _asymmetric_ref(box)
    subtomo = rotate_vol(ref, (15.0, 0.0, 0.0))     # rotate the reference by phi=15
    d = _dist(box)
    mask = xp.where(xp.exp(-(d ** 2) / 60) < np.exp(-2), xp.asarray(0, dtype=backend.FLOAT),
                    xp.exp(-(d ** 2) / 60)).astype(backend.FLOAT)
    ccmask = (d < 6).astype(backend.FLOAT)
    ones = xp.ones((box, box, box), dtype=backend.FLOAT)

    new = driver.align_iteration(
        _motl(), {1: subtomo}, {"A": ref}, mask, ccmask,
        rfilt=ones, pfilt=ones, bpf=ones,
        angincr=15, angiter=1, phi_angincr=15, phi_angiter=2, boxsize=box)

    rec = rotate_vol(ref, (new["phi"][0], new["psi"][0], new["the"][0]))
    cc = float((backend.to_numpy(rec) * backend.to_numpy(subtomo)).sum()
               / np.sqrt((backend.to_numpy(rec) ** 2).sum() * (backend.to_numpy(subtomo) ** 2).sum()))
    assert cc > 0.9                                 # found an aligning orientation
