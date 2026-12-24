# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Prepare a pair of half maps as alignment references — port of load_subtomo_references.m.

Averages are written unsymmetrised and unweighted, so everything here happens each time they are
loaded: apply the point group, weight each half by sqrt(2|FSC| / (1 + |FSC|)) of the mask-corrected
FSC between them, optionally replace both by their mean, optionally take the Laplacian.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..geom.grids import distance_array
from ..geom.symmetry import symmetrize_volume
from .fsc import phase_randomized_fsc

# sg_get_subtomo_settings.m
FSC_FOURIER_CUTOFF = 5
FSC_N_REPEATS = 5


def corrected_fsc(ref_a, ref_b, mask, symmetry="C1", fourier_cutoff=FSC_FOURIER_CUTOFF,
                  n_repeats=FSC_N_REPEATS, seed=0):
    """Mask-corrected FSC for weighting. All ones if any shell is undefined (an empty half, a
    degenerate mask), i.e. no weighting, which is what ``final_average.m`` falls back to."""
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.asarray(phase_randomized_fsc(ref_a, ref_b, mask, fourier_cutoff, n_repeats=n_repeats,
                                               symmetry=symmetry, seed=seed)[0], dtype=np.float64)
    return corr if np.all(np.isfinite(corr)) else np.ones_like(corr)


def reference_weight(corr_fsc, box):
    """Radial filter ``sqrt(2|FSC| / (1 + |FSC|))`` (centred layout), linear between shells and zero
    from ``len(corr_fsc)`` Fourier pixels outwards, as ``tom_sph2cart`` spreads it in STOPGAP."""
    f = np.abs(np.asarray(corr_fsc, dtype=np.float64))
    w = np.append(np.sqrt(2 * f / (1 + f)), 0.0)
    r = backend.to_numpy(distance_array((box,) * 3, 1))
    return backend.asarray(np.interp(r, np.arange(w.size), w, right=0.0).astype(np.float32))


def prepare_references(ref_a, ref_b, mask, symmetry="C1", ignore_halfsets=False, laplacian=False,
                       fsc_weight=True, seed=0):
    """Half maps as read from disk → ``{"A": ..., "B": ...}`` ready to align to.

    ``ignore_halfsets`` aligns every particle to the mean of the two weighted halves. ``laplacian``
    takes :func:`del2` of the references; the particles then need it too.
    """
    xp = backend.xp
    refs = {"A": symmetrize_volume(xp.asarray(ref_a, dtype=backend.FLOAT), symmetry),
            "B": symmetrize_volume(xp.asarray(ref_b, dtype=backend.FLOAT), symmetry)}
    if fsc_weight:
        w = xp.fft.ifftshift(reference_weight(corrected_fsc(refs["A"], refs["B"], mask, seed=seed),
                                              refs["A"].shape[0]))
        refs = {h: xp.real(xp.fft.ifftn(xp.fft.fftn(v) * w)).astype(backend.FLOAT) for h, v in refs.items()}
    if ignore_halfsets:
        refs["A"] = refs["B"] = (refs["A"] + refs["B"]) / 2
    if laplacian:
        refs = {h: del2(v) for h, v in refs.items()}
    return refs


def del2(vol):
    """MATLAB ``del2`` with unit spacing: the sum of second differences over ``2 * ndim``. End planes are
    extrapolated linearly from the two planes inside them."""
    xp = backend.xp
    v = xp.asarray(vol, dtype=backend.FLOAT)
    out = xp.zeros_like(v)
    for ax in range(v.ndim):
        u = xp.moveaxis(v, ax, 0)
        g = xp.empty_like(u)
        g[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / 2
        g[0], g[-1] = 2 * g[1] - g[2], 2 * g[-2] - g[-3]
        out += xp.moveaxis(g, 0, ax)
    return out / v.ndim


class LaplacianView:
    """``{subtomo_num: volume}`` that yields :func:`del2` of each volume when it is read."""

    def __init__(self, volumes):
        self._v = volumes

    def __getitem__(self, key):
        return del2(self._v[key])


def split_single_halfset(motl, seed=0):
    """Random, even A/B split for averaging a motivelist whose particles all carry one half-set label
    (``randomize_halfsets.m``). By ``motl_idx``, so all entries of a particle stay together."""
    ids = np.unique(motl["motl_idx"])
    labels = np.random.default_rng(seed).permutation(np.resize(np.array(["A", "B"], dtype=object), ids.size))
    out = dict(motl)
    out["halfset"] = labels[np.searchsorted(ids, motl["motl_idx"])]
    return out
