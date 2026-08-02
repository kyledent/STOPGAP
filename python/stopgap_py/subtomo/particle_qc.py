# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Per-particle quality metrics for **seed selection** in de-novo subtomogram averaging.

De-novo STA seeded from a *global average* aligns every particle to a featureless blob: the
average of randomly-oriented, missing-wedge subtomograms is low-pass and roughly spherical, so
there is no high-resolution feature for cross-correlation to lock onto, and alignment collapses
into reference bias + missing-wedge artefacts. Seeding instead from a **single good particle**
— compact, high-contrast, correctly sized, well-centred — gives the alignment real structure.

The problem is choosing that seed without knowing any orientations. The trick here is the
**spherical (radial) average**: it is *orientation-invariant*, so a particle's size / mass /
contrast can be measured and compared across the set with the pose unknown. And because every
particle in a tilt-series dataset shares the same missing-wedge geometry, the wedge attenuates
every radial profile the *same* way — a common-mode bias that cancels in a **ranking**. So
radial-profile QC is a fair, wedge-robust way to rank particle quality for seed picking.

Metrics per particle (all sign-independent — works for dark-on-light or light-on-dark):
  * ``contrast``     std(central region) / std(background shell)      — SNR-like signal strength
  * ``size``         radius of gyration of |density-mean| (central)   — particle radius (voxels)
  * ``volume``       # voxels deviating > k·σ_bg from background       — mass above noise
  * ``centered``     distance of the signal centroid from box centre  — mis-pick / edge detector
  * ``compact``      mean central signal² / mean signal²              — central concentration
  * ``radial``       the spherical-average profile g(r)               — the invariant it's built on

``rank_particles`` standardises these across the population and forms a transparent composite
(high contrast + compact + representative size + well-centred) to nominate the best seed(s).
Cheap: 887 × 48³ radial profiles run in seconds on CPU; backend-aware (numpy|cupy).
"""
from __future__ import annotations

import numpy as np

from .. import backend

_R_CACHE: dict = {}   # (box, center) -> (r3d, rint, nbins) reused across same-box particles


def _radius(box, center):
    """3D radius-from-centre array (+ its integer-binned form), cached per (box, centre)."""
    key = (tuple(int(b) for b in box), tuple(int(c) for c in center))
    hit = _R_CACHE.get(key)
    if hit is not None:
        return hit
    xp = backend.xp
    ax = [xp.arange(int(s), dtype=backend.FLOAT) - float(c) for s, c in zip(box, center)]
    G = xp.meshgrid(*ax, indexing="ij")
    r = xp.sqrt(sum(g * g for g in G))
    rint = xp.round(r).astype(xp.int64)
    nb = int(backend.to_numpy(rint.max())) + 1
    out = (r, rint, nb)
    _R_CACHE[key] = out
    return out


def radial_profile(vol, center=None):
    """Spherical (shell) average g(r) of ``vol`` about ``center`` (default box centre).

    Orientation-invariant: the profile is unchanged by rotating the particle, so it can be
    compared across particles whose poses are unknown. Returns ``(r_bins, g)`` on the backend.
    """
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    box = vol.shape
    if center is None:
        center = [s // 2 for s in box]
    _r, rint, nb = _radius(box, center)
    flat = rint.ravel()
    sums = xp.bincount(flat, weights=vol.ravel(), minlength=nb)
    cnts = xp.bincount(flat, minlength=nb)
    g = sums / xp.maximum(cnts, 1)
    return xp.arange(nb, dtype=backend.FLOAT), g


def particle_metrics(vol, r_central=0.33, r_bg=0.40, k_sigma=2.0):
    """Orientation-invariant quality metrics for one subtomogram → dict of python floats.

    ``r_central``/``r_bg`` are fractions of the box edge: the central sphere holds the particle,
    the shell beyond ``r_bg`` is background noise. ``k_sigma`` sets the signal threshold for the
    volume count. All metrics are sign-independent (built on |density − mean|).
    """
    xp = backend.xp
    vol = xp.asarray(vol, dtype=backend.FLOAT)
    box = vol.shape
    L = float(min(box))
    center = [s // 2 for s in box]
    r, _rint, _nb = _radius(box, center)

    mean = vol.mean()
    dev = xp.abs(vol - mean)                      # sign-independent signal magnitude
    cen_m = r < (r_central * L)
    bg_m = r > (r_bg * L)

    std_bg = vol[bg_m].std()
    std_bg = std_bg if float(backend.to_numpy(std_bg)) > 1e-12 else xp.asarray(1.0, dtype=backend.FLOAT)
    contrast = vol[cen_m].std() / std_bg          # central SNR (sign-independent)

    # one supra-noise SIGNAL mask drives size/volume/centred together
    signal = (dev > (k_sigma * std_bg)) & (r < (r_bg * L))
    volume = int(backend.to_numpy(signal.sum()))

    w = (dev * signal)                            # dev-weighted signal (down-weights ringing)
    wsum = w.sum()
    if float(backend.to_numpy(wsum)) > 1e-12:
        ax = [xp.arange(int(s), dtype=backend.FLOAT) for s in box]
        Gc = xp.meshgrid(*ax, indexing="ij")
        centroid = [(w * g).sum() / wsum for g in Gc]                     # signal centre of mass
        centered = float(np.sqrt(sum((float(backend.to_numpy(cc)) - c) ** 2
                                      for cc, c in zip(centroid, center))))
        # size = radius of gyration about the particle's OWN centroid (translation-invariant,
        # so it is intrinsic particle radius, decoupled from centering)
        rg2 = sum((w * (g - cc) ** 2).sum() for g, cc in zip(Gc, centroid)) / wsum
        size = float(backend.to_numpy(xp.sqrt(rg2)))
    else:
        size = 0.0
        centered = float(L)

    # compactness = central signal power / whole-box signal power
    d2 = dev ** 2
    compact = float(backend.to_numpy(d2[cen_m].mean() / xp.maximum(d2.mean(), 1e-12)))

    return {
        "contrast": float(backend.to_numpy(contrast)),
        "size": size,
        "volume": volume,
        "centered": centered,
        "compact": compact,
    }


def rank_particles(subs, **kw):
    """Rank particles by a composite seed-quality score → list of dicts, best first.

    ``subs`` is ``{id: volume}``. Each entry gets its raw metrics plus a ``seed_score`` formed
    from population z-scores: **+contrast +compact**, **−|size−median|** (representative, not an
    outlier aggregate/fragment), **−centered** (well-centred). Transparent and adjustable; the
    raw metrics are returned too so a caller can filter on its own criteria.
    """
    ids = list(subs.keys())
    rows = [{"id": i, **particle_metrics(subs[i], **kw)} for i in ids]

    def z(key, arr):
        a = np.array([r[key] for r in rows], dtype=np.float64)
        s = a.std()
        return (a - a.mean()) / (s if s > 1e-12 else 1.0)

    zc = z("contrast", rows)
    zk = z("compact", rows)
    zv = z("centered", rows)
    sizes = np.array([r["size"] for r in rows], dtype=np.float64)
    med = np.median(sizes)
    sz_spread = np.median(np.abs(sizes - med)) or 1.0
    z_sizedev = np.abs(sizes - med) / (1.4826 * sz_spread)   # robust z of |size-median|

    for i, r in enumerate(rows):
        r["seed_score"] = float(zc[i] + zk[i] - z_sizedev[i] - zv[i])
    rows.sort(key=lambda r: r["seed_score"], reverse=True)
    return rows
