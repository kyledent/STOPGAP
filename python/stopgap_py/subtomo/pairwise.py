# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Wedge-aware pairwise correlation to find like-oriented subtomograms (seed building, Tool #2).

De-novo STA seeded from a global blob has no high-resolution feature to align to (→ reference
bias + missing-wedge artefacts). A better seed is the average of a group of particles that are
already in **similar orientations** — that average has real structure. This module finds such a
group by pairwise correlation, **missing-wedge aware**.

**The wedge trap + the fix (Constrained Cross-Correlation; Förster et al. 2008,
doi:10.1016/j.jsb.2008.01.005).** Each subtomogram misses a wedge of Fourier space. A naïve CC
is dominated by *wedge overlap* — particles at matching tilt-geometry correlate because their
wedges align, not their structures. The fix is to correlate and normalise only over the
*observed* Fourier region. Here every subtomo is extracted without rotation, so all share the
same wedge in the lab frame: it is common-mode, and a per-particle-normalised, band-passed
cross-correlation over the observed region **is** a constrained CC (the wedge-zeroed frequencies
contribute nothing to either the numerator or each particle's norm). Passing an explicit
``fmask`` (band-pass × wedge) makes the constraint explicit and handles any leakage.

Because in-plane rotation about the (lab-Z) tilt axis leaves the wedge invariant, matching
particles up to an about-Z rotation is wedge-consistent (an optional extension); the core here
searches translation only, which already groups particles in near-identical 3-D poses — enough to
build a structured seed.

Pipeline: pre-filter with Tool #1 (`particle_qc.rank_particles`) to the top-M cleanest particles,
`cc_matrix` them, `star_cluster` the tightest coherent group, `cluster_seed` averages it → seed.
"""
from __future__ import annotations

import numpy as np

from .. import backend

_BALL: dict = {}   # (box, radius) -> centred boolean ball, for shift restriction


def _shift_ball(box, radius):
    key = (tuple(int(b) for b in box), float(radius))
    hit = _BALL.get(key)
    if hit is not None:
        return hit
    xp = backend.xp
    ax = [xp.arange(int(s), dtype=backend.FLOAT) - int(s) // 2 for s in box]
    G = xp.meshgrid(*ax, indexing="ij")
    ball = (sum(g * g for g in G) <= radius * radius)
    _BALL[key] = ball
    return ball


def _prep(vol, fmask, rmask=None):
    """Masked, DC-removed FFT of a subtomo + its observed-region norm (reused across pairs).

    ``rmask`` is an optional *real-space* mask (e.g. a soft ball around the particle): correlating
    the whole box lets the surrounding solvent noise dominate the normalisation, so a real-space
    mask that concentrates on the particle is essential at low SNR (it is what the FLCF aligner
    does). The mask is applied to the mean-subtracted volume before the FFT.
    """
    xp = backend.xp
    v = xp.asarray(vol, dtype=backend.FLOAT)
    if rmask is not None:
        rmask = xp.asarray(rmask, dtype=backend.FLOAT)
        v = (v - v.mean()) * rmask
    F = xp.fft.fftn(v)
    if fmask is not None:
        F = F * xp.asarray(fmask, dtype=backend.FLOAT)
    F = F.copy()
    F[0, 0, 0] = 0                                   # drop DC (subtract mean over observed region)
    norm = xp.sqrt((xp.abs(F) ** 2).sum() / F.size)
    norm = norm if float(backend.to_numpy(norm)) > 1e-12 else xp.asarray(1.0, dtype=backend.FLOAT)
    return F.astype(backend.COMPLEX), norm


def _peak(FA, na, FB, nb, ball):
    """Normalised constrained CC map peak within ``ball`` → (cc, shift)."""
    xp = backend.xp
    cc = xp.real(xp.fft.ifftn(xp.conj(FA) * FB)) / (na * nb)
    cc = xp.fft.fftshift(cc)                          # zero-shift → box centre
    ccm = xp.where(ball, cc, xp.asarray(-1e30, dtype=backend.FLOAT))
    idx = int(backend.to_numpy(xp.argmax(ccm)))
    peak = float(backend.to_numpy(cc.ravel()[idx]))
    c = np.unravel_index(idx, cc.shape)
    cen = [s // 2 for s in cc.shape]
    return peak, tuple(int(ci - ce) for ci, ce in zip(c, cen))


def constrained_cc(a, b, fmask=None, rmask=None, max_shift=None):
    """Wedge-aware normalised cross-correlation of two subtomos over translation → (cc, shift).

    ``fmask`` is an optional Fourier mask (band-pass × wedge) in ``fftn`` layout; without it the
    data's own wedge zeros still make the score constrained to the observed region. ``rmask`` is
    an optional real-space particle mask (essential at low SNR — see :func:`_prep`). ``max_shift``
    (voxels; default box/6) restricts the translational search to keep near-centred matches.
    """
    box = tuple(int(s) for s in np.asarray(backend.to_numpy(a)).shape)
    r = (min(box) // 6) if max_shift is None else max_shift
    ball = _shift_ball(box, r)
    FA, na = _prep(a, fmask, rmask)
    FB, nb = _prep(b, fmask, rmask)
    return _peak(FA, na, FB, nb, ball)


def cc_matrix(subs, fmask=None, rmask=None, max_shift=None):
    """Symmetric wedge-aware CC matrix over a set of subtomos → (ids, M).

    Each particle's masked FFT is computed once, then every pair is a single ifftn — O(n²) ifftns
    for n particles (cheap for the top-M from Tool #1). ``M[i,j]`` = best constrained CC (over the
    restricted shift) between particles ``ids[i]`` and ``ids[j]``; diagonal = 1. ``rmask`` = a
    real-space particle mask (recommended at low SNR).
    """
    ids = list(subs.keys())
    n = len(ids)
    any_vol = subs[ids[0]]
    box = tuple(int(s) for s in np.asarray(backend.to_numpy(any_vol)).shape)
    r = (min(box) // 6) if max_shift is None else max_shift
    ball = _shift_ball(box, r)
    preps = [_prep(subs[i], fmask, rmask) for i in ids]
    M = np.eye(n, dtype=np.float64)
    for i in range(n):
        FA, na = preps[i]
        for j in range(i + 1, n):
            FB, nb = preps[j]
            cc, _ = _peak(FA, na, FB, nb, ball)
            M[i, j] = M[j, i] = cc
    return ids, M


def auto_threshold(M, k=3.0):
    """Relative CC threshold from the off-diagonal distribution: ``median + k·(1.4826·MAD)``.

    The constrained-CC magnitude is SNR-dependent (an absolute cutoff is fragile across datasets),
    but like-oriented pairs sit in the upper tail. Uses the **robust** median + MAD (not mean +
    std) so it keys off the low-CC *noise baseline* — the majority of pairs — and stays valid even
    when the like-oriented cluster is a large fraction of pairs (which inflates mean/std). Use for
    real data; pass an absolute float when the scale is known.
    """
    n = M.shape[0]
    off = M[~np.eye(n, dtype=bool)]
    med = float(np.median(off))
    mad = float(np.median(np.abs(off - med)))
    return med + k * 1.4826 * mad


def _resolve_thr(M, threshold):
    return auto_threshold(M) if threshold is None else float(threshold)


def star_cluster(ids, M, threshold=None, min_size=5):
    """Largest *coherent* group: the hub particle with the most above-threshold neighbours + them.

    Every member correlates with the hub above ``threshold`` (``None`` → :func:`auto_threshold`)
    → a group in one consistent orientation (unlike connected components, which can chain across
    orientations). Returns ``(hub_id, member_ids, mean_cc)`` or ``None`` if below ``min_size``.
    """
    threshold = _resolve_thr(M, threshold)
    A = (M > threshold)
    np.fill_diagonal(A, False)
    deg = A.sum(1)
    hub = int(np.argmax(deg))
    members = [hub] + list(np.where(A[hub])[0])
    if len(members) < min_size:
        return None
    sub = M[np.ix_(members, members)]
    mean_cc = float((sub.sum() - len(members)) / (len(members) * (len(members) - 1)))
    return ids[hub], [ids[k] for k in members], mean_cc


def connected_clusters(ids, M, threshold=None, min_size=5):
    """All connected components of the CC graph (edge if CC>threshold), largest first."""
    n = len(ids)
    threshold = _resolve_thr(M, threshold)
    A = (M > threshold)
    np.fill_diagonal(A, False)
    seen = np.zeros(n, dtype=bool)
    out = []
    for s in range(n):
        if seen[s]:
            continue
        stack = [s]; comp = []
        seen[s] = True
        while stack:
            u = stack.pop(); comp.append(u)
            for v in np.where(A[u] & ~seen)[0]:
                seen[v] = True; stack.append(int(v))
        if len(comp) >= min_size:
            out.append([ids[k] for k in comp])
    out.sort(key=len, reverse=True)
    return out


def cluster_seed(subs, ids_subset=None, fmask=None, rmask=None, threshold=None,
                 min_size=5, max_shift=None):
    """Build a structured seed from the tightest like-oriented cluster.

    Restricts to ``ids_subset`` (e.g. Tool #1's top-M), builds the wedge-aware CC matrix (with a
    real-space particle ``rmask`` — strongly recommended at low SNR), finds the ``star_cluster``,
    aligns its members to the hub (integer shift from the constrained CC) and averages → the seed.
    Returns ``dict(seed, hub, members, mean_cc, n)`` or ``None``.
    """
    xp = backend.xp
    sub = subs if ids_subset is None else {i: subs[i] for i in ids_subset}
    ids, M = cc_matrix(sub, fmask=fmask, rmask=rmask, max_shift=max_shift)
    cl = star_cluster(ids, M, threshold=threshold, min_size=min_size)
    if cl is None:
        return None
    hub, members, mean_cc = cl
    box = subs[hub].shape
    acc = xp.zeros(tuple(int(s) for s in box), dtype=backend.FLOAT)
    for m in members:
        if m == hub:
            shift = (0, 0, 0)
        else:
            _cc, shift = constrained_cc(subs[hub], subs[m], fmask=fmask, rmask=rmask,
                                        max_shift=max_shift)
        v = xp.asarray(subs[m], dtype=backend.FLOAT)
        acc = acc + xp.roll(v, shift, axis=(0, 1, 2))
    seed = acc / len(members)
    off = M[~np.eye(len(ids), dtype=bool)]
    return {"seed": seed, "hub": hub, "members": members, "mean_cc": mean_cc, "n": len(members),
            "ids": ids, "M": M, "offdiag_median": float(np.median(off)), "offdiag_max": float(off.max())}
