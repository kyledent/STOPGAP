# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Reference NumPy implementation of STOPGAP's phase-randomised, mask-corrected FSC.

This is the *study* implementation used by ``run_fsc_study.py`` to characterise the
low-frequency dip reported in STOPGAP FSC curves. It is a line-by-line port of
``src/func/calculate_fsc.m`` with the shell-boundary convention selectable:

``boundary="stock"``
    Upstream: randomise ``R > fourier_cutoff``, protect shells ``1..fourier_cutoff-1``.
    Shell ``fourier_cutoff`` (radii ``[cutoff-1, cutoff)``) then contains **no**
    randomised voxels yet is still pushed through ``(fsc-rfsc)/(1-rfsc)``.

``boundary="fixed"``
    Patched: randomise ``R >= fourier_cutoff``, protect shells ``1..fourier_cutoff``.
    Shell ``fourier_cutoff`` is the last fully unrandomised shell, ``fourier_cutoff+1``
    the first fully randomised one.

Everything is float64 (MATLAB double), single-threaded NumPy — the maps are 32^3.
"""
from __future__ import annotations

import numpy as np

try:                                    # multithreaded FFTs make the fine grids tractable
    import scipy.fft as _sfft

    def _fftn(a):
        return _sfft.fftn(a, workers=-1)

    def _ifftn(a):
        return _sfft.ifftn(a, workers=-1)
except Exception:                       # pragma: no cover - numpy fallback
    _fftn, _ifftn = np.fft.fftn, np.fft.ifftn

# Phase randomisation must be restricted to the Fourier coefficients that carry measured
# data. On a natively-sampled map that is the whole volume (default None = no restriction).
# On an INTERPOLATED (Fourier zero-padded) map the measured coefficients occupy a CUBE of
# half-width `native_box/2` — not a sphere, so a radial cap is wrong — and the rest is
# padding. Shuffling padding into the measured region would replace real phases with the
# arbitrary phase of an empty coefficient.
#
# NB an amplitude threshold does NOT identify the padding: writing the interpolated map as
# float32 MRC sprinkles quantisation noise (~1e-7 relative) over the whole volume, which on
# these maps put 7.2e6 coefficients above a 1e-12 threshold instead of the true ~3.6e4. The
# support is therefore taken from the known geometry (`study_config.Dataset.fourier_support`),
# not from the data.
_DEFAULT_PR_MAX = None
_DEFAULT_PR_SUPPORT = None


def set_default_pr_max(radius):     # explicit radial cap, if a caller wants one
    global _DEFAULT_PR_MAX
    _DEFAULT_PR_MAX = radius


def set_default_pr_support(mask_or_fn):
    """Coefficients that may be randomised: a boolean FFT-layout mask, a callable
    ``shape -> mask|None`` (needed because the padding study changes the box), or None."""
    global _DEFAULT_PR_SUPPORT
    _DEFAULT_PR_SUPPORT = mask_or_fn


# ----------------------------------------------------------------------------------
# Geometry (ports of sg_distancearray.m / sg_sphere.m)
# ----------------------------------------------------------------------------------


def distance_array(shape, pixelsize=1.0):
    """``sg_distancearray``: radial distance from the box centre, centred layout."""
    axes = [np.arange(-(d // 2), -(d // 2) + d, dtype=np.float64) for d in shape]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    return np.sqrt(x * x + y * y + z * z) * pixelsize


def sphere(dims, radius, sigma=0.0, center=None):
    """``sg_sphere``: hard sphere of ``radius`` with a Gaussian taper of width ``sigma``.

    Taper (upstream, exactly): outside the radius the value is
    ``exp(-((d - radius)/sigma)^2)`` — a Gaussian in ``(d-radius)/sigma`` with **no**
    factor of 2 in the exponent — truncated to 0 below ``exp(-2)``. So the soft edge
    reaches zero at ``d = radius + sqrt(2)*sigma`` (1.414*sigma, not 2*sigma).
    """
    dims = np.atleast_1d(np.asarray(dims, dtype=int))
    if dims.size == 1:
        dims = np.repeat(dims, 3)
    if dims.size != 3:
        raise ValueError("ACHTUNG!!! Invalid number of dimensions!!!")
    if center is None:
        center = dims // 2  # MATLAB floor(dims/2)+1, 0-based here
    center = np.asarray(center, dtype=np.float64)

    axes = [np.arange(d, dtype=np.float64) - c for d, c in zip(dims, center)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    dist = np.sqrt(x * x + y * y + z * z)

    out = (dist <= radius).astype(np.float64)
    if sigma != 0:
        idx = dist > radius
        out[idx] = np.exp(-(((dist[idx] - radius) / sigma) ** 2))
        out[out < np.exp(-2.0)] = 0.0
    return out


def cosine_sphere(dims, radius, edge):
    """Sphere with a raised-cosine edge of width ``edge`` px (1 -> 0 over [r, r+edge]).

    Not a STOPGAP function — used only to test the alternative reading of "fall-off
    over ~2 px" against :func:`sphere`.
    """
    dims = np.atleast_1d(np.asarray(dims, dtype=int))
    if dims.size == 1:
        dims = np.repeat(dims, 3)
    center = dims // 2
    axes = [np.arange(d, dtype=np.float64) - c for d, c in zip(dims, center)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    dist = np.sqrt(x * x + y * y + z * z)
    out = np.zeros(dist.shape, dtype=np.float64)
    out[dist <= radius] = 1.0
    ramp = (dist > radius) & (dist <= radius + edge)
    out[ramp] = 0.5 * (1.0 + np.cos(np.pi * (dist[ramp] - radius) / edge))
    return out


def mask_ft_profile(mask, n_shells=None):
    """Radial profile of ``|FT(mask)|`` normalised to its DC value, per 1-px shell.

    The mask multiplies the map in real space, i.e. **convolves** it in Fourier space
    with this kernel: it is the width of this profile (in shells) that sets how far
    unrandomised signal leaks across the phase-randomisation cutoff.
    """
    mask = np.asarray(mask, dtype=np.float64)
    idx, _, n = shell_index(mask.shape, n_shells)
    ft = np.abs(_fftn(mask))
    counts = _bin_sums(np.ones_like(ft), idx, n)
    prof = _bin_sums(ft, idx, n) / np.maximum(counts, 1)
    return prof / ft.ravel()[0]


def mask_footprint_shells(mask, frac=0.1, n_shells=None):
    """Shell radius at which the mask's Fourier kernel has fallen below ``frac`` of DC.

    A crude but robust "contamination half-width": shells within roughly this distance
    of the phase-randomisation cutoff still see unrandomised signal after masking.
    """
    prof = mask_ft_profile(mask, n_shells)
    below = np.flatnonzero(prof < frac)
    if below.size == 0:
        return float(prof.size)
    # first shell that is below frac AND stays below
    k = below[0]
    while k + 1 < prof.size and prof[k + 1] >= frac:
        nxt = np.flatnonzero(prof[k + 1:] < frac)
        if nxt.size == 0:
            return float(prof.size)
        k = k + 1 + nxt[0]
    return float(k + 1)


def pad_volume(vol, new_box):
    """Zero-pad a cubic volume to ``new_box``, keeping the FFT centre convention.

    The centre voxel (index ``floor(n/2)``) of the input is placed on the centre voxel
    of the output, so the padded volume has the same phase origin.
    """
    n = vol.shape[0]
    if new_box == n:
        return vol.astype(np.float64, copy=True)
    if new_box < n:
        raise ValueError("new_box must be >= current box")
    out = np.zeros((new_box,) * 3, dtype=np.float64)
    off = (new_box // 2) - (n // 2)
    out[off:off + n, off:off + n, off:off + n] = vol
    return out


# ----------------------------------------------------------------------------------
# FSC core (port of src/func/calculate_fsc.m)
# ----------------------------------------------------------------------------------


def shell_index(shape, n_shells=None):
    """Per-voxel Fourier-shell index (0-based) in FFT layout, plus the radius array.

    Shell ``i`` (1-based) spans radii ``[i-1, i)``, i.e. ``floor(R) == i-1``. Returning an
    index map instead of a list of boolean masks turns the per-shell sums into a single
    ``bincount`` pass — the list-of-masks form costs one full array scan *per shell*, which
    is unaffordable once the box is a few hundred voxels (a 240³ box has 120 shells).
    """
    if n_shells is None:
        n_shells = shape[0] // 2
    R = np.fft.ifftshift(distance_array(shape, 1.0))
    idx = np.floor(R).astype(np.int32)
    idx[idx > n_shells - 1] = n_shells          # overflow bin, dropped by the callers
    return idx, R, n_shells


def shell_masks(shape, n_shells=None):
    """Backwards-compatible list-of-masks form (small boxes only)."""
    idx, R, n = shell_index(shape, n_shells)
    return [idx == i for i in range(n)], R


def _bin_sums(arr, idx, n_shells):
    return np.bincount(idx.ravel(), weights=np.ascontiguousarray(arr, dtype=np.float64).ravel(),
                       minlength=n_shells + 1)[:n_shells]


def _shell_sums_idx(fa, fb, idx, n_shells):
    """FSC per shell from two Fourier volumes. Only Re(A·conj(B)) is needed, because the
    intensity sums are real, so ``Re(Σ AB / sqrt(ΣIa·ΣIb)) = Σ Re(AB) / sqrt(...)``."""
    ab = _bin_sums(np.real(fa) * np.real(fb) + np.imag(fa) * np.imag(fb), idx, n_shells)
    ia = _bin_sums(np.abs(fa) ** 2, idx, n_shells)
    ib = _bin_sums(np.abs(fb) ** 2, idx, n_shells)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ab / np.sqrt(ia * ib)


def _shell_sums(ab, ia, ib, masks):
    n = len(masks)
    ab_a = np.empty(n, dtype=np.complex128)
    ia_a = np.empty(n, dtype=np.float64)
    ib_a = np.empty(n, dtype=np.float64)
    for i, m in enumerate(masks):
        ab_a[i] = ab[m].sum()
        ia_a[i] = ia[m].sum()
        ib_a[i] = ib[m].sum()
    return np.real(ab_a / np.sqrt(ia_a * ib_a))


def plain_fsc(ref_a, ref_b, mask, idx=None, n_shells=None):
    """Masked FSC over 1-px shells (the deterministic part of ``calculate_fsc``)."""
    a = np.asarray(ref_a, dtype=np.float64)
    b = np.asarray(ref_b, dtype=np.float64)
    if idx is None:
        idx, _, n_shells = shell_index(a.shape, n_shells)
    elif n_shells is None:
        n_shells = int(idx.max())
    return _shell_sums_idx(_fftn(a * mask), _fftn(b * mask), idx, n_shells)


def fsc_phase_randomized(ref_a, ref_b, mask, fourier_cutoff, n_repeats=10,
                         boundary="stock", seed=0, n_shells=None, pr_max_radius=None,
                         pr_support=None):
    """Phase-randomised, mask-corrected FSC. Returns a dict of curves + diagnostics.

    ``symmetry`` is intentionally omitted (all study maps are C1); symmetrise the
    inputs beforehand if needed. ``boundary`` selects "stock" or "fixed" (see module
    docstring).
    """
    if boundary not in ("stock", "fixed"):
        raise ValueError("boundary must be 'stock' or 'fixed'")

    a = np.asarray(ref_a, dtype=np.float64)
    b = np.asarray(ref_b, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    idx, R, n_shells = shell_index(a.shape, n_shells)

    # Voxels whose phases get randomised. ``pr_max_radius`` caps the randomisation at the
    # outer edge of the MEASURED band: on an interpolated (up-sampled) map everything beyond
    # the original Nyquist is exactly zero, and shuffling those empty coefficients into the
    # measured band would replace real phases with the arbitrary phase of a zero coefficient.
    if pr_max_radius is None:
        pr_max_radius = _DEFAULT_PR_MAX
    pr_sub = (R >= fourier_cutoff) if boundary == "fixed" else (R > fourier_cutoff)
    if pr_max_radius is not None:
        pr_sub &= (R < pr_max_radius)

    amp, phase = [], []
    for v in (a, b):
        ft = _fftn(v)
        amp.append(np.abs(ft))
        phase.append(np.exp(1j * np.angle(ft)))

    # restrict to the measured coefficients (see the note at the top of the module)
    if pr_support is None:
        pr_support = _DEFAULT_PR_SUPPORT
    if callable(pr_support):
        pr_support = pr_support(R.shape)
    if pr_support is not None:
        pr_sub &= pr_support
    pr_idx = np.flatnonzero(pr_sub)          # flat index set; order is irrelevant
    n_pr = pr_idx.size

    rng = np.random.default_rng(seed)
    rfsc = np.empty((n_repeats, n_shells), dtype=np.float64)
    for j in range(n_repeats):
        rft = []
        for i in range(2):
            rphase = phase[i].copy()
            rphase.ravel()[pr_idx] = phase[i].ravel()[pr_idx[rng.permutation(n_pr)]]
            rmap = np.real(_ifftn(amp[i] * rphase))
            rft.append(_fftn(rmap * mask))
        rfsc[j] = _shell_sums_idx(rft[0], rft[1], idx, n_shells)
    mean_rfsc = rfsc.mean(axis=0)

    fsc = plain_fsc(a, b, mask, idx=idx, n_shells=n_shells)

    corr = np.mean((fsc[None, :] - rfsc) / (1.0 - rfsc), axis=0)
    if boundary == "fixed":
        cutoff_shell = min(fourier_cutoff, n_shells)
    else:
        cutoff_shell = min(fourier_cutoff - 1, n_shells)
    corr[:cutoff_shell] = fsc[:cutoff_shell]

    denom = 1.0 - mean_rfsc
    unstable = denom < 0.15
    unstable[:cutoff_shell] = False

    return {
        "corr_fsc": corr,
        "fsc": fsc,
        "mean_rfsc": mean_rfsc,
        "rfsc": rfsc,
        "denom": denom,
        "cutoff_shell": cutoff_shell,
        "unstable_shells": np.flatnonzero(unstable) + 1,   # 1-based shell numbers
        "n_randomized_per_shell": _bin_sums(pr_sub, idx, n_shells).astype(int),
        "n_voxels_per_shell": _bin_sums(np.ones_like(R), idx, n_shells).astype(int),
    }


# ----------------------------------------------------------------------------------
# Resolution read-out
# ----------------------------------------------------------------------------------


def first_crossing(curve, thresh=0.143, start_shell=3):
    """``sg_calculate_FSC``'s read-out: interpolated FIRST crossing below ``thresh``.

    Returns the fractional shell index (1-based) or ``nan``. Upstream searches from
    shell 3 onwards (``find(corr_fsc(3:end)<=thresh,1)+2``).
    """
    curve = np.asarray(curve, dtype=np.float64)
    tail = np.flatnonzero(curve[start_shell - 1:] <= thresh)
    if tail.size == 0:
        return np.nan
    x2 = tail[0] + start_shell                     # 1-based
    y2 = curve[x2 - 1]
    above = np.flatnonzero(curve[:x2] >= thresh)
    if above.size == 0:
        return np.nan
    x1 = above[-1] + 1                             # 1-based
    y1 = curve[x1 - 1]
    if x2 == x1:
        return float(x1)
    m = (y2 - y1) / (x2 - x1)
    return float((thresh - y1) / m + x1)


def sustained_crossing(curve, thresh=0.143):
    """First shell at or below ``thresh`` that never rises back above it (1-based)."""
    curve = np.asarray(curve, dtype=np.float64)
    below = curve <= thresh
    idx = None
    for k in range(len(below) - 1, -1, -1):
        if not below[k]:
            break
        idx = k + 1
    return idx


def shell_to_angstrom(shell, box, pixelsize):
    """Resolution of a (fractional, 1-based) Fourier shell index."""
    return (box * pixelsize) / shell


def resolution_report(curve, box, pixelsize, thresh=0.143):
    x_first = first_crossing(curve, thresh)
    x_sust = sustained_crossing(curve, thresh)
    return {
        "shell_first": x_first,
        "res_first": shell_to_angstrom(x_first, box, pixelsize) if np.isfinite(x_first) else np.nan,
        "shell_sustained": x_sust,
        "res_sustained": shell_to_angstrom(x_sust, box, pixelsize) if x_sust else np.nan,
    }
