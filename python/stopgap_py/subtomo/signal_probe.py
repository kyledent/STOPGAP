# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Probe where orientational signal emerges — a filtering × binning resolution sweep.

The seed-selection work found that de-novo alignment on bin8 data is caught in an SNR-vs-
orientation-resolution tension: at low resolution SNR is adequate but orientation is invisible
(every particle is a similar envelope); at high resolution orientation is visible but SNR is too
low. This probe *measures* that trade-off so processing choices (band-pass, binning) are made on
evidence, not guesswork. It answers: at what **effective resolution** does a particle carry
**orientation-bearing** signal above the noise floor, and is the current binning the limit?

Two knobs, both reducible to resolution:
  * **Filtering** — a low-pass at Fourier radius r keeps information to resolution ``N·pix/r``.
    Sweeping r probes effective resolution *without* rebinning (within the data's Nyquist).
  * **Binning** — Fourier-crop downsampling by an integer factor. Coarser binning can be tested
    from the data in hand; a low-pass sweep still rising at Nyquist means the data is
    resolution-limited and *finer* binning (re-extraction) would help.

Metrics per (binning, low-pass), over a sample of particle pairs with a coarse SO(3) search:
  * ``signal`` — median best CC of a masked, band-passed pair (real structure).
  * ``noise``  — median best CC when the target is **phase-randomised** (structure destroyed,
    power spectrum kept): the multiple-testing floor of "best over N orientations".
  * ``gap = signal − noise`` — real correlated signal above the floor. Alignment is only
    meaningful where gap ≫ 0.
  * ``orient_contrast = (best − mean)/std`` of the CC-vs-orientation profile — is there a
    *distinct* orientation peak (orientation resolvable) or a flat landscape (envelope only)?

The finest resolution at which both ``gap`` and ``orient_contrast`` are high is where usable
orientational signal lives; if that is at/near Nyquist, recommend finer binning.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..filters.bandpass import bandpass_3d
from ..geom.rotate import rotate_vol

# a coarse, fixed SO(3) grid (48 orientations) — enough to detect an orientation peak
_ORIENTS = [(float(p), float(ps), float(t))
            for p in (0, 90, 180, 270) for ps in (0, 120, 240) for t in (0, 45, 90, 135)]


def phase_randomize(vol, seed=0):
    """Destroy structure but keep the power spectrum: ``irfft(|F|·e^{iφ})`` with random φ.

    A structureless volume with the same radial power as ``vol`` — the right null for a CC noise
    floor (a plain random volume has the wrong spectrum, a mismatched real particle still shares
    the envelope). ``rfftn``/``irfftn`` give a real output with the amplitude spectrum preserved
    (the Hermitian symmetry is enforced by the half-spectrum transform).
    """
    xp = backend.xp
    v = xp.asarray(vol, dtype=backend.FLOAT)
    F = xp.fft.rfftn(v)
    amp = xp.abs(F)
    ph = xp.asarray(np.random.default_rng(seed).uniform(0, 2 * np.pi, tuple(int(s) for s in F.shape)),
                    dtype=backend.FLOAT)
    return xp.fft.irfftn(amp * xp.exp(1j * ph), s=tuple(int(s) for s in v.shape)).astype(backend.FLOAT)


def fourier_bin(vol, factor):
    """Downsample by an integer ``factor`` via central Fourier crop (standard binning)."""
    factor = int(factor)
    if factor <= 1:
        return backend.xp.asarray(vol, dtype=backend.FLOAT)
    xp = backend.xp
    v = xp.asarray(vol, dtype=backend.FLOAT)
    N = int(v.shape[0]); M = N // factor
    F = xp.fft.fftshift(xp.fft.fftn(v))
    s = (N - M) // 2
    Fc = F[s:s + M, s:s + M, s:s + M]
    return xp.real(xp.fft.ifftn(xp.fft.ifftshift(Fc))).astype(backend.FLOAT) * (float(M) / N) ** 3


def _gauss_mask(box, sigma):
    xp = backend.xp
    ax = xp.arange(box, dtype=backend.FLOAT) - box // 2
    X, Y, Z = xp.meshgrid(ax, ax, ax, indexing="ij")
    return xp.exp(-(X * X + Y * Y + Z * Z) / (2 * sigma * sigma)).astype(backend.FLOAT)


def _shift_ball(box, radius):
    xp = backend.xp
    ax = xp.arange(box, dtype=backend.FLOAT) - box // 2
    X, Y, Z = xp.meshgrid(ax, ax, ax, indexing="ij")
    return (X * X + Y * Y + Z * Z) <= radius * radius


def _profile(Fp, Fts, bpf, ball):
    """CC of a band-passed probe FFT vs each band-passed rotated-target FFT → array of peak CCs."""
    xp = backend.xp
    FpB = (Fp * bpf).copy(); FpB[0, 0, 0] = 0
    npr = xp.sqrt((xp.abs(FpB) ** 2).sum() / FpB.size)
    npr = npr if float(backend.to_numpy(npr)) > 1e-12 else xp.asarray(1.0, dtype=backend.FLOAT)
    out = np.empty(len(Fts), dtype=np.float64)
    for i, Ft in enumerate(Fts):
        FtB = (Ft * bpf).copy(); FtB[0, 0, 0] = 0
        nt = xp.sqrt((xp.abs(FtB) ** 2).sum() / FtB.size)
        nt = nt if float(backend.to_numpy(nt)) > 1e-12 else xp.asarray(1.0, dtype=backend.FLOAT)
        cc = xp.real(xp.fft.ifftn(xp.conj(FpB) * FtB)) / (npr * nt)
        cc = xp.fft.fftshift(cc)
        out[i] = float(backend.to_numpy(cc[ball].max()))
    return out


def probe_resolution(subs, pixsize_A=None, bins=(1, 2), lp_fracs=(0.15, 0.25, 0.35, 0.5, 0.7, 0.9),
                     n_pairs=12, n_noise=6, mask_sigma_frac=0.23, seed=0):
    """Sweep binning × low-pass; report where orientation-bearing signal emerges above noise.

    ``subs`` = {id: volume} (the finest binning available). ``bins`` = downsample factors to test
    (1 = native). ``lp_fracs`` = low-pass radii as fractions of the (per-binning) Nyquist.
    ``pixsize_A`` (of the native data) lets the table report physical resolution. Returns a list
    of row dicts (one per binning×low-pass) + a compact ``recommendation`` string.
    """
    xp = backend.xp
    ids = list(subs.keys())
    rng = np.random.default_rng(seed)
    pair_ids = [(int(ids[i]), int(ids[j])) for i, j in
                rng.integers(0, len(ids), (n_pairs, 2)) if i != j][:n_pairs]
    noise_ids = [int(x) for x in rng.integers(0, len(ids), n_noise)]

    rows = []
    for b in bins:
        box = int(next(iter(subs.values())).shape[0]) // int(b)
        if box < 12:
            continue
        binned = {i: fourier_bin(subs[i], b) for i in set([p for pr in pair_ids for p in pr] + noise_ids)}
        mask = _gauss_mask(box, mask_sigma_frac * box)
        ball = _shift_ball(box, max(2, box // 6))
        nyq = box / 2.0
        pix_b = (pixsize_A * b) if pixsize_A else None

        # precompute rotated-target FFTs (real + phase-randomised) once per binning
        def rot_ffts(vol, randomize=False, s=0):
            v = phase_randomize(vol, seed=s) if randomize else vol
            out = []
            for e in _ORIENTS:
                rv = rotate_vol(xp.asarray(v, dtype=backend.FLOAT), e) * mask
                out.append(xp.fft.fftn(rv))
            return out

        probe_ffts = {}
        def probe_fft(i):
            if i not in probe_ffts:
                probe_ffts[i] = xp.fft.fftn(xp.asarray(binned[i], dtype=backend.FLOAT) * mask)
            return probe_ffts[i]

        sig_targets = {j: rot_ffts(binned[j]) for _, j in pair_ids}
        noise_targets = [rot_ffts(binned[k], randomize=True, s=seed + 100 + n) for n, k in enumerate(noise_ids)]

        def _contrast(prof):
            return (prof.max() - prof.mean()) / (prof.std() + 1e-9)

        for frac in lp_fracs:
            lp = max(2.0, frac * nyq)
            bpf = bandpass_3d(box, lp, 3, 1, 2)
            sig, s_contrast = [], []
            for a, j in pair_ids:
                prof = _profile(probe_fft(a), sig_targets[j], bpf, ball)
                sig.append(prof.max()); s_contrast.append(_contrast(prof))
            noise, n_contrast = [], []
            for k, nt in zip(noise_ids, noise_targets):
                prof = _profile(probe_fft(k), nt, bpf, ball)
                noise.append(prof.max()); n_contrast.append(_contrast(prof))
            sc = float(np.median(s_contrast)); nc = float(np.median(n_contrast))
            row = {
                "bin": int(b), "box": box, "lp_rad": round(lp, 1),
                "res_A": round(box * pix_b / lp, 1) if pix_b else None,
                "signal": round(float(np.median(sig)), 3),
                "noise": round(float(np.median(noise)), 3),
                "gap": round(float(np.median(sig) - np.median(noise)), 3),
                # contrast_gap: how much sharper the orientation peak is than the phase-randomised
                # null's — the honest "orientation resolvable" signal (the raw contrast is inflated
                # by best-of-N extreme-value statistics, which the null has too).
                "orient_contrast": round(sc, 2), "noise_contrast": round(nc, 2),
                "contrast_gap": round(sc - nc, 2),
                "at_nyquist": frac >= 0.85,
            }
            rows.append(row)

    # signal above noise (gap) tells us the finest resolution with ANY real correlation; an
    # orientation-RESOLVING peak additionally needs contrast_gap above the null's fluctuation band.
    # The null contrast_gap fluctuates ~±(max |contrast_gap| among rows with gap<=GAP), so require
    # the orientation contrast_gap to clear that band, and flag it as weak if it only just does.
    GAP = 0.03
    noise_band = max([abs(r["contrast_gap"]) for r in rows if r["gap"] <= GAP] + [0.3])
    sig_rows = [r for r in rows if r["gap"] > GAP]
    ori_rows = [r for r in rows if r["gap"] > GAP and r["contrast_gap"] > noise_band]
    # note the binning trend: does coarser binning raise the low-res gap (SNR boost)?
    by_bin = {}
    for r in rows:
        by_bin.setdefault(r["bin"], []).append(r["gap"])
    trend = ""
    if len(by_bin) > 1:
        best_bin = max(by_bin, key=lambda b: max(by_bin[b]))
        trend = (f" Coarser binning boosts low-res SNR (max gap: "
                 + ", ".join(f"bin{b}={max(by_bin[b]):.3f}" for b in sorted(by_bin)) + ").")
    if not sig_rows:
        rec = "no correlation above the phase-randomised noise floor at any tested resolution." + trend
    elif not ori_rows:
        fin = min(sig_rows, key=lambda r: (r["res_A"] or 1e9))
        rec = (f"signal is ENVELOPE-ONLY: correlation above noise reaches ~{fin['res_A']} A "
               f"(bin{fin['bin']}), but the orientation peak is no sharper than the null "
               f"(contrast_gap within the ±{noise_band:.2f} noise band) -> NO orientation-resolving "
               f"signal. De-novo cold start unsupported here; needs finer binning (re-extraction), "
               f"denoising, or higher-contrast/larger particles." + trend)
    else:
        fin = min(ori_rows, key=lambda r: (r["res_A"] or 1e9))
        weak = "WEAK/marginal " if fin["contrast_gap"] < 2 * noise_band else ""
        rec = (f"{weak}orientation-resolving signal to ~{fin['res_A']} A (bin{fin['bin']}, "
               f"lp_rad {fin['lp_rad']}, gap {fin['gap']}, contrast_gap {fin['contrast_gap']} vs "
               f"±{noise_band:.2f} noise band). "
               + ("Persists to Nyquist -> resolution-limited; finer binning should expose more."
                  if fin["at_nyquist"] else
                  "Saturates within Nyquist -> current/coarser binning adequate.") + trend)
    return {"rows": rows, "recommendation": rec}
