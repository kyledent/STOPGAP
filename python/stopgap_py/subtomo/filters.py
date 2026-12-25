# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Per-tomogram and per-particle filters from a wedge list — port of refresh_subtomo_filters.m.

The **particle** filter is the binary missing wedge. The **reference** filter is the wedge times the
exposure filter and |CTF|, so a reference is degraded the way its particle was; averaging sums the same
filter as its weight. That describes tomograms whose CTF was corrected by phase flipping. For tomograms
made from CTF-multiplied images see :func:`stopgap_py.filters.ctf.generate_ctf2_weight`.

Exposure and CTF are used when the wedge list has the columns for them, as in STOPGAP. The defocus is that
of each particle: see :meth:`WedgeFilters.local_defocus`.
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..filters.bandpass import bandpass_3d
from ..filters.ctf import scaled_1d_ctf
from ..filters.exposure import generate_exposure_filter
from ..filters.interp import cubic_taps
from ..filters.wedge import generate_wedge_slices
from ..geom.grids import frequency_array
from ..geom.masks import sphere
from ..io.wedgelist import wedge_entry


def averaging_lowpass(box):
    """``(sphere applied to each particle, low-pass applied to the average)``. parallel_average.m, final_average.m."""
    with np.errstate(divide="ignore"):
        final = bandpass_3d(box, box // 2 - 4, 2, 0, 0)
    return backend.asarray(sphere(box, box // 2 - 1).astype(np.float32)), final


def alignment_bandpass(row, box):
    """Band-pass of a parameter row (ifftshifted). Ones without ``lp_rad``/``hp_rad``; ``lp_rad = 0`` is no low-pass."""
    if "lp_rad" not in row and "hp_rad" not in row:
        return backend.xp.ones((box,) * 3, dtype=backend.FLOAT)
    lp = float(row.get("lp_rad", 0) or 0)
    return bandpass_3d(box, lp if lp > 0 else box // 2, float(row.get("lp_sigma", 3)),
                       float(row.get("hp_rad", 0) or 0), float(row.get("hp_sigma", 3)))


class WedgeFilters:
    """Filters for every particle of a motivelist. ``bind(motl)`` sets the particle positions, then
    ``reference(motl, i)`` / ``particle(motl, i)`` give those of row ``i``, ifftshifted for alignment or
    centred for averaging (``centred=True``). One tomogram is held at a time: visit particles by tomogram.
    """

    def __init__(self, wedgelist, box, binning=1, calc_exp=True, calc_ctf=True, cos_weight=0.0):
        self.entries, self.box, self.binning = wedgelist, int(box), float(binning)
        self.calc_exp = calc_exp and all("exposure" in e for e in wedgelist)
        self.calc_ctf = calc_ctf and all("defocus" in e for e in wedgelist)
        self.cos_weight = float(cos_weight)
        self._tomo = self._t = self._last = None
        self._mean = {}

    def bind(self, motl, centred=False):
        pos = self._positions(motl)
        tomo = np.asarray(motl["tomo_num"]).astype(int)
        for t in np.unique(tomo):
            wedge_entry(self.entries, t)                            # a missing tomogram stops the run here
        return _Bound(self, {int(t): pos[tomo == t].mean(axis=0) for t in np.unique(tomo)}, centred)

    @staticmethod
    def _positions(motl, i=slice(None)):
        return np.stack([np.asarray(motl[f"orig_{a}"], dtype=np.float64)[i]
                         + np.asarray(motl[f"{a}_shift"], dtype=np.float64)[i] for a in "xyz"], axis=-1)

    def local_defocus(self, entry, offset):
        """Defocus (µm) at each tilt for a particle ``offset`` voxels from its tomogram's mean particle.

        calculate_local_defocii.m, with two corrections: the depth is converted from voxels to Å before it
        is taken off a defocus in µm, and ``z_shift`` is not added a second time.
        """
        df = np.asarray(entry["defocus"], dtype=np.float64)
        df = df if df.ndim == 1 else df[:, :2].mean(axis=1) if df.shape[1] > 1 else df[:, 0]
        t = np.radians(np.asarray(entry["tilt_angle"], dtype=np.float64))
        depth = -np.sin(t) * offset[0] + np.cos(t) * offset[2]      # along the beam at each tilt
        return df - depth * entry["pixelsize"] * self.binning / 1e4

    def _load(self, t):
        xp, n = backend.xp, self.box
        e = wedge_entry(self.entries, t)
        w = generate_wedge_slices(n, list(e["tilt_angle"]), shift=False)
        px = e["pixelsize"] * self.binning
        freq = frequency_array((n,) * 3, px)
        d = {"entry": e, "px": px, "weight": w["wedge_weight"], "particle": w["bin_wedge"], "fixed": w["bin_wedge"]}
        if self.calc_exp:
            d["fixed"] = d["fixed"] * generate_exposure_filter(n, w["slice_idx"], w["wedge_weight"], freq, e["exposure"])
        if self.cos_weight > 0:
            cos = np.zeros(n ** 3, dtype=np.float32)
            for idx, tilt in zip(w["slice_idx"], e["tilt_angle"]):
                j = np.asarray(idx) - 1
                cos[j] = np.maximum(cos[j], np.cos(np.radians(tilt)) ** self.cos_weight)
            cos = backend.asarray(cos.reshape((n,) * 3, order="F"))
            d["fixed"], d["particle"] = d["fixed"] * cos, d["particle"] * cos
        if self.calc_ctf:
            # where each slice voxel reads its tilt's 1D CTF: fixed per tomogram, so one particle is one gather
            j = np.concatenate([np.asarray(s, dtype=np.int64) - 1 for s in w["slice_idx"]])
            tilt = np.repeat(np.arange(len(w["slice_idx"])), [len(s) for s in w["slice_idx"]])
            half = n - n // 2
            q = backend.to_numpy(freq).ravel(order="F")[j] * (n * px)          # in shells
            keep = q <= half - 1
            j, tilt, q = j[keep], tilt[keep], q[keep]
            first, taps = cubic_taps(q)
            x, y, z = np.unravel_index(j, (n,) * 3, order="F")
            d["voxel"] = xp.asarray(np.ravel_multi_index((x, y, z), (n,) * 3))
            d["read"] = xp.asarray(tilt * (half + 2) + first)
            d["taps"] = xp.asarray(taps.astype(np.float32))
        self._tomo, self._t, self._last = int(t), d, None

    def _ctf(self, d, defocus):
        """3D |CTF| of one particle. calculate_scaled_1d_ctf.m, calculate_3d_ctf_filter.m."""
        xp, n, e = backend.xp, self.box, d["entry"]
        full = int(max(e.get("tomo_x", 0), e.get("tomo_y", 0), e.get("tomo_z", 0), 4 * n))
        c, _ = scaled_1d_ctf(defocus, e.get("amp_contrast", 0.07), e.get("cs", 2.7), e.get("voltage", 300.0),
                             d["px"], full, n, pshift=e.get("pshift", 0.0))
        c = np.column_stack([3 * c[:, 0] - 3 * c[:, 1] + c[:, 2], c, 3 * c[:, -1] - 3 * c[:, -2] + c[:, -3]])
        c = xp.asarray(c.astype(np.float32).ravel())
        v = sum(c[d["read"] + k] * d["taps"][k] for k in range(4))
        return (xp.bincount(d["voxel"], weights=v, minlength=n ** 3).reshape((n,) * 3) * d["weight"]).astype(backend.FLOAT)

    def reference_filter(self, tomo_num, offset=(0.0, 0.0, 0.0)):
        """Centred reference filter of a particle ``offset`` voxels from the mean particle of its tomogram."""
        if self._tomo != int(tomo_num):
            self._load(tomo_num)
        d = self._t
        return d["fixed"] * self._ctf(d, self.local_defocus(d["entry"], offset)) if self.calc_ctf else d["fixed"]

    def particle_filter(self, tomo_num):
        """Centred particle filter: the missing wedge (and cosine weight)."""
        if self._tomo != int(tomo_num):
            self._load(tomo_num)
        return self._t["particle"]


class _Bound:
    """Filters of a :class:`WedgeFilters` for the positions of one motivelist."""

    def __init__(self, filters, mean, centred):
        self.f, self.mean, self.centred = filters, mean, centred

    def _out(self, v):
        return v if self.centred else backend.xp.fft.ifftshift(v)

    def reference(self, motl, i):
        t = int(motl["tomo_num"][i])
        return self._out(self.f.reference_filter(t, self.f._positions(motl, i) - self.mean[t]))

    def particle(self, motl, i):
        return self._out(self.f.particle_filter(int(motl["tomo_num"][i])))
