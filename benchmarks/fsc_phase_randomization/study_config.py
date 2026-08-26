# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Dataset descriptor for the FSC study, so every figure can be reproduced on any sampling.

The study was first run on the half-maps at their refined sampling. To repeat it on an
interpolated (finer) grid, nothing about the *physics* may change — only the sampling. This
module holds the conversions that make that true:

* the **mask is defined in pixels of the native sampling** (radius 6 px, taper σ 2 px), converted
  to ångström from the data and rebuilt in pixels on whichever grid is in use;
* ``fourier_cutoff`` is a **radius in Fourier pixels**, and one Fourier pixel is ``1/extent``
  where ``extent = box × pixelsize`` is invariant under interpolation — so the same integer
  cutoff means the same physical frequency on every grid, and no rescaling is needed;
* the **measured band** ends at the original Nyquist. Up-sampling is Fourier zero-padding, so
  the measured coefficients of an interpolated map occupy a **cube** of half-width
  ``native_box/2`` and everything else is padding; :meth:`Dataset.fourier_support` builds that
  cube and :func:`apply` installs it, so the phase randomisation shuffles measured
  coefficients only. Shells past ``signal_max_shell`` are dropped from every plot.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import mrcfile
import numpy as np

import fsc_core as fc

# The study's reference mask, expressed in pixels of the NATIVE sampling so it converts to
# ångström from whatever the data says, rather than hard-coding a pixel size:
# sg_sphere(radius 6 px, Gaussian taper sigma 2 px).
DEFAULT_MASK_RADIUS_PX = 6.0
DEFAULT_MASK_SIGMA_PX = 2.0


@dataclass
class Dataset:
    """Half-map set + the sampling-independent parameters of the study."""

    mapdir: str
    name: str = "native"
    iters: tuple = ()                       # empty -> discovered from the map directory
    mask_radius_px: float = DEFAULT_MASK_RADIUS_PX   # in pixels of the NATIVE sampling
    mask_sigma_px: float = DEFAULT_MASK_SIGMA_PX
    box: int = field(init=False)
    pixelsize: float = field(init=False)
    native_pixelsize: float = field(init=False)

    def __post_init__(self):
        if not self.iters:
            self.iters = tuple(sorted(
                int(f[len("ref_A_"):-len(".mrc")])
                for f in os.listdir(self.mapdir)
                if f.startswith("ref_A_") and f.endswith(".mrc")
                and f[len("ref_A_"):-len(".mrc")].isdigit()))
            if not self.iters:
                raise SystemExit(f"no ref_A_<iter>.mrc found in {self.mapdir}")
        path = os.path.join(self.mapdir, f"ref_A_{self.iters[0]}.mrc")
        with mrcfile.open(path, permissive=True) as m:
            self.box = int(m.data.shape[0])
            # MRC headers store the pixel size as float32, so a value such as 7.16 comes back as
            # 7.159999847412109. Left as-is, a mask defined in ångström is built at a radius of
            # 6.00000012786695 px instead of 6, and the bit-parity check against the MATLAB
            # sg_sphere degrades from 1.1e-16 to 6.8e-08 for no reason. Round to 6 significant
            # figures, which is far finer than any real pixel-size calibration.
            self.pixelsize = float(f"{float(m.voxel_size.x):.6g}")
        # unless a provenance file says the data was resampled, this IS the native sampling
        self.native_pixelsize = self.pixelsize
        prov = os.path.join(self.mapdir, "resample_provenance.json")
        if os.path.exists(prov):
            with open(prov) as fh:
                p = json.load(fh)
            self.native_pixelsize = float(p["source_pixelsize_A"])
            # the resampler knows the exact value; prefer it over the float32 header
            self.pixelsize = float(p["pixelsize_A"])

    # --- sampling-independent geometry ---------------------------------------------
    @property
    def extent_A(self):
        """Physical box extent — invariant under interpolation. 1 Fourier px = 1/extent."""
        return self.box * self.pixelsize

    @property
    def n_shells(self):
        return self.box // 2

    @property
    def signal_max_shell(self):
        """Last shell inside the ORIGINAL Nyquist, i.e. the last shell holding measured data."""
        return int(round(self.extent_A / (2 * self.native_pixelsize)))

    @property
    def nyquist_A(self):
        return 2 * self.native_pixelsize

    @property
    def mask_radius_A(self):
        return self.mask_radius_px * self.native_pixelsize

    @property
    def mask_sigma_A(self):
        return self.mask_sigma_px * self.native_pixelsize

    @property
    def mask_radius_current_px(self):
        """The reference radius in pixels of the CURRENT sampling."""
        return self.mask_radius_A / self.pixelsize

    @property
    def mask_sigma_current_px(self):
        return self.mask_sigma_A / self.pixelsize

    def mask(self, radius_A=None, sigma_A=None):
        return fc.sphere(self.box,
                         (self.mask_radius_A if radius_A is None else radius_A) / self.pixelsize,
                         (self.mask_sigma_A if sigma_A is None else sigma_A) / self.pixelsize)

    def cosine_mask(self, radius_A=None, edge_A=None):
        return fc.cosine_sphere(self.box,
                                (self.mask_radius_A if radius_A is None else radius_A) / self.pixelsize,
                                (self.mask_sigma_A if edge_A is None else edge_A) / self.pixelsize)

    def res_of_shell(self, shell):
        return self.extent_A / np.asarray(shell, dtype=float)

    def shell_of_res(self, res_A):
        return self.extent_A / float(res_A)

    def fourier_support(self, shape=None):
        """Boolean FFT-layout mask of the coefficients that carry measured data.

        ``None`` for a natively-sampled map (every coefficient is measured, and real-space
        zero-padding of such a map only interpolates — it creates no empty region). For an
        interpolated map it is the cube ``max(|kx|,|ky|,|kz|) <= half``, where
        ``half = N·pixelsize / (2·native_pixelsize)`` — written in terms of the array size ``N``
        so it also holds for the zero-padded boxes used by the padding study.
        """
        if abs(self.pixelsize - self.native_pixelsize) < 1e-9:
            return None
        n = self.box if shape is None else int(shape[0])
        half = int(round(n * self.pixelsize / (2 * self.native_pixelsize)))
        axes = [np.abs(np.arange(-(d // 2), -(d // 2) + d)) for d in (n,) * 3]
        kx, ky, kz = np.meshgrid(*axes, indexing="ij")
        cube = (kx <= half) & (ky <= half) & (kz <= half)
        return np.fft.ifftshift(cube)

    def load(self):
        maps = {}
        for it in self.iters:
            for half in ("A", "B", "avg"):
                fn = (f"ref_{it}.mrc" if half == "avg" else f"ref_{half}_{it}.mrc")
                path = os.path.join(self.mapdir, fn)
                if not os.path.exists(path):
                    continue
                with mrcfile.open(path, permissive=True) as m:
                    maps[(it, half)] = m.data.astype(np.float64)
        return maps

    def describe(self):
        return (f"{self.name}: box {self.box}³ @ {self.pixelsize:.4g} Å/px "
                f"(extent {self.extent_A:.2f} Å, {self.n_shells} shells, "
                f"measured band = shells 1–{self.signal_max_shell}, "
                f"Nyquist {self.nyquist_A:.2f} Å); mask r={self.mask_radius_A:.2f} Å "
                f"({self.mask_radius_current_px:.2f} px), σ={self.mask_sigma_A:.2f} Å "
                f"({self.mask_sigma_current_px:.2f} px)")


def apply(ds):
    """Install this dataset's Fourier support so randomisation only shuffles measured data."""
    fc.set_default_pr_support(ds.fourier_support)   # callable: shape -> mask|None
    return ds
