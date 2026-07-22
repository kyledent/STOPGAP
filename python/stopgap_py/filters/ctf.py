# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Contrast transfer function — faithful port of sg_ctf.m.

    chi = pi*lambda*f^2 * (df - 0.5*lambda^2*f^2*Cs) + pshift
    ctf = w*sin(chi) + amp*cos(chi),   w = sqrt(1 - amp^2)

Signed (NOT ``abs``) — STOPGAP applies ``abs()`` downstream when building the 3D CTF
weighting filter, not inside ``sg_ctf``. Units: defocus µm→Å (×1e4), Cs mm→Å (×1e7),
phase shift deg→rad, spatial frequency ``f`` in 1/Å. Relativistic electron wavelength
uses the exact physical constants from the MATLAB source.
"""
from __future__ import annotations

import numpy as np

from .. import backend

# Physical constants, verbatim from sg_ctf.m
_H = 6.62606957e-34       # Planck (J s)
_C = 299792458.0          # speed of light (m/s)
_EREST = 511000.0         # electron rest energy (eV)
_ECHARGE = 1.602e-19      # elementary charge (C)


def electron_wavelength(evk):
    """Relativistic electron wavelength (Å) for accelerating voltage ``evk`` (kV)."""
    v = evk * 1000.0
    return (_C * _H) / np.sqrt(((2 * _EREST * v) + v * v) * _ECHARGE ** 2) * 1e10


def ctf_1d(df, pshift_deg, amp, cs, evk, f):
    """CTF sampled at spatial frequencies ``f`` (1/Å). ``sg_ctf(df,pshift,amp,cs,evk,f)``.

    ``df`` in µm, ``cs`` in mm, ``pshift_deg`` in degrees, ``evk`` in kV. Returns a signed
    CTF on the active backend (fp32).
    """
    xp = backend.xp
    F = backend.FLOAT
    f = xp.asarray(f, dtype=F)

    # MATLAB does the chi arithmetic in single precision (single propagates over the
    # double scalars); reproduce that in fp32, else sin() of the large chi (~1e2 rad)
    # amplifies the fp32-vs-fp64 gap to ~1e-5. Scalars cast to fp32 before the products.
    lam = float(electron_wavelength(evk))
    df_a = F(df * 1.0e4)                 # µm -> Å
    cs_a = F(cs * 1.0e7)                 # mm -> Å
    pshift = F(pshift_deg * np.pi / 180.0)
    a1 = F(np.pi * lam)                  # pi*lambda
    b1 = F(0.5 * lam * lam)             # 0.5*lambda^2
    w = F((1.0 - amp ** 2) ** 0.5)
    amp32 = F(amp)

    f2 = f * f
    chi = (a1 * f2) * (df_a - b1 * f2 * cs_a) + pshift
    return (w * xp.sin(chi) + amp32 * xp.cos(chi)).astype(F)
