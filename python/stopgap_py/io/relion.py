# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Read RELION 5 tomography particle STAR files → STOPGAP motl.

The pose convention, from RELION's source (``src/jaz/tomography/particle_set.cpp``, 5.x):

* ``ParticleSet::getMatrix3x3`` = ``A_subtomogram · A_particle``, each from
  ``Euler::anglesToMatrix3(rot, tilt, psi)`` (``src/jaz/math/Euler_angles_relion.h``), and it is the
  matrix that maps PARTICLE coordinates into TOMOGRAM coordinates (``getMatrix4x4``'s comment).
  ``A_subtomogram`` comes from ``rlnTomoSubtomogram{Rot,Tilt,Psi}`` and is the identity when they
  are absent. (``anglesToMatrix4`` in the same header has the wrong sign on element [2][1] and is
  not a rotation; the particle code does not use it.)
* ``ParticleSet::getPosition`` = ``rlnCenteredCoordinate / pixel + tomo_centre −
  A_subtomogram · rlnOrigin / pixel``, with ``tomo_centre = size / 2`` (``tomogram_set.cpp``), in
  0-based "decentred" pixels of the tilt-series pixel size.

STOPGAP's ``euler2matrix(phi, psi, the)`` is particle→reference in the same active sense as
emClarity's stored matrix, and emClarity's matrix (read column-major) IS RELION's ``A`` (shown by
reconstruction on the same particles: the converted poses refine in RELION, the transposed ones do
not). So the STOPGAP angles of a RELION particle are ``matrix2euler(A)``. Validation of the chain is
by averaging (``examples/relion_average.py``), not by this docstring.

Positions are returned as STOPGAP-style 1-based voxel coordinates of a tomogram of the given size
(``orig = decentred + 1``), at the tilt-series pixel size, so a caller extracting from a tomogram
whose frame differs (another program's reconstruction, a binned copy) applies its own map.
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import MOTL_FIELDS
from ..geom.euler import matrix2euler
from .star import columns


def relion_matrix(rot, tilt, psi):
    """``Euler::anglesToMatrix3(rot, tilt, psi)``, angles in degrees: particle → tomogram."""
    p, t, c = (math.radians(float(a)) for a in (rot, tilt, psi))
    sp, cp = math.sin(p), math.cos(p)
    st, ct = math.sin(t), math.cos(t)
    sc, cc = math.sin(c), math.cos(c)
    return np.array([
        [cc * ct * cp - sc * sp, cc * ct * sp + sc * cp, -cc * st],
        [-sc * ct * cp - cc * sp, -sc * ct * sp + cc * cp, sc * st],
        [st * cp, st * sp, ct],
    ], dtype=np.float64)


def relion_angles(A):
    """Inverse of :func:`relion_matrix` → ``(rot, tilt, psi)`` degrees (``Euler::matrixToAngles``)."""
    A = np.asarray(A, dtype=np.float64)
    ct = float(np.clip(A[2, 2], -1.0, 1.0))
    tilt = math.degrees(math.acos(ct))
    if abs(ct) < 1.0 - 1e-12:
        rot = math.degrees(math.atan2(A[2, 1], A[2, 0]))
        psi = math.degrees(math.atan2(A[1, 2], -A[0, 2]))
    else:                                   # tilt 0/180: only rot ± psi is defined → all in rot
        psi = 0.0
        rot = math.degrees(math.atan2(A[0, 1], A[0, 0])) if ct > 0 else \
            math.degrees(math.atan2(-A[0, 1], -A[0, 0]))
    return rot, tilt, psi


def read_particles(path):
    """``data_particles`` (and ``data_optics`` when present) → ``(particles, optics)``.

    Each is a ``dict`` of field name (without ``_``) → list of raw strings.
    """
    _, parts = columns(path, block="particles")
    try:
        _, optics = columns(path, block="optics")
    except ValueError:
        optics = {}
    return parts, optics


def _floats(cols, name, n, default=0.0):
    if name in cols:
        return np.array([float(v) for v in cols[name]], dtype=np.float64)
    return np.full(n, default, dtype=np.float64)


def particle_matrices(parts):
    """``(N, 3, 3)`` ``A = A_subtomogram · A_particle`` per particle (particle → tomogram)."""
    n = len(next(iter(parts.values())))
    rot, tilt, psi = (_floats(parts, f"rlnAngle{k}", n) for k in ("Rot", "Tilt", "Psi"))
    has_sub = "rlnTomoSubtomogramRot" in parts
    if has_sub:
        srot, stilt, spsi = (_floats(parts, f"rlnTomoSubtomogram{k}", n) for k in ("Rot", "Tilt", "Psi"))
    out = np.empty((n, 3, 3), dtype=np.float64)
    for i in range(n):
        A = relion_matrix(rot[i], tilt[i], psi[i])
        if has_sub:
            A = relion_matrix(srot[i], stilt[i], spsi[i]) @ A
        out[i] = A
    return out


def subtomogram_matrices(parts):
    n = len(next(iter(parts.values())))
    if "rlnTomoSubtomogramRot" not in parts:
        return np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    srot, stilt, spsi = (_floats(parts, f"rlnTomoSubtomogram{k}", n) for k in ("Rot", "Tilt", "Psi"))
    return np.stack([relion_matrix(a, b, c) for a, b, c in zip(srot, stilt, spsi)])


def particle_offsets_px(parts, pixel_size):
    """Position relative to the tomogram centre, in tilt-series pixels (``getPosition`` − centre).

    ``rlnCenteredCoordinate{X,Y,Z}Angst / px − A_subtomogram · rlnOrigin{X,Y,Z}Angst / px``.
    """
    n = len(next(iter(parts.values())))
    c = np.stack([_floats(parts, f"rlnCenteredCoordinate{k}Angst", n) for k in "XYZ"], axis=1)
    o = np.stack([_floats(parts, f"rlnOrigin{k}Angst", n) for k in "XYZ"], axis=1)
    S = subtomogram_matrices(parts)
    return (c - np.einsum("nij,nj->ni", S, o)) / float(pixel_size)


def particle_names(parts):
    """``(tomogram, id)`` per particle from ``rlnTomoParticleName`` (``<tomogram>/<id>``)."""
    tomos = parts["rlnTomoName"]
    if "rlnTomoParticleName" not in parts:
        return [(t, i + 1) for i, t in enumerate(tomos)]
    out = []
    for t, name in zip(tomos, parts["rlnTomoParticleName"]):
        head, _, tail = name.rpartition("/")
        out.append((head or t, int(tail) if tail.isdigit() else tail))
    return out


def particles_to_motl(parts, pixel_size, tomo_sizes, transpose=False, tomo_numbers=None):
    """RELION particles → STOPGAP motl ``(motl, tomo_numbers)``.

    ``tomo_sizes`` = ``{rlnTomoName: (w, h, d)}`` in tilt-series pixels (``tomograms.star``'s
    ``rlnTomoSize*``), so ``orig = offset + size/2 + 1`` (1-based). Refinement shifts are folded into
    ``orig`` (``x/y/z`` = 0). ``halfset`` from ``rlnRandomSubset`` (1→A, else B); ``class`` from
    ``rlnClassNumber`` (default 1); ``score`` from ``rlnMaxValueProbDistribution`` when present.
    ``transpose`` uses ``Aᵀ`` — the negative control of the convention test.
    """
    tomos = parts["rlnTomoName"]
    n = len(tomos)
    if tomo_numbers is None:
        tomo_numbers = {t: i + 1 for i, t in enumerate(sorted(set(tomos)))}
    A = particle_matrices(parts)
    off = particle_offsets_px(parts, pixel_size)
    half = _floats(parts, "rlnRandomSubset", n, 1.0)
    cls = _floats(parts, "rlnClassNumber", n, 1.0)
    score = _floats(parts, "rlnMaxValueProbDistribution", n, 0.0)
    motl = {f: np.zeros(n, dtype=object if f == "halfset" else np.float64) for f in MOTL_FIELDS}
    for i, t in enumerate(tomos):
        size = np.asarray(tomo_sizes[t], dtype=np.float64)
        R = A[i].T if transpose else A[i]
        phi, psi, the = matrix2euler(R)
        motl["motl_idx"][i] = motl["subtomo_num"][i] = motl["object"][i] = i + 1
        motl["tomo_num"][i] = tomo_numbers[t]
        motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i] = off[i] + size / 2.0 + 1.0
        motl["score"][i] = score[i]
        motl["halfset"][i] = "A" if int(round(half[i])) == 1 else "B"
        motl["phi"][i], motl["psi"][i], motl["the"][i] = phi, psi, the
        motl["class"][i] = cls[i]
    return motl, tomo_numbers


def read_tomogram_sizes(path):
    """``tomograms.star`` ``data_global`` → ``{rlnTomoName: (w, h, d)}``."""
    _, g = columns(path, block="global")
    return {t: (float(x), float(y), float(z)) for t, x, y, z in
            zip(g["rlnTomoName"], g["rlnTomoSizeX"], g["rlnTomoSizeY"], g["rlnTomoSizeZ"])}


def read_tilt_ctf(path, tomo):
    """Per-tilt CTF inputs of one tomogram from a RELION 5 ``tomograms.star``.

    Returns ``{tilt, defocus_um, exposure}`` (one per tilt, file order; defocus is the U/V mean, µm)
    and the scalars ``voltage`` (kV), ``cs`` (mm) and ``amp`` from ``data_global``.
    """
    _, g = columns(path, block="global")
    i = list(g["rlnTomoName"]).index(tomo)
    _, c = columns(path, block=tomo)
    f = {k: np.asarray(c[k], dtype=np.float64) for k in
         ("rlnTomoNominalStageTiltAngle", "rlnDefocusU", "rlnDefocusV", "rlnMicrographPreExposure")}
    return {"tilt": f["rlnTomoNominalStageTiltAngle"],
            "defocus_um": (f["rlnDefocusU"] + f["rlnDefocusV"]) / 2e4,
            "exposure": f["rlnMicrographPreExposure"],
            "voltage": float(g["rlnVoltage"][i]), "cs": float(g["rlnSphericalAberration"][i]),
            "amp": float(g["rlnAmplitudeContrast"][i])}
