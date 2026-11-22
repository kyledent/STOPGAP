# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Read emClarity ``subTomoMeta`` metadata → STOPGAP motl (retrieve real particles).

emClarity stores particle geometry in a MATLAB ``subTomoMeta`` struct (a ``.mat``) organised as
``subTomoMeta.<cycleNNN>.<geometry_type>.<tomogram>`` = an ``(N, 26)`` array, one 26-column row
per particle peak. This reads it with ``scipy.io.loadmat`` (no MATLAB needed) and converts the
active particles into a STOPGAP motl.

Column map (0-based; emClarity's own layout, verified against real particle rows):
  0   score (CCC of the winning orientation)
  6   gold-standard half-set (1 or 2)
  8   CTF / wedge group
  10:13  position, origin x/y/z, in UNBINNED pixels
  16:25  orientation, a 3x3 rotation matrix, COLUMN-MAJOR (read row-major => transposed => inverted)
  25  class, or IGNORE (-9999) meaning "drop this particle"

Position is divided by a binned tomogram's sampling rate to index it. The rotation is stored as a
matrix because emClarity treats the matrix as authoritative; we convert it to STOPGAP's ZXZ Euler
via :func:`stopgap_py.geom.euler.matrix2euler`.

⚠️ CONVENTION (validate with the averaging harness, not by assertion): whether emClarity's stored
matrix corresponds to STOPGAP's ``euler2matrix(phi,psi,the)`` directly or to its transpose/inverse
is a convention question. ``geometry_to_motl(transpose=…)`` toggles it; the correct choice is the
one whose average reproduces the emClarity reference map.
"""
from __future__ import annotations

import numpy as np

from ..constants import MOTL_FIELDS
from ..geom.euler import matrix2euler

STRIDE = 26
SCORE = 0
HALF_SET = 6
CTF_GROUP = 8
POSITION = slice(10, 13)
ROTATION = slice(16, 25)
CLASS = 25
IGNORE = -9999.0


def _field(obj, name):
    """Get a field from a scipy ``mat_struct`` (or a dict), tolerating either representation."""
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


def _fieldnames(obj):
    if isinstance(obj, dict):
        return list(obj.keys())
    return list(obj._fieldnames)


def read_subtomometa(path, cycle="cycle001", geometry="Avg_geometry"):
    """Load ``subTomoMeta.<cycle>.<geometry>`` → ``{tomogram_name: (N,26) float64}`` (ACTIVE rows).

    Rows with ``class == IGNORE`` (dropped/duplicate particles) are removed. ``cycle`` /
    ``geometry`` select the processing stage, e.g. ``cycle001`` / ``Avg_geometry`` = the
    post-second-cycle particle set.
    """
    import scipy.io as sio
    mat = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    if "subTomoMeta" not in mat:
        raise KeyError(f"no 'subTomoMeta' struct in {path} (keys: "
                       f"{[k for k in mat if not k.startswith('__')]})")
    meta = mat["subTomoMeta"]
    if cycle not in _fieldnames(meta):
        raise KeyError(f"cycle '{cycle}' not in subTomoMeta ({_fieldnames(meta)})")
    geo = _field(meta, cycle)
    if geometry not in _fieldnames(geo):
        raise KeyError(f"geometry '{geometry}' not in {cycle} ({_fieldnames(geo)})")
    geo = _field(geo, geometry)

    out = {}
    for tomo in _fieldnames(geo):
        arr = np.asarray(_field(geo, tomo), dtype=np.float64)
        if arr.ndim == 1:                      # a single peak squeezed to 1-D
            arr = arr.reshape(1, -1)
        if arr.shape[1] != STRIDE:
            # some emClarity states store the transpose (26 x N); fix it
            if arr.shape[0] == STRIDE:
                arr = arr.T
            else:
                raise ValueError(f"{tomo}: expected {STRIDE} columns, got shape {arr.shape}")
        active = arr[arr[:, CLASS] != IGNORE]
        if active.shape[0]:
            out[str(tomo)] = active
    return out


def read_tilt_angles(path, tilt_col=3):
    """Per-tomogram tilt angles (deg) from ``subTomoMeta.tiltGeometry`` (column ``tilt_col``).

    emClarity stores a per-series TLT geometry array (n_tilts × 23); column 3 (0-based) is the
    tilt angle. Returns ``{tomogram: 1-D angles}`` — used to build the missing-wedge filter.
    """
    import scipy.io as sio
    mat = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    tg = _field(mat["subTomoMeta"], "tiltGeometry")
    out = {}
    for t in _fieldnames(tg):
        a = np.asarray(_field(tg, t), dtype=np.float64)
        if a.ndim == 2 and a.shape[1] > tilt_col:
            out[str(t)] = a[:, tilt_col]
    return out


def read_recon_geometry(path):
    """``subTomoMeta.reconGeometry`` → ``{tomogram: (size (3,), shift (3,))}`` in unbinned px.

    A particle's position (columns 11–13, 1-based, in the reconstructed sub-region) relative to
    the tilt axis is ``p − (floor(size/2) + 1) + shift``.
    """
    import scipy.io as sio
    mat = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    rg = _field(mat["subTomoMeta"], "reconGeometry")
    out = {}
    for t in _fieldnames(rg):
        a = np.asarray(_field(rg, t), dtype=np.float64)
        out[str(t)] = (a[0].copy(), a[1].copy())
    return out


def rotation_matrix(row):
    """The 3x3 rotation for one 26-col row, from columns 17:25 read COLUMN-MAJOR (Fortran order)."""
    return np.asarray(row[ROTATION], dtype=np.float64).reshape(3, 3, order="F")


def count_particles(geom):
    return sum(int(a.shape[0]) for a in geom.values())


def geometry_to_motl(geom, transpose=False, tomo_numbers=None):
    """Convert ``read_subtomometa`` output → a STOPGAP motl dict (struct-of-arrays).

    ``geom`` = ``{tomogram: (N,26)}``. Positions go to ``orig_x/y/z`` (unbinned px; the harness
    rescales per tomogram), refinement shifts are 0. Each rotation matrix → ``(phi,psi,the)`` via
    :func:`matrix2euler` (``transpose`` uses ``Rᵀ`` = the inverse, for the convention sweep).
    ``halfset`` 1→'A', 2→'B' (gold-standard preserved); ``score`` from column 1;
    ``subtomo_num`` is a global 1-based index that keys the extracted subvolumes.
    """
    if tomo_numbers is None:
        tomo_numbers = {t: i + 1 for i, t in enumerate(sorted(geom))}
    rows = []
    for tomo in sorted(geom):
        for r in geom[tomo]:
            rows.append((tomo, r))
    n = len(rows)
    motl = {f: np.zeros(n, dtype=object if f in ("halfset",) else np.float64) for f in MOTL_FIELDS}
    for i, (tomo, r) in enumerate(rows):
        R = rotation_matrix(r)
        if transpose:
            R = R.T
        phi, psi, the = matrix2euler(R)
        motl["motl_idx"][i] = i + 1
        motl["subtomo_num"][i] = i + 1
        motl["tomo_num"][i] = tomo_numbers[tomo]
        motl["object"][i] = i + 1
        motl["orig_x"][i], motl["orig_y"][i], motl["orig_z"][i] = r[POSITION]
        motl["score"][i] = r[SCORE]
        motl["halfset"][i] = "A" if int(round(r[HALF_SET])) == 1 else "B"
        motl["phi"][i], motl["psi"][i], motl["the"][i] = phi, psi, the
        motl["class"][i] = 1
    return motl, {t: tomo_numbers[t] for t in sorted(geom)}
