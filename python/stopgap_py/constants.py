# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Source-cited constant zoo — the first testable rung (no algorithms yet).

Every value here is transcribed from a specific STOPGAP source location and is
pinned by ``tests/test_constants.py`` so a later refactor cannot silently drift a
magic number. Citations are ``file:line`` in the upstream STOPGAP MATLAB source tree.
"""
from __future__ import annotations

import math

# --- FLCF / bandpass / mask binarization cutoff -----------------------------
# Filters and rotated masks are hard-zeroed below this value throughout STOPGAP
# (e.g. sg_bandpass_filter_1d.m, generate_wedgemask_slices.m, and the
# `rot_mask(rot_mask < exp(-2)) = 0` threshold in stopgap_parallel_tm.m).
EXP_MINUS_2 = math.exp(-2)  # ≈ 0.1353352832366127

# --- Grant & Grigorieff (2015) critical-exposure dose filter defaults -------
# generate_exposure_filter_slices.m / generate_tm_exposure_filter.m:
#   critical_exposure(f) = a * f**b + c ;  attenuation = exp(-dose / (2*critical))
# Overridable per dataset via wedgelist `crit_exp_param`.
CRIT_EXP_A = 0.245
CRIT_EXP_B = -1.665
CRIT_EXP_C = 2.81

# --- tom_rotatec.c cardinal-angle exact-trig table --------------------------
# sg_toolbox/tom/tom_rotatec.c:120-156. When an input Euler angle (in DEGREES)
# is EXACTLY equal (float ==) to one of these 16 values, the C mex substitutes
# the exact cos/sin below instead of calling libm cos()/sin(). Reproducing this
# is required for bit-parity of rotations at cardinal angles.
_S2 = math.sqrt(2) / 2  # 0.70710678…
_S3 = math.sqrt(3) / 2  # 0.86602540…

CARDINAL_ANGLES = (0, 30, 45, 60, 90, 120, 135, 150,
                   180, 210, 225, 240, 270, 300, 315, 330)

CARDINAL_COS = (1.0, _S3, _S2, 0.5, 0.0, -0.5, -_S2, -_S3,
                -1.0, -_S3, -_S2, -0.5, 0.0, 0.5, _S2, _S3)

CARDINAL_SIN = (0.0, 0.5, _S2, _S3, 1.0, _S3, _S2, 0.5,
                0.0, -0.5, -_S2, -_S3, -1.0, -_S3, -_S2, -0.5)

# Fast lookup: exact-degree -> (cos, sin). Matches the C `angles[i] == angle`.
CARDINAL_TRIG = {
    a: (c, s) for a, c, s in zip(CARDINAL_ANGLES, CARDINAL_COS, CARDINAL_SIN)
}


def resolve_trig(angle_deg: float) -> tuple[float, float]:
    """(cos, sin) of an angle in degrees, honouring the cardinal-angle table.

    Faithful to ``tom_rotatec.c``: if ``angle_deg`` is exactly one of the 16
    cardinal values, return the tabulated exact trig; otherwise fall back to
    ``cos``/``sin`` of the radian-converted angle.
    """
    hit = CARDINAL_TRIG.get(angle_deg)
    if hit is not None:
        return hit
    r = angle_deg * math.pi / 180.0
    return math.cos(r), math.sin(r)


# --- STOPGAP motive-list field order (sg_get_motl_fields.m) ------------------
# 16 fields, this exact order — the fixed-width writer depends on it. `halfset`
# is a single char ('A'/'B'); the rest are numeric (int32 or single). Floats are
# written at 4 decimal places (sg_motl_write2.m).
MOTL_FIELDS = (
    "motl_idx", "tomo_num", "object", "subtomo_num", "halfset",
    "orig_x", "orig_y", "orig_z", "score",
    "x_shift", "y_shift", "z_shift",
    "phi", "psi", "the", "class",
)
MOTL_INT_FIELDS = frozenset(
    {"motl_idx", "tomo_num", "object", "subtomo_num", "class"}
)
MOTL_CHAR_FIELDS = frozenset({"halfset"})
MOTL_FLOAT_DECIMALS = 4  # sg_motl_write2.m fixed-width `%.4f`
MOTL_STAR_BLOCK = "stopgap_motivelist"

# --- STAR data-block name -> subprogram (src/stopgap/stopgap.m dispatch) -----
STAR_BLOCK_TO_SUBPROGRAM = {
    "stopgap_subtomo_parameters": "subtomo",
    "stopgap_tm_parameters": "tm",
    "stopgap_extract_parameters": "extract",
    "stopgap_pca_parameters": "pca",
    "stopgap_vmap_parameters": "vmap",
    "stopgap_tps_parameters": "tube_ps",
}
