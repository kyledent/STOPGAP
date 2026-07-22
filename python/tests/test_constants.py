# SPDX-License-Identifier: GPL-3.0-or-later
"""Pin the source-cited constants against their STOPGAP source values."""
import math

import numpy as np
import pytest

from stopgap_py import constants as C


def test_exp_minus_2():
    assert C.EXP_MINUS_2 == pytest.approx(math.exp(-2))


def test_crit_exp_defaults():
    # generate_exposure_filter_slices.m defaults (Grant & Grigorieff 2015)
    assert (C.CRIT_EXP_A, C.CRIT_EXP_B, C.CRIT_EXP_C) == (0.245, -1.665, 2.81)


def test_cardinal_table_lengths():
    assert len(C.CARDINAL_ANGLES) == 16
    assert len(C.CARDINAL_COS) == 16
    assert len(C.CARDINAL_SIN) == 16


@pytest.mark.parametrize("ang", C.CARDINAL_ANGLES)
def test_cardinal_trig_matches_true_trig(ang):
    # The tabulated exact values must equal the true trig to full double precision
    c, s = C.CARDINAL_TRIG[ang]
    assert c == pytest.approx(math.cos(math.radians(ang)), abs=1e-12)
    assert s == pytest.approx(math.sin(math.radians(ang)), abs=1e-12)


def test_cardinal_90_is_exactly_zero_cos():
    # The whole point of the table: cos(90°) is exactly 0.0, not 6e-17
    c, s = C.resolve_trig(90)
    assert c == 0.0 and s == 1.0


def test_resolve_trig_noncardinal_falls_back():
    c, s = C.resolve_trig(37.0)
    assert c == pytest.approx(math.cos(math.radians(37.0)))
    assert s == pytest.approx(math.sin(math.radians(37.0)))


def test_motl_field_order():
    # sg_get_motl_fields.m — 16 fields, exact order
    assert C.MOTL_FIELDS == (
        "motl_idx", "tomo_num", "object", "subtomo_num", "halfset",
        "orig_x", "orig_y", "orig_z", "score",
        "x_shift", "y_shift", "z_shift", "phi", "psi", "the", "class",
    )
    assert C.MOTL_FLOAT_DECIMALS == 4


def test_star_dispatch_table():
    assert C.STAR_BLOCK_TO_SUBPROGRAM["stopgap_tm_parameters"] == "tm"
    assert C.STAR_BLOCK_TO_SUBPROGRAM["stopgap_subtomo_parameters"] == "subtomo"
