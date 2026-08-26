# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: sg_sphere + the phase-randomized (mask-corrected) FSC.

Oracle: cd parity && ./oracle_console.sh rungs/fsc_phaserand.sgcmds dumps/fsc_phaserand

The randomization itself is RNG-dependent (DIVERGENCE D-14), so the checks split into:
  * bit-parity   — sg_sphere, and the per-shell counts of randomized voxels, which fix the
                   shell-boundary convention that upstream gets wrong (DIVERGENCE D-18)
  * statistical  — the mean randomized FSC, compared loosely
  * property     — the patched boundary leaves shell == cutoff untouched; the stock one
                   collapses it despite that shell containing no randomized voxels
Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.geom import masks
from stopgap_py.subtomo import fsc as fscmod

MAT = (pathlib.Path(__file__).resolve().parents[2]
       / "parity" / "dumps" / "fsc_phaserand" / "fsc_phaserand_oracle.mat")


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _run(m, boundary, n_repeats=40, seed=0):
    return fscmod.phase_randomized_fsc(
        m["refA"].astype(np.float32), m["refB"].astype(np.float32),
        m["mask"].astype(np.float32), int(m["cutoff"].ravel()[0]),
        n_repeats=n_repeats, seed=seed, boundary=boundary)


# --------------------------------------------------------------------------- sg_sphere

def test_sphere_matches_oracle():
    m = _load()
    got = backend.to_numpy(masks.sphere(24, 6, 2))
    np.testing.assert_allclose(got, m["mask"], atol=1e-12)


def test_hard_sphere_matches_oracle():
    m = _load()
    got = backend.to_numpy(masks.sphere(24, 6, 0))
    np.testing.assert_array_equal(got, m["sphere_hard"])


def test_offcentre_sphere_matches_oracle():
    m = _load()
    # MATLAB centre [10 12 14] is 1-based -> 0-based [9 11 13]
    got = backend.to_numpy(masks.sphere([24, 24, 24], 5, 1.5, center=[9, 11, 13]))
    np.testing.assert_allclose(got, m["sphere_off"], atol=1e-12)


def test_sphere_taper_reaches_zero_at_radius_plus_sqrt2_sigma():
    """The taper is exp(-((d-r)/sigma)^2) truncated at exp(-2) — NOT a unit-sigma Gaussian."""
    s = backend.to_numpy(masks.sphere(32, 6, 2))
    x, y, z = np.meshgrid(*[np.arange(32) - 16] * 3, indexing="ij")
    dist = np.sqrt(x * x + y * y + z * z)
    assert s[dist <= 6].min() == 1.0
    assert s[dist > 6 + np.sqrt(2) * 2].max() == 0.0
    assert s[(dist > 6) & (dist < 6 + np.sqrt(2) * 2)].max() > 0.0


# ------------------------------------------------------------------- boundary convention

@pytest.mark.parametrize("boundary, key", [("stock", "n_pr_stock"), ("fixed", "n_pr_fixed")])
def test_randomized_voxel_counts_match_oracle(boundary, key):
    m = _load()
    _, _, _, diag = _run(m, boundary, n_repeats=1)
    np.testing.assert_array_equal(diag["n_randomized_per_shell"], m[key].ravel().astype(int))


def test_cutoff_shell_holds_no_randomized_voxels_under_either_boundary():
    m = _load()
    cutoff = int(m["cutoff"].ravel()[0])
    for boundary in ("stock", "fixed"):
        _, _, _, diag = _run(m, boundary, n_repeats=1)
        assert diag["n_randomized_per_shell"][cutoff - 1] == 0


def test_patched_boundary_leaves_cutoff_shell_at_the_raw_fsc():
    m = _load()
    cutoff = int(m["cutoff"].ravel()[0])
    corr, curve, _, diag = _run(m, "fixed")
    assert diag["cutoff_shell"] == cutoff
    np.testing.assert_allclose(corr[:cutoff], curve[:cutoff], rtol=0, atol=0)
    np.testing.assert_allclose(corr[cutoff - 1], m["fsc"].ravel()[cutoff - 1], atol=1e-4)


def test_stock_boundary_collapses_the_cutoff_shell():
    """Reproduce the upstream artefact: shell == cutoff is corrected but not randomized."""
    m = _load()
    cutoff = int(m["cutoff"].ravel()[0])
    corr, curve, _, _ = _run(m, "stock")
    assert curve[cutoff - 1] > 0.5                       # real signal in that shell
    assert corr[cutoff - 1] < curve[cutoff - 1] - 0.3    # and it collapses
    np.testing.assert_allclose(corr[cutoff - 1], m["corr_stock"].ravel()[cutoff - 1], atol=0.6)


# ------------------------------------------------------------------------- statistical

@pytest.mark.parametrize("boundary, key", [("stock", "mean_rstock"), ("fixed", "mean_rfixed")])
def test_mean_randomized_fsc_statistically_matches_oracle(boundary, key):
    m = _load()
    _, _, mean_rfsc, _ = _run(m, boundary)
    np.testing.assert_allclose(mean_rfsc, m[key].ravel(), atol=0.15)  # D-14: RNG differs


def test_protected_region_is_identical_between_boundaries():
    m = _load()
    cutoff = int(m["cutoff"].ravel()[0])
    corr_s, curve, _, _ = _run(m, "stock")
    corr_f, _, _, _ = _run(m, "fixed")
    np.testing.assert_allclose(corr_s[:cutoff - 1], corr_f[:cutoff - 1], atol=0)


# ---------------------------------------------------------------------------- read-out

def test_sustained_crossing_ignores_a_transient_dip():
    curve = np.array([1.0, 0.9, 0.05, 0.8, 0.6, 0.3, 0.1, 0.05])
    assert fscmod.sustained_crossing(curve, 0.143) == 7    # not shell 3
    assert fscmod.sustained_crossing(np.ones(5), 0.143) is None
