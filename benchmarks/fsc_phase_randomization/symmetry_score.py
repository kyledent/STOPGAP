#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""symmetry_score.py -- infrastructure for scoring rotational symmetry in the
self-correlation function of a map.

`symmetry_evaluation.py` asks whether a 2-fold is present by correlating a map with
its own rotated copy.  That measurement is easy to take and easy to misread, and
this module exists to make the reading defensible.  Five things bite, and each has
a function here:

1. THE BASELINE IS NOT ZERO.
   A map's density envelope correlates with itself under *any* rotation, so the
   self-CC has a floor -- ~0.18 for these maps.  A score of 0.31 against a floor of
   0.18 is not "a 2-fold at 0.31".  `angle_baseline` and `direction_baseline`
   measure that floor from the same map, and `score` quotes the peak as a z-score
   against it.

2. INTERPOLATION CAN COST MORE THAN THE SIGNAL BEING MEASURED.
   On a 32^3 grid a cubic-interpolated rotation about an ARBITRARY axis loses ~0.28
   of self-CC, so an interpolated score and an exact score are different quantities
   and must never be compared.  The loss is not universal, though: for a 180 deg
   rotation about a COORDINATE axis, centred at N/2, grid points map exactly onto
   grid points and the ceiling is 1.0.  Measure it rather than assuming either way.
   `interpolation_ceiling` measures the loss directly -- symmetrise the map about
   the axis, which makes it exactly invariant, then push it through the *same*
   interpolated rotation; whatever it loses is pure interpolation.  `score`
   reports `cc / ceiling`, which is comparable across axes and interpolation
   orders.

3. THE BOX CONTAINS THE NEIGHBOURS.
   For a paracrystalline specimen the box holds several lattice repeats, and a
   symmetry obeyed by one repeat can be swamped by neighbours that do not share
   it.  `radius_sweep` measures the score as a function of a spherical mask radius,
   from a single repeat out to the whole box.

4. THE CENTRE IS A LINE IN THE BOX, NOT A PROPERTY OF THE DENSITY.
   A rotation about the wrong point destroys a real symmetry, so the centre has to
   be got right -- but "recentre on the centre of mass first" is WRONG ADVICE, and
   the positive control says so.  Iteration 31 had C2 applied about the box centre,
   so it is exactly invariant about that point and about no other.  Rotating it
   about its own centre of mass -- a mere 4.7 A away -- drops its score from ~0.92
   to ~0.15.  A symmetry axis is a line in the box; the centre of mass is a
   property of the density envelope and there is no reason for them to coincide.
   Use the box centre by default, and let `optimise_centre` search from there.
   `centre_of_mass` is provided for the comparison, not as the default.

5. A SYMMETRISED MAP PROVES NOTHING.
   Measuring symmetry on a map that had that symmetry applied is circular.  Use it
   only as a positive control -- which is what `interpolation_ceiling` does with it.
   The evidence has to come from the unsymmetrised map, and ideally from the two
   half-maps INDEPENDENTLY (`gold_standard`), since a single average can inherit
   symmetry from the reference used to align it.

Two further tools:

  `symmetry_fsc` makes the measurement RESOLUTION-RESOLVED -- the FSC between a map
  and its own rotated copy.  A 2-fold obeyed only at low resolution and a weak
  2-fold obeyed everywhere give the same single number but different curves, and
  they mean different things.

  `phase_randomised_baseline` answers a different question from the angle baseline:
  not "is 180 degrees special for this map" but "would any map with this power
  spectrum score this well".  It keeps the amplitudes and randomises the phases
  beyond a cutoff shell.  Compare it on the EXCESS statistic, never on the raw
  self-CC: a phase-randomised map is much smoother than the real one and floors
  ~0.3 higher, so a raw comparison compares smoothness and inverts the verdict
  (here: null 0.21 vs observed 0.10 raw, but 0.04 vs 0.25 on the excess).

CONVENTIONS THAT MUST NOT BE GOT WRONG
--------------------------------------
* Density sign: these maps have dark (negative) protein.  Every density-masked
  score thresholds *above* the mean, so on an uninverted map the mask selects
  solvent and the score is meaningless -- it returned -0.27 for a map that is
  symmetric to 0.87.  Call `protein_positive` first; every entry point here does.
* Centre convention: STOPGAP/MATLAB centre a box at `floor(N/2)+1` (0-based `N/2`),
  so an exact 180 deg flip is `flip` then `roll(+1)`, i.e. `j -> N-j`.  The plain
  numpy flip is half a voxel out and scores 0.70 instead of 0.93 on a symmetrised
  map -- enough to look like a failed symmetry.

Usable as a library or as a CLI on one map:

    python3 symmetry_score.py --map <map.mrc> --axis z --order 2
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import skew

import fsc_core as fc

AXES = {"z": np.array([1.0, 0.0, 0.0]),      # arrays are (z, y, x)
        "y": np.array([0.0, 1.0, 0.0]),
        "x": np.array([0.0, 0.0, 1.0])}


# --------------------------------------------------------------------------- #
# conventions
# --------------------------------------------------------------------------- #
def protein_positive(vol):
    """Return the map with protein POSITIVE, and whether it had to be inverted."""
    return (-vol, True) if skew(np.asarray(vol).ravel()) < 0 else (np.asarray(vol), False)


def exact_c2(vol, axis: int, matlab_centre: bool = True):
    """Exact 180 deg rotation about a coordinate axis -- index flip, no interpolation.

    `axis` is 0/1/2 in (z, y, x).  See the module docstring on the centre
    convention: with MATLAB's centre the flip is `j -> N-j`.
    """
    out = vol
    for a in [a for a in range(3) if a != axis]:
        out = np.flip(out, axis=a)
        if matlab_centre:
            out = np.roll(out, 1, axis=a)
    return out


def centre_of_mass(vol, thr_sigma: float = 0.5):
    """Centre of mass of the density above `mean + thr_sigma * sd`, in voxels (z,y,x).

    Thresholding matters: over a full box the solvent dominates and the centre of
    mass of the raw map is just the box centre.
    """
    v = np.asarray(vol, float)
    thr = v.mean() + thr_sigma * v.std()
    w = np.clip(v - thr, 0, None)
    if w.sum() <= 0:
        return np.array(v.shape, float) / 2.0
    g = np.mgrid[0:v.shape[0], 0:v.shape[1], 0:v.shape[2]].astype(float)
    return np.array([(g[k] * w).sum() / w.sum() for k in range(3)])


def rotate_volume(vol, R, centre=None, order: int = 3):
    """Rotate about `centre` (default: the box centre) with spline interpolation."""
    c = np.array(vol.shape, float) / 2.0 if centre is None else np.asarray(centre, float)
    return affine_transform(vol, R, offset=c - R @ c, order=order,
                            mode="constant", cval=0.0)


def rotation(axis, angle_deg: float):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    return Rot.from_rotvec(a * np.deg2rad(angle_deg)).as_matrix()


def symmetrise(vol, axis, order: int, centre=None, interp_order: int = 3):
    """Average the map over the `order`-fold rotations about `axis`.

    The result is invariant under that rotation *by construction*, which is what
    makes it the right positive control for `interpolation_ceiling`.
    """
    acc = np.array(vol, dtype=float)
    for k in range(1, order):
        acc = acc + rotate_volume(vol, rotation(axis, 360.0 * k / order), centre,
                                  interp_order)
    return acc / order


# --------------------------------------------------------------------------- #
# masks
# --------------------------------------------------------------------------- #
def spherical_mask(shape, radius_px: float, centre=None, sigma_px: float = 0.0):
    """Soft-edged sphere, optionally about a non-box centre.

    `fc.sphere` centres on `dims // 2`; this wraps it so the mask can follow the
    density's own centre of mass.
    """
    c = np.array(shape, float) / 2.0 if centre is None else np.asarray(centre, float)
    return fc.sphere(np.array(shape), radius_px, sigma=sigma_px, center=c)


def _density_mask(vol, rot, thr_sigma: float):
    thr = vol.mean() + thr_sigma * vol.std()
    return (vol > thr) | (rot > thr)


# --------------------------------------------------------------------------- #
# the score itself
# --------------------------------------------------------------------------- #
def self_cc(vol, R, centre=None, mask=None, thr_sigma: float = 0.5,
            interp_order: int = 3, rot=None):
    """Correlation of a map with its own rotation, over the density region.

    Masking to the density is not optional: over a full box the solvent dominates a
    plain CC and every rotation looks symmetric.  `mask` optionally restricts the
    comparison further -- to one lattice repeat, say.
    """
    rot = rotate_volume(vol, R, centre, interp_order) if rot is None else rot
    m = _density_mask(vol, rot, thr_sigma)
    if mask is not None:
        m = m & (mask > 0.5)
    if m.sum() < 8:
        return float("nan")
    a, b = vol[m], rot[m]
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else -1.0


def interpolation_ceiling(vol, axis, order: int, centre=None, mask=None,
                          thr_sigma: float = 0.5, interp_order: int = 3):
    """The score a PERFECTLY symmetric map achieves through the same interpolator.

    Symmetrising makes the map exactly invariant under the rotation, so whatever
    the interpolated measurement then loses is interpolation, not asymmetry.  This
    is the denominator that makes scores comparable between a coordinate-aligned
    axis (which can use an exact index flip) and an arbitrary one (which cannot).
    """
    sym = symmetrise(vol, axis, order, centre, interp_order)
    R = rotation(axis, 360.0 / order)
    return self_cc(sym, R, centre, mask, thr_sigma, interp_order)


def angle_baseline(vol, axis, centre=None, mask=None, thr_sigma: float = 0.5,
                   interp_order: int = 3, step: float = 10.0,
                   exclude_deg: float = 25.0, order: int = 2):
    """Self-CC at rotation angles about `axis` that are NOT symmetry operations.

    This is the floor the symmetry peak has to clear: it is the same map, the same
    axis, the same interpolation, differing only in that the angle is not a
    symmetry operation.  Angles within `exclude_deg` of any multiple of 360/order
    (and of 0) are excluded.
    """
    sym_angles = [360.0 * k / order for k in range(order)]
    out = []
    for ang in np.arange(step, 360.0, step):
        if min(min(abs(ang - s), 360.0 - abs(ang - s)) for s in sym_angles) < exclude_deg:
            continue
        out.append(self_cc(vol, rotation(axis, ang), centre, mask, thr_sigma,
                           interp_order))
    return np.array([v for v in out if np.isfinite(v)])


def direction_baseline(vol, n_dirs: int = 200, angle: float = 180.0, centre=None,
                       mask=None, thr_sigma: float = 0.5, interp_order: int = 3,
                       exclude_axis=None, exclude_deg: float = 20.0):
    """Self-CC of the same rotation about many directions -- 'is this axis special?'

    `exclude_axis` drops directions close to the axis under test, so the candidate
    does not contribute to its own baseline.
    """
    dirs = fibonacci_directions(n_dirs)
    if exclude_axis is not None:
        a = np.asarray(exclude_axis, float)
        a = a / np.linalg.norm(a)
        keep = np.abs(dirs @ a) < np.cos(np.deg2rad(exclude_deg))
        dirs = dirs[keep]
    return np.array([self_cc(vol, rotation(d, angle), centre, mask, thr_sigma,
                             interp_order) for d in dirs])


def excess_over_baseline(vol, axis, order: int = 2, centre=None, mask=None,
                         thr_sigma: float = 0.5, interp_order: int = 3):
    """Self-CC at the symmetry angle MINUS this map's own angle baseline.

    This, not the raw self-CC, is the statistic to compare between maps.  The raw
    score carries a floor that depends on how smooth the map is, and smoothness
    varies wildly between a real map and a phase-randomised one -- a randomised map
    here floors at +0.18 while the real map floors at -0.15.  Comparing raw scores
    across such maps compares their smoothness, not their symmetry.
    """
    cc = self_cc(vol, rotation(axis, 360.0 / order), centre, mask, thr_sigma,
                 interp_order)
    base = angle_baseline(vol, axis, centre, mask, thr_sigma, interp_order,
                          order=order)
    return float(cc - base.mean()) if len(base) else float("nan")


def phase_randomised_baseline(vol, axis, order: int = 2, n: int = 20,
                              cutoff_shell: int = 2, centre=None, mask=None,
                              thr_sigma: float = 0.5, interp_order: int = 3,
                              seed: int = 0, statistic: str = "excess"):
    """Null from maps with the SAME power spectrum but randomised phases.

    Answers a different question from `angle_baseline`: not "is this angle special
    for this map" but "would any map with this radial power spectrum score this
    well by chance".

    Two traps, both of which invert the verdict if missed:

    * `statistic='excess'` (the default) returns each randomised map's self-CC at
      the symmetry angle MINUS its own angle baseline.  Returning the raw self-CC
      instead compares smoothness rather than symmetry, and on these maps that
      makes the null look *higher* than the observation (+0.21 vs +0.10) when the
      excesses in fact run the other way (+0.04 vs +0.25).
    * `cutoff_shell` must be BELOW the resolution at which the symmetry is claimed.
      Shells at or below it keep their phases, so if the symmetry lives at low
      resolution and the cutoff is high, the null retains the very signal it is
      supposed to remove.
    """
    rng = np.random.default_rng(seed)
    idx, _, _ = fc.shell_index(vol.shape)
    F = np.fft.fftn(vol)
    out = []
    for _ in range(n):
        ph = rng.uniform(-np.pi, np.pi, size=vol.shape)
        G = np.where(idx > cutoff_shell, np.abs(F) * np.exp(1j * ph), F)
        rand = np.real(np.fft.ifftn(G))
        if statistic == "excess":
            out.append(excess_over_baseline(rand, axis, order, centre, mask,
                                            thr_sigma, interp_order))
        else:
            out.append(self_cc(rand, rotation(axis, 360.0 / order), centre, mask,
                               thr_sigma, interp_order))
    return np.array([v for v in out if np.isfinite(v)])


def fibonacci_directions(n: int):
    """~Uniform directions on a hemisphere (rotation axes are undirected)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(phi), np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta)], 1)


# --------------------------------------------------------------------------- #
# resolution-resolved symmetry
# --------------------------------------------------------------------------- #
def symmetry_fsc(vol, axis, order: int = 2, centre=None, mask=None,
                 interp_order: int = 3, n_shells=None):
    """FSC between a map and its own rotated copy -- symmetry, resolution by resolution.

    A single self-CC cannot tell a 2-fold obeyed only at low resolution from a weak
    2-fold obeyed at all resolutions; this can, and the two mean different things
    for whether the symmetry should be applied.

    The `ceiling` curve is the same measurement on the symmetrised map, i.e. the
    resolution-dependent interpolation loss, so `curve / ceiling` is the part that
    is really about the specimen.
    """
    m = np.ones_like(vol) if mask is None else mask
    R = rotation(axis, 360.0 / order)
    rot = rotate_volume(vol, R, centre, interp_order)
    curve = fc.plain_fsc(vol, rot, m, n_shells=n_shells)

    sym = symmetrise(vol, axis, order, centre, interp_order)
    sym_rot = rotate_volume(sym, R, centre, interp_order)
    ceiling = fc.plain_fsc(sym, sym_rot, m, n_shells=n_shells)
    return {"fsc": np.asarray(curve), "ceiling": np.asarray(ceiling)}


# --------------------------------------------------------------------------- #
# top-level scoring
# --------------------------------------------------------------------------- #
@dataclass
class SymmetryScore:
    axis: tuple
    order: int
    cc: float                      # interpolated self-CC at the symmetry angle
    cc_exact: float                # exact index-flip score, if the axis allows it
    ceiling: float                 # what a perfectly symmetric map scores here
    normalised: float              # cc / ceiling -- comparable across axes
    baseline_mean: float
    baseline_sd: float
    z: float                       # (cc - baseline_mean) / baseline_sd
    n_baseline: int
    mask_radius_A: float = float("nan")
    centre: tuple = field(default=(np.nan,) * 3)
    inverted: bool = False
    note: str = ""


def score(vol, axis, order: int = 2, centre=None, mask=None, thr_sigma: float = 0.5,
          interp_order: int = 3, baseline: str = "angle", n_dirs: int = 200,
          pixelsize: float = 1.0, mask_radius_px: float = float("nan"),
          already_positive: bool = False) -> SymmetryScore:
    """Score one candidate symmetry, with everything the number needs to be read.

    `baseline` is 'angle' (other rotation angles about the same axis) or
    'direction' (the same angle about other axes).  Both are floors measured on the
    same map with the same interpolation; they answer slightly different questions
    and it is worth quoting whichever is the more conservative.
    """
    v, inv = (vol, False) if already_positive else protein_positive(vol)
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    R = rotation(a, 360.0 / order)

    cc = self_cc(v, R, centre, mask, thr_sigma, interp_order)
    ceil = interpolation_ceiling(v, a, order, centre, mask, thr_sigma, interp_order)

    # Exact index flip, only when the axis is a coordinate axis and order is 2.
    cc_exact = float("nan")
    if order == 2:
        for k, unit in enumerate(np.eye(3)):
            if abs(abs(a @ unit) - 1.0) < 1e-6:
                rot = exact_c2(v, k)
                cc_exact = self_cc(v, None, centre, mask, thr_sigma, rot=rot)
                break

    if baseline == "direction":
        base = direction_baseline(v, n_dirs, 360.0 / order, centre, mask, thr_sigma,
                                  interp_order, exclude_axis=a)
    else:
        base = angle_baseline(v, a, centre, mask, thr_sigma, interp_order, order=order)
    bm, bs = (float(np.mean(base)), float(np.std(base))) if len(base) else (np.nan, np.nan)

    return SymmetryScore(
        axis=tuple(float(x) for x in a), order=order, cc=cc, cc_exact=cc_exact,
        ceiling=ceil, normalised=(cc / ceil if ceil and np.isfinite(ceil) and ceil > 0
                                  else float("nan")),
        baseline_mean=bm, baseline_sd=bs,
        z=float((cc - bm) / bs) if bs and bs > 0 else float("nan"),
        n_baseline=int(len(base)),
        mask_radius_A=mask_radius_px * pixelsize,
        centre=tuple(float(x) for x in (centre if centre is not None
                                        else np.array(v.shape) / 2.0)),
        inverted=inv)


def radius_sweep(vol, axis, radii_px, order: int = 2, centre=None, pixelsize: float = 1.0,
                 sigma_px: float = 0.0, thr_sigma: float = 0.5, interp_order: int = 3,
                 baseline: str = "angle") -> list:
    """Score as a function of how much of the box is included.

    The point of this sweep: for a paracrystalline specimen the box holds several
    repeats, and a symmetry obeyed by one repeat can be diluted by neighbours that
    do not share it.  If the score rises as the mask tightens onto a single repeat,
    that is the signature; if it is flat or falls, the symmetry is not a property of
    the repeat.
    """
    v, _ = protein_positive(vol)
    out = []
    for r in radii_px:
        m = spherical_mask(v.shape, r, centre, sigma_px)
        s = score(v, axis, order, centre, m, thr_sigma, interp_order, baseline,
                  pixelsize=pixelsize, mask_radius_px=r, already_positive=True)
        out.append(s)
    return out


def optimise_centre(vol, axis, order: int = 2, centre=None, mask=None, span_px: float = 2.0,
                    step_px: float = 1.0, thr_sigma: float = 0.5, interp_order: int = 3):
    """Local search over the rotation centre; returns (best_centre, best_cc, gain)."""
    v, _ = protein_positive(vol)
    c0 = np.array(v.shape, float) / 2.0 if centre is None else np.asarray(centre, float)
    R = rotation(axis, 360.0 / order)
    best_c, best = c0, self_cc(v, R, c0, mask, thr_sigma, interp_order)
    base = best
    rng = np.arange(-span_px, span_px + 1e-9, step_px)
    for dz in rng:
        for dy in rng:
            for dx in rng:
                c = c0 + np.array([dz, dy, dx])
                s = self_cc(v, R, c, mask, thr_sigma, interp_order)
                if np.isfinite(s) and s > best:
                    best, best_c = s, c
    return best_c, float(best), float(best - base)


def gold_standard(half_a, half_b, axis, order: int = 2, centre=None, mask=None,
                  thr_sigma: float = 0.5, interp_order: int = 3,
                  baseline: str = "angle", pixelsize: float = 1.0,
                  mask_radius_px: float = float("nan")) -> dict:
    """Score the two half-maps INDEPENDENTLY.

    A symmetry measured on the average of two half-maps can be inherited from the
    reference used to align them.  A symmetry present in each half independently
    cannot be explained that way, and is much the stronger evidence.  Reported with
    each half's own baseline, because the halves are noisier than the average and
    so have a higher floor.
    """
    sa = score(half_a, axis, order, centre, mask, thr_sigma, interp_order, baseline,
               pixelsize=pixelsize, mask_radius_px=mask_radius_px)
    sb = score(half_b, axis, order, centre, mask, thr_sigma, interp_order, baseline,
               pixelsize=pixelsize, mask_radius_px=mask_radius_px)
    return {"A": asdict(sa), "B": asdict(sb),
            "both_clear_2sigma": bool(sa.z > 2 and sb.z > 2),
            "min_z": float(min(sa.z, sb.z))}


# --------------------------------------------------------------------------- #
def main():
    import mrcfile
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--axis", default="z", help="z|y|x or three comma-separated numbers (z,y,x)")
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--mask-radius-A", type=float, default=None)
    ap.add_argument("--com-centre", action="store_true",
                    help="rotate about the density centre of mass, not the box centre")
    ap.add_argument("--baseline", choices=["angle", "direction"], default="angle")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    with mrcfile.open(args.map, permissive=True) as m:
        vol = m.data.astype(np.float64)
        px = float(f"{float(m.voxel_size.x):.6g}") or 1.0
    axis = (AXES[args.axis] if args.axis in AXES
            else np.array([float(t) for t in args.axis.split(",")]))
    v, inv = protein_positive(vol)
    centre = centre_of_mass(v) if args.com_centre else None
    mask = None
    r_px = float("nan")
    if args.mask_radius_A:
        r_px = args.mask_radius_A / px
        mask = spherical_mask(v.shape, r_px, centre)

    s = score(v, axis, args.order, centre, mask, baseline=args.baseline,
              pixelsize=px, mask_radius_px=r_px, already_positive=True)
    s.inverted = inv
    out = asdict(s)
    out["map"] = os.path.basename(args.map)
    out["pixelsize_A"] = px
    print(json.dumps(out, indent=2, default=float))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2, default=float)


if __name__ == "__main__":
    main()
