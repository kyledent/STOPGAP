#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""symmetry_study.py -- the follow-up analyses that decide whether the C2 is real.

`symmetry_evaluation.py` (fig17) measured the 2-fold over the whole box, on the
average of the two half-maps, at one resolution, and quoted it as a bare number.
That left the C2 unproven rather than disproven, and named four things that would
settle it.  This runs all four, plus one prediction that comes from outside the
density.

  S1  MASK TO A SINGLE REPEAT.  The box holds several lattice repeats (~33.8 A),
      so a symmetry obeyed by one repeat can be diluted by neighbours that do not
      share it.  The score is swept against mask radius, from one repeat out to the
      whole box, with the rotation centred on the density's own centre of mass
      rather than the box centre (they differ by 5-8 A).

  S2  GOLD-STANDARD HALF-MAPS.  A symmetry measured on the average of two half-maps
      can be inherited from the reference used to align them.  Present
      independently in BOTH halves, it cannot be.  This is the strongest evidence
      available from these data and it had not been taken.

  S3  RESOLUTION-RESOLVED SYMMETRY.  The FSC between a map and its own rotated
      copy.  A 2-fold obeyed only at low resolution and a weak 2-fold obeyed
      everywhere give the same single number and mean different things.

  S4  SIGNIFICANCE AGAINST A NULL.  Three floors, all measured on the same map with
      the same interpolation: other rotation ANGLES about the same axis, the same
      angle about other DIRECTIONS, and PHASE-RANDOMISED maps with the same power
      spectrum.  The peak is quoted as a z-score, never bare.

  S5  THE PREDICTED AXIS.  The point-set analysis of the same specimen
      (subtomo_periodicity, fig7/fig9) finds subunits stacked in rails with a
      single-subunit repeat of 33.8 A.  A single-subunit repeat means a 2-fold
      cannot relate a subunit to its neighbour ALONG a rail; it must relate
      subunits in different rails, on an axis PARALLEL to the rails -- which is the
      box z axis.  That is an independent, prior prediction of the axis, so it can
      be tested directly instead of being found by searching 200 directions and
      paying the multiple-comparison cost.

Figures:
  fig19_symmetry_masking.png     S1, S2 and the centre optimisation
  fig20_symmetry_resolved.png    S3, S4, S5

Usage:
    python3 symmetry_study.py --maps <dir> --out <figdir>
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fsc_core as fc
import study_config as scfg
import symmetry_score as ss

warnings.filterwarnings("ignore", category=RuntimeWarning)


def sweep_curve(vol, axis, radii_px, centre, px, order=2, sigma_px=0.0):
    rows = ss.radius_sweep(vol, axis, radii_px, order=order, centre=centre,
                           pixelsize=px, sigma_px=sigma_px)
    return {
        "radius_A": np.array([r.mask_radius_A for r in rows]),
        "cc": np.array([r.cc for r in rows]),
        "cc_exact": np.array([r.cc_exact for r in rows]),
        "baseline_mean": np.array([r.baseline_mean for r in rows]),
        "baseline_sd": np.array([r.baseline_sd for r in rows]),
        "z": np.array([r.z for r in rows]),
        "rows": [r for r in rows],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", required=True,
                    help="directory holding the half-maps "
                         "ref_A_<iter>.mrc / ref_B_<iter>.mrc (+ optional ref_<iter>.mrc)")
    ap.add_argument("--out", default="figures",
                    help="directory to write figures and JSON into")
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--repeat-A", type=float, default=33.8,
                    help="lattice repeat, from the point-set analysis")
    ap.add_argument("--r-min-A", type=float, default=20.0)
    ap.add_argument("--r-step-A", type=float, default=7.16)
    ap.add_argument("--n-directions", type=int, default=200)
    ap.add_argument("--n-phase-null", type=int, default=25)
    ap.add_argument("--pr-cutoff", type=int, default=6)
    ap.add_argument("--label", default="native")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = scfg.apply(scfg.Dataset(args.maps, name=args.label))
    print(ds.describe())
    maps = ds.load()
    px, box = ds.pixelsize, ds.box
    half_box_A = 0.5 * box * px

    # protein-positive once, up front (see symmetry_score module docstring)
    V = {}
    for k, v in maps.items():
        V[k], inverted = ss.protein_positive(v)
    print(f"maps loaded: {sorted(V)}  (inverted for protein-positive: {inverted})")

    z_axis = ss.AXES["z"]                      # the imposed axis AND the predicted one
    radii_A = np.arange(args.r_min_A, half_box_A + 1e-6, args.r_step_A)
    radii_px = radii_A / px

    # ---------------- S1: mask radius, about the density centre --------------- #
    com = {k: ss.centre_of_mass(v) for k, v in V.items()}
    box_c = np.array([box / 2.0] * 3)
    off = {k: float(np.linalg.norm(c - box_c) * px) for k, c in com.items()}
    print("centre-of-mass offsets from the box centre (A): "
          + ", ".join(f"{k}={o:.1f}" for k, o in sorted(off.items(), key=str)))

    # PRIMARY CENTRE = THE BOX CENTRE, decided by the positive control below, not
    # assumed: iter 31 had C2 applied about the box centre, so it is exactly
    # invariant about that point and about no other. Rotating it about its own
    # centre of mass -- only 4.7 A away -- drops its score from ~0.92 to ~0.15.
    # A 2-fold axis is a line in the box, not a property of the density envelope,
    # so "recentre on the centre of mass first" is wrong advice for this test.
    sweeps = {}
    for key in [(21, "avg"), (31, "avg"), (21, "A"), (21, "B")]:
        if key not in V:
            continue
        sweeps[key] = {
            "box": sweep_curve(V[key], z_axis, radii_px, None, px, args.order),
            "com": sweep_curve(V[key], z_axis, radii_px, com[key], px, args.order),
        }
        print(f"  swept {key}")
    for key in [(31, "avg"), (21, "avg")]:
        if key in sweeps:
            b, c = sweeps[key]["box"]["cc"], sweeps[key]["com"]["cc"]
            print(f"  centre check {key}: box {b[0]:+.3f}..{b[-1]:+.3f}   "
                  f"com {c[0]:+.3f}..{c[-1]:+.3f}")

    # ---------------- centre optimisation at the single-repeat radius --------- #
    r_rep_px = (args.repeat_A / 2.0 + args.repeat_A / 2.0) / px      # ~ one repeat across
    r_rep_px = max(r_rep_px, args.r_min_A / px)
    box_centre = np.array(V[(21, "avg")].shape, float) / 2.0
    m_rep = ss.spherical_mask(V[(21, "avg")].shape, r_rep_px, None)
    best_c, best_cc, gain = ss.optimise_centre(V[(21, "avg")], z_axis, args.order,
                                               None, m_rep, span_px=2.0, step_px=1.0)
    print(f"centre optimisation at r={r_rep_px*px:.1f} A: cc {best_cc:.3f} "
          f"(gain {gain:+.3f}), shift from the box centre "
          f"{np.linalg.norm(best_c-box_centre)*px:.1f} A")

    # ---------------- S2: gold standard at a few radii ------------------------ #
    gs = {}
    for r_A in [args.repeat_A, 2 * args.repeat_A, half_box_A]:
        r_px = r_A / px
        m = ss.spherical_mask(V[(21, "avg")].shape, r_px, None)
        if (21, "A") in V and (21, "B") in V:
            gs[f"{r_A:.0f}"] = ss.gold_standard(V[(21, "A")], V[(21, "B")], z_axis,
                                                args.order, None, m,
                                                pixelsize=px, mask_radius_px=r_px)
    for k, g in gs.items():
        print(f"gold standard r={k} A: A z={g['A']['z']:.2f}  B z={g['B']['z']:.2f}  "
              f"both>2sigma={g['both_clear_2sigma']}")

    # ---------------- S3: resolution-resolved --------------------------------- #
    mask_full = ds.mask()
    sfsc = {}
    for key in [(21, "avg"), (31, "avg"), (21, "A"), (21, "B")]:
        if key in V:
            sfsc[key] = ss.symmetry_fsc(V[key], z_axis, args.order, None, mask_full)
    shells = np.arange(1, len(sfsc[(21, "avg")]["fsc"]))
    res_A = np.array([fc.shell_to_angstrom(s, box, px) for s in shells])

    # ---------------- S4: three nulls ----------------------------------------- #
    r_ref_px = 2 * args.repeat_A / px
    m_ref = ss.spherical_mask(V[(21, "avg")].shape, r_ref_px, None)
    v21 = V[(21, "avg")]
    obs = ss.self_cc(v21, ss.rotation(z_axis, 180.0), None, m_ref)
    null_angle = ss.angle_baseline(v21, z_axis, None, m_ref, order=args.order)
    null_dir = ss.direction_baseline(v21, args.n_directions, 180.0, None,
                                     m_ref, exclude_axis=z_axis)
    null_phase = ss.phase_randomised_baseline(v21, z_axis, args.order,
                                              args.n_phase_null, args.pr_cutoff,
                                              None, m_ref, statistic="excess")
    # The phase-randomised null is compared on the EXCESS statistic (see
    # symmetry_score.phase_randomised_baseline): a randomised map is far smoother
    # than the real one and floors ~0.3 higher, so comparing raw self-CC would
    # compare smoothness and invert the verdict.
    obs_excess = obs - null_angle.mean()
    nulls = {"angle": null_angle, "direction": null_dir}
    zs = {k: float((obs - v.mean()) / v.std()) if len(v) and v.std() > 0 else float("nan")
          for k, v in nulls.items()}
    zs["phase-randomised (excess)"] = (
        float((obs_excess - null_phase.mean()) / null_phase.std())
        if len(null_phase) and null_phase.std() > 0 else float("nan"))
    nulls["phase-randomised (excess)"] = null_phase
    print(f"observed cc at r={r_ref_px*px:.0f} A: {obs:.3f}; z = "
          + ", ".join(f"{k} {z:.2f}" for k, z in zs.items()))

    # ---------------- S5: predicted axis vs free search ----------------------- #
    dirs = ss.fibonacci_directions(args.n_directions)
    free = np.array([ss.self_cc(v21, ss.rotation(d, 180.0), None, m_ref)
                     for d in dirs])
    i_best = int(np.nanargmax(free))
    d_best = dirs[i_best]
    ang_to_z = float(np.rad2deg(np.arccos(min(abs(d_best @ z_axis), 1.0))))
    s_pred = ss.score(v21, z_axis, args.order, None, m_ref,
                      pixelsize=px, mask_radius_px=r_ref_px, already_positive=True)
    s_free = ss.score(v21, d_best, args.order, None, m_ref,
                      pixelsize=px, mask_radius_px=r_ref_px, already_positive=True)
    print(f"predicted axis (box z): cc {s_pred.cc:.3f}, normalised {s_pred.normalised:.3f}, "
          f"z {s_pred.z:.2f}")
    print(f"free-search best: cc {s_free.cc:.3f}, normalised {s_free.normalised:.3f}, "
          f"{ang_to_z:.0f} deg from z")

    # ============================ fig19 ====================================== #
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    styles = {(21, "avg"): ("navy", "-", "iter 21 (as refined)"),
              (31, "avg"): ("firebrick", "-", "iter 31 (C2 applied)")}
    for key, (c, ls, lab) in styles.items():
        if key not in sweeps:
            continue
        s = sweeps[key]["box"]
        ax.plot(s["radius_A"], s["cc"], color=c, ls=ls, lw=2.2, marker="o", ms=3,
                label=f"{lab}, about the BOX centre")
        ax.fill_between(s["radius_A"], s["baseline_mean"] - 2 * s["baseline_sd"],
                        s["baseline_mean"] + 2 * s["baseline_sd"], color=c, alpha=0.13)
        sc_ = sweeps[key]["com"]
        ax.plot(sc_["radius_A"], sc_["cc"], color=c, ls=":", lw=1.5,
                label=f"{lab}, about the centre of MASS")
    ax.axvline(args.repeat_A, color="seagreen", ls="--", lw=1.4,
               label=f"one repeat ({args.repeat_A:.0f} $\\AA$)")
    ax.axvline(2 * args.repeat_A, color="seagreen", ls=":", lw=1.2, label="two repeats")
    ax.set_xlabel("spherical mask radius ($\\AA$)")
    ax.set_ylabel("masked self-CC at 180$^\\circ$ about z")
    ax.set_title("A  Does the 2-fold survive masking to one repeat?\n"
                 "shaded = $\\pm2\\sigma$ of that map's own angle baseline", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for key, (c, ls, lab) in styles.items():
        if key not in sweeps:
            continue
        s = sweeps[key]["box"]
        ax.plot(s["radius_A"], s["z"], color=c, lw=2.2, marker="o", ms=3, label=lab)
    ax.axhline(2, color="grey", ls="--", lw=1.2, label="2$\\sigma$")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(args.repeat_A, color="seagreen", ls="--", lw=1.4)
    ax.set_xlabel("spherical mask radius ($\\AA$)")
    ax.set_ylabel("z against the angle baseline")
    ax.set_title("B  Significance vs mask radius", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for key, c, lab in [((21, "A"), "tab:blue", "half-map A"),
                        ((21, "B"), "tab:orange", "half-map B"),
                        ((21, "avg"), "k", "their average")]:
        if key not in sweeps:
            continue
        s = sweeps[key]["box"]
        ax.plot(s["radius_A"], s["cc"], color=c, lw=2.0, marker="o", ms=3, label=lab)
    ax.axvline(args.repeat_A, color="seagreen", ls="--", lw=1.4)
    ax.set_xlabel("spherical mask radius ($\\AA$)")
    ax.set_ylabel("masked self-CC")
    ax.set_title("C  Gold standard: is the 2-fold in BOTH halves\n"
                 "independently, or only in their average?", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.set_axis_off()
    lines = ["D  S1 + S2 summary", "",
             f"  box {box}$^3$ at {px:.3g} A/px, extent {box*px:.0f} A",
             f"  lattice repeat {args.repeat_A:.1f} A (from the point-set analysis)", ""]
    lines.append("  centre of mass offset from the box centre:")
    for k in sorted(off, key=str):
        lines.append(f"      {str(k):<14} {off[k]:5.1f} A")
    lines += ["", f"  centre optimisation at r = {r_rep_px*px:.0f} A:",
              f"      cc {best_cc:.3f}, gain {gain:+.3f}", ""]
    lines.append("  gold standard (half-maps independently):")
    lines.append(f"      {'radius':>8}{'A: z':>9}{'B: z':>9}{'both>2s':>10}")
    for k, g in gs.items():
        lines.append(f"      {k+' A':>8}{g['A']['z']:>9.2f}{g['B']['z']:>9.2f}"
                     f"{str(g['both_clear_2sigma']):>10}")
    lines += ["",
              "  A symmetry present in each half INDEPENDENTLY cannot",
              "  have been inherited from the alignment reference.",
              "  A symmetry present only in their average can.",
              "",
              "  iter 31 is the POSITIVE CONTROL only -- C2 was applied",
              "  to it, so it must score high and proves nothing."]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace",
            fontsize=8.5, transform=ax.transAxes)

    fig.suptitle("C2 symmetry: masking to a single repeat, centring, and the "
                 "half-map gold standard", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p19 = os.path.join(args.out, "fig19_symmetry_masking.png")
    fig.savefig(p19, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p19)

    # ============================ fig20 ====================================== #
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    for key, c, lab in [((21, "avg"), "navy", "iter 21 (as refined)"),
                        ((31, "avg"), "firebrick", "iter 31 (C2 applied)")]:
        if key not in sfsc:
            continue
        ax.plot(1.0 / res_A, sfsc[key]["fsc"][1:], color=c, lw=2.2, label=lab)
        ax.plot(1.0 / res_A, sfsc[key]["ceiling"][1:], color=c, lw=1.2, ls=":",
                label=f"{lab}, ceiling (symmetrised)")
    ax.axhline(0.143, color="grey", ls="--", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("spatial frequency (1/$\\AA$)")
    ax.set_ylabel("FSC(map, rotated map)")
    ax.set_title("A  Symmetry FSC: is the 2-fold obeyed at all\nresolutions, or only low ones?",
                 fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for key, c, lab in [((21, "avg"), "navy", "iter 21"),
                        ((21, "A"), "tab:blue", "half A"),
                        ((21, "B"), "tab:orange", "half B")]:
        if key not in sfsc:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = sfsc[key]["fsc"][1:] / np.maximum(sfsc[key]["ceiling"][1:], 1e-6)
        ax.plot(1.0 / res_A, np.clip(ratio, -0.5, 1.5), color=c, lw=2.0, label=lab)
    ax.axhline(1.0, color="grey", ls="--", lw=1, label="perfect symmetry")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("spatial frequency (1/$\\AA$)")
    ax.set_ylabel("symmetry FSC / ceiling")
    ax.set_title("B  Interpolation removed: the part that is\nreally about the specimen",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    cols = {"angle": "tab:green", "direction": "tab:purple",
            "phase-randomised (excess)": "tab:brown"}
    for k, v in nulls.items():
        if len(v) == 0:
            continue
        ax.hist(v, bins=24, density=True, histtype="step", lw=2.2, color=cols[k],
                label=f"{k} null (n={len(v)}), z = {zs[k]:.2f}")
    ax.axvline(obs, color="crimson", lw=2.4,
               label=f"observed 180$^\\circ$ about z = {obs:.3f}")
    ax.axvline(obs_excess, color="crimson", lw=2.0, ls="--",
               label=f"observed EXCESS over baseline = {obs_excess:.3f}")
    ax.set_xlabel("masked self-CC")
    ax.set_ylabel("density")
    ax.set_title(f"C  Three nulls, one map (r = {r_ref_px*px:.0f} $\\AA$ mask)", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.set_axis_off()
    lines = ["D  S3 + S4 + S5 summary", "",
             f"  mask r = {r_ref_px*px:.0f} A about the BOX centre", "",
             f"  observed self-CC, 180 deg about z: {obs:.3f}",
             f"  observed EXCESS over its own baseline: {obs_excess:+.3f}", "",
             "  significance against each null:"]
    for k, z in zs.items():
        v = nulls[k]
        lines.append(f"      {k:<18} mean {v.mean():+.3f} sd {v.std():.3f}  z = {z:+.2f}")
    lines += ["",
              "  S5  the axis was PREDICTED, not searched:",
              "      the point-set analysis finds rails with a",
              "      SINGLE-subunit 33.8 A repeat, so a 2-fold cannot",
              "      relate neighbours along a rail -- it must be",
              "      parallel to the rails, i.e. the box z axis.",
              "",
              f"      predicted (box z)   cc {s_pred.cc:+.3f}  "
              f"norm {s_pred.normalised:.3f}  z {s_pred.z:+.2f}",
              f"      free-search best    cc {s_free.cc:+.3f}  "
              f"norm {s_free.normalised:.3f}",
              f"      free best is {ang_to_z:.0f} deg from z",
              "",
              "      A predicted axis costs no multiple-comparison",
              "      penalty; a best-of-200 search does, and its",
              "      winner must beat the 200-direction null, not zero.",
              "",
              "  Ceiling = what a PERFECTLY symmetric map scores through",
              "  the same interpolator. For a coordinate-aligned 180 deg",
              "  rotation it is 1.0 (the rotation is an exact index map);",
              "  for an arbitrary axis it is well below 1, which is why",
              "  interpolated and exact scores must never be compared."]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace",
            fontsize=8.3, transform=ax.transAxes)

    fig.suptitle("C2 symmetry: resolution-resolved, tested against three nulls, on a "
                 "predicted axis", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p20 = os.path.join(args.out, "fig20_symmetry_resolved.png")
    fig.savefig(p20, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p20)

    # ------------------------------ report ----------------------------------- #
    def rows_json(s):
        return [{"radius_A": float(r.mask_radius_A), "cc": float(r.cc),
                 "cc_exact": float(r.cc_exact), "z": float(r.z),
                 "baseline_mean": float(r.baseline_mean),
                 "baseline_sd": float(r.baseline_sd)} for r in s["rows"]]

    report = {
        "dataset": ds.describe(), "order": args.order, "repeat_A": args.repeat_A,
        "axis": "box z (imposed, and predicted by the point-set analysis)",
        "com_offset_A": {str(k): v for k, v in off.items()},
        "S1_radius_sweep": {str(k): {"com": rows_json(v["com"]),
                                     "box": rows_json(v["box"])}
                            for k, v in sweeps.items()},
        "S1_centre_optimisation": {"radius_A": float(r_rep_px * px), "cc": best_cc,
                                   "gain": gain,
                                   "shift_A": float(np.linalg.norm(
                                       best_c - com[(21, "avg")]) * px)},
        "S2_gold_standard": gs,
        "S3_symmetry_fsc": {str(k): {"fsc": v["fsc"].tolist(),
                                     "ceiling": v["ceiling"].tolist()}
                            for k, v in sfsc.items()},
        "S3_resolution_A": res_A.tolist(),
        "S4_observed_cc": obs,
        "S4_observed_excess": float(obs_excess),
        "S4_nulls": {k: {"n": int(len(v)), "mean": float(v.mean()),
                         "sd": float(v.std()), "z": zs[k]} for k, v in nulls.items()},
        "S5_predicted_axis": {k: float(v) if isinstance(v, (int, float)) else v
                              for k, v in {"cc": s_pred.cc,
                                           "normalised": s_pred.normalised,
                                           "z": s_pred.z}.items()},
        "S5_free_search_best": {"cc": s_free.cc, "normalised": s_free.normalised,
                                "axis_zyx": [float(x) for x in d_best],
                                "angle_to_z_deg": ang_to_z},
        "caveats": [
            "iter 31 had C2 applied: positive control only, never evidence",
            "maps are dark-protein; every score here is taken protein-positive",
            "interpolated and exact scores are different quantities -- use the "
            "ceiling-normalised value to compare axes",
        ],
    }
    rp = os.path.join(args.out, "symmetry_study_results.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print("wrote", rp)


if __name__ == "__main__":
    main()
