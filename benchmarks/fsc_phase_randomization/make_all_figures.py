#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Run the whole FSC study against one dataset, into one figure directory.

Drives `run_fsc_study.py`, `paracrystal_power.py`, `publication_figures.py`,
`unmasked_fsc.py`, `mask_optimisation.py`, `radial_agreement.py` and `relion_fsc.py` so that a
given sampling (the data as refined, or a resampled grid from `resample.py`) is reproduced end to end with a single command.

Cost scales as box³, so the fine-grid run takes reduced `--repeats/--seeds`; whatever is
reduced is written into the directory's `RUN_SETTINGS.json` rather than left implicit.

Usage:
    python3 make_all_figures.py --maps <dir> --out <figdir> --label 1A \
        [--repeats 10] [--seeds 4] [--seed-repeats 5] [--pad-factors 1,1.25,1.5] \
        [--oracle <dump>] [--skip relion]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(script, args, log):
    cmd = [sys.executable, os.path.join(HERE, script)] + args
    print("::", " ".join(cmd), flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    log[script] = {"cmd": " ".join(cmd), "seconds": round(dt, 1),
                   "returncode": res.returncode,
                   "stdout_tail": res.stdout.strip().splitlines()[-3:],
                   "stderr_tail": [l for l in res.stderr.strip().splitlines()[-5:]
                                   if "RuntimeWarning" not in l and "warnings.warn" not in l]}
    print(f"   -> rc={res.returncode} in {dt:.0f}s", flush=True)
    if res.returncode != 0:
        print(res.stdout[-2000:], res.stderr[-2000:])
    return res.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="native")
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-repeats", type=int, default=20)
    ap.add_argument("--pad-factors", default="1,1.5,2")
    ap.add_argument("--spacing", type=float, default=33.0)
    ap.add_argument("--oracle", default=None)
    ap.add_argument("--work", default="relion_work",
                    help="scratch directory for relion_postprocess output")
    ap.add_argument("--mask-seeds", type=int, default=3)
    ap.add_argument("--n-annuli", type=int, default=6)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="skip: study para pub relion unmasked mask radial symmetry")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log, rc = {}, 0
    common = ["--maps", args.maps, "--out", args.out, "--label", args.label]

    if "study" not in args.skip:
        a = common + ["--repeats", str(args.repeats), "--seeds", str(args.seeds),
                      "--seed-repeats", str(args.seed_repeats),
                      "--pad-factors", args.pad_factors]
        if args.oracle:
            a += ["--oracle", args.oracle]
        rc |= run("run_fsc_study.py", a, log)
    if "para" not in args.skip:
        rc |= run("paracrystal_power.py", common + ["--spacing", str(args.spacing)], log)
    if "pub" not in args.skip:
        rc |= run("publication_figures.py", common + ["--repeats", str(args.repeats)], log)
    if "unmasked" not in args.skip:
        rc |= run("unmasked_fsc.py", common + ["--repeats", str(args.repeats)], log)
    if "mask" not in args.skip:
        rc |= run("mask_optimisation.py", common + ["--repeats", str(args.repeats),
                                                    "--seeds", str(args.mask_seeds)], log)
    if "radial" not in args.skip:
        rc |= run("radial_agreement.py", common + ["--repeats", str(args.repeats),
                                                   "--n-annuli", str(args.n_annuli)], log)
    if "symmetry" not in args.skip:
        rc |= run("symmetry_evaluation.py", common + ["--repeats", str(args.repeats)], log)
    if "relion" not in args.skip:
        rc |= run("relion_fsc.py", common + ["--repeats", str(args.repeats),
                                             "--work", args.work], log)

    settings = {"maps": os.path.abspath(args.maps), "label": args.label,
                "repeats": args.repeats, "seed_stability_seeds": args.seeds,
                "seed_stability_repeats": args.seed_repeats,
                "padding_factors": args.pad_factors, "spacing_A": args.spacing,
                "oracle": args.oracle, "skipped": args.skip, "steps": log,
                "note": "cost scales as box^3; any reduction vs the native run is recorded "
                        "here so it is never implicit"}
    with open(os.path.join(args.out, "RUN_SETTINGS.json"), "w") as fh:
        json.dump(settings, fh, indent=2)
    print(f"\nall figures -> {args.out}  (rc={rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
