#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Copy every figure-producing script next to the figures, with a manifest.

Figures usually live with the write-up they illustrate, which is often outside this repo, so a
reader of the write-up cannot see how a figure was made. This mirrors the producing scripts into
``<figures>/code/`` and writes ``MANIFEST.md`` mapping every figure to its script and the exact
command.

Point it at the figure directory with ``--figures`` (repeatable) or ``$FSC_FIGURES_DIR``.

Run it after adding or regenerating a figure:

    python3 tools/sync_figure_code.py                 # default figures dir
    python3 tools/sync_figure_code.py --check         # CI-style: fail if stale

``--check`` reports figures with no registered script and scripts whose copy has drifted —
the failure mode a manual copy hits silently.
"""
import argparse
import filecmp
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.environ.get("FSC_FIGURES_DIR", "figures")

STUDY = "benchmarks/fsc_phase_randomization/run_fsc_study.py"
PARA = "benchmarks/fsc_phase_randomization/paracrystal_power.py"
STUDY_CMD = ("python3 run_fsc_study.py --maps <maps> --out <fig> "
             "--oracle <oracle-dump> --repeats 40")
PARA_CMD = "python3 paracrystal_power.py --maps <maps> --out <fig> --spacing 33"
PUB = "benchmarks/fsc_phase_randomization/publication_figures.py"
PUB_CMD = "python3 publication_figures.py --maps <maps> --out <fig> --repeats 40"
REL = "benchmarks/fsc_phase_randomization/relion_fsc.py"
REL_CMD = "python3 relion_fsc.py --maps <maps> --out <fig> --work <scratch>"
UNM = "benchmarks/fsc_phase_randomization/unmasked_fsc.py"
UNM_CMD = "python3 unmasked_fsc.py --maps <maps> --out <fig> --repeats 20"
MSK = "benchmarks/fsc_phase_randomization/mask_optimisation.py"
MSK_CMD = "python3 mask_optimisation.py --maps <maps> --out <fig> --repeats 20 --seeds 3"
RAD = "benchmarks/fsc_phase_randomization/radial_agreement.py"
RAD_CMD = "python3 radial_agreement.py --maps <maps> --out <fig> --repeats 10 --n-annuli 6"
FALLOFF = "benchmarks/fsc_phase_randomization/symmetry_falloff.py"
FALLOFF_CMD = "python3 symmetry_falloff.py --maps <maps> --out <fig>"
STUDY2 = "benchmarks/fsc_phase_randomization/symmetry_study.py"
STUDY2_CMD = "python3 symmetry_study.py --maps <maps> --out <fig> --order 2 --repeat-A 33.8"
SYM = "benchmarks/fsc_phase_randomization/symmetry_evaluation.py"
SYM_CMD = "python3 symmetry_evaluation.py --maps <maps> --out <fig> --repeats 20"
# fig18 comes from a tool in the poser repo, not this one
POSER = "(external) poser/poser/symmetry_axis_search.py"
POSER_CMD = "python3 -m poser.symmetry_axis_search --i <map> --out <fig> --json <json>"
ALL = "benchmarks/fsc_phase_randomization/make_all_figures.py"
ALL_CMD = "python3 make_all_figures.py --maps <maps> --out <fig> --label <label>"

VA = "benchmarks/fsc_phase_randomization/va_comparison/va_mask_study.py"
VA_CMD = ("python3 va_mask_study.py --va-src <va sdist> --js-root <emdb-predep-web> "
          "--set <name>=<half1>,<half2> [--set ...] --out <fig> --work <scratch>")

RPP = "benchmarks/fsc_phase_randomization/relion_postprocess_study.py"
RPP_CMD = ("python3 relion_postprocess_study.py --set <name>=<half1>,<half2> [--set ...] "
           "--out <fig> --work <scratch> [--va-json <va_mask_study.json>]")

FAUD = "benchmarks/fsc_phase_randomization/stopgap_filter_audit.py"
FAUD_CMD = "python3 stopgap_filter_audit.py --set <name>=<half1>,<half2> [--set ...] --out <fig>"

LEAK = "benchmarks/fsc_phase_randomization/va_comparison/mask_leakage_audit.py"
LEAK_CMD = ("python3 mask_leakage_audit.py --set <name>=<half1>,<half2> [--set ...] --out <fig> "
            "--draws 200 --study-json <fig>/va_mask_study.json")

# figure-name prefix -> (script, command): for outputs named per input set
FIGURE_PATTERNS = [
    ("relion_postprocess_", RPP, RPP_CMD),
    ("stopgap_filter_", FAUD, FAUD_CMD),
    ("va_vs_ours_", VA, VA_CMD),
    ("mask_series_", VA, VA_CMD),
    ("mask_leakage_", LEAK, LEAK_CMD),
]

# figure -> (script, command that produces it)
FIGURE_CODE = {
    "va_mask_study.json": (VA, VA_CMD),
    "MASK_LEAKAGE_TABLES.md": (LEAK, LEAK_CMD),
    "fig01_maps_and_mask.png": (STUDY, STUDY_CMD),
    "fig02_stock_vs_patched.png": (STUDY, STUDY_CMD),
    "fig03_cutoff_sweep.png": (STUDY, STUDY_CMD),
    "fig03b_resolution_vs_cutoff.png": (STUDY, STUDY_CMD),
    "fig04_mask_study.png": (STUDY, STUDY_CMD),
    "fig05a_padding.png": (STUDY, STUDY_CMD),
    "fig05b_padding.png": (STUDY, STUDY_CMD),
    "fig06_oracle_vs_python.png": (STUDY, STUDY_CMD),
    "fig07_seed_stability.png": (STUDY, STUDY_CMD),
    "fig08_power_spectra.png": (PARA, PARA_CMD),
    "fig09_lattice_evidence.png": (PARA, PARA_CMD),
    "fig10_recipe.png": (PUB, PUB_CMD),
    "fig11_fsc_publication.png": (PUB, PUB_CMD),
    "fig11_fsc_publication.pdf": (PUB, PUB_CMD),
    "fig11_fsc_publication.svg": (PUB, PUB_CMD),
    "fig11b_fsc_publication_bare.png": (PUB, PUB_CMD),
    "fig11b_fsc_publication_bare.pdf": (PUB, PUB_CMD),
    "fig11b_fsc_publication_bare.svg": (PUB, PUB_CMD),
    "fig12_fsc_with_randomisation.png": (PUB, PUB_CMD),
    "fig12_fsc_with_randomisation.pdf": (PUB, PUB_CMD),
    "fig12_fsc_with_randomisation.svg": (PUB, PUB_CMD),
    "fig12b_fsc_with_randomisation_bare.png": (PUB, PUB_CMD),
    "fig12b_fsc_with_randomisation_bare.pdf": (PUB, PUB_CMD),
    "fig12b_fsc_with_randomisation_bare.svg": (PUB, PUB_CMD),
    "fig13_relion_vs_stopgap.png": (REL, REL_CMD),
    "fig14_unmasked_fsc.png": (UNM, UNM_CMD),
    "unmasked_results.json": (UNM, UNM_CMD),
    "fig15_mask_optimisation.png": (MSK, MSK_CMD),
    "mask_optimisation_results.json": (MSK, MSK_CMD),
    "fig16_radial_agreement.png": (RAD, RAD_CMD),
    "radial_agreement_results.json": (RAD, RAD_CMD),
    "fig17_symmetry_evaluation.png": (SYM, SYM_CMD),
    "symmetry_results.json": (SYM, SYM_CMD),
    "fig18_symmetry_axis_search.png": (POSER, POSER_CMD),
    "symmetry_axis_search_results.json": (POSER, POSER_CMD),
    "fig19_symmetry_masking.png": (STUDY2, STUDY2_CMD),
    "fig21_symmetry_falloff.png": (FALLOFF, FALLOFF_CMD),
    "symmetry_falloff_results.json": (FALLOFF, FALLOFF_CMD),
    "fig20_symmetry_resolved.png": (STUDY2, STUDY2_CMD),
    "symmetry_study_results.json": (STUDY2, STUDY2_CMD),
    "publication_results.json": (PUB, PUB_CMD),
    "relion_results.json": (REL, REL_CMD),
    "RUN_SETTINGS.json": (ALL, ALL_CMD),
    "results.json": (STUDY, STUDY_CMD),
    "paracrystal_results.json": (PARA, PARA_CMD),
}

# supporting files copied alongside (imported by the scripts, or inputs to them)
SUPPORT = [
    "benchmarks/fsc_phase_randomization/fsc_core.py",
    "benchmarks/fsc_phase_randomization/study_config.py",
    "benchmarks/fsc_phase_randomization/symmetry_score.py",
    "benchmarks/fsc_phase_randomization/symmetry_study.py",
    "benchmarks/fsc_phase_randomization/resample.py",
    "benchmarks/fsc_phase_randomization/make_all_figures.py",
    "benchmarks/fsc_phase_randomization/oracle/fsc_oracle.sgcmds",
    "parity/oracle_console.sh",
    "benchmarks/fsc_phase_randomization/relion_fsc.py",
    "benchmarks/fsc_phase_randomization/va_comparison/va_fsc.py",
    "benchmarks/fsc_phase_randomization/va_comparison/ours_fsc.mjs",
    "benchmarks/fsc_phase_randomization/va_comparison/mask_search.mjs",
    "benchmarks/fsc_phase_randomization/va_comparison/verify_randomisation.mjs",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figures", default=[FIGURES], nargs="+",
                    help="one or more figure directories (each gets its own code/ + MANIFEST)")
    ap.add_argument("--check", action="store_true",
                    help="report drift instead of copying; non-zero exit if stale")
    args = ap.parse_args()
    dirs = args.figures if isinstance(args.figures, list) else [args.figures]
    rc = 0
    for d in dirs:
        rc |= sync_one(d, args.check)
    sys.exit(rc)


def sync_one(figures, check):
    code_dir = os.path.join(figures, "code")
    stale = []

    scripts = sorted({s for s, _ in FIGURE_CODE.values() if not s.startswith("(external)")}
                     | set(SUPPORT))
    for rel in scripts:
        src = os.path.join(REPO, rel)
        dst = os.path.join(code_dir, os.path.basename(rel))
        if not os.path.exists(src):
            stale.append(f"missing source: {rel}")
            continue
        if check:
            if not os.path.exists(dst) or not filecmp.cmp(src, dst, shallow=False):
                stale.append(f"drifted copy: {rel}")
        else:
            os.makedirs(code_dir, exist_ok=True)
            shutil.copy2(src, dst)

    present = {f for f in os.listdir(figures)
               if f.endswith((".png", ".json", ".pdf", ".svg"))} if os.path.isdir(figures) else set()
    patterned = {f for f in present if any(f.startswith(pre) for pre, _, _ in FIGURE_PATTERNS)}
    for f in sorted(present - set(FIGURE_CODE) - patterned):
        stale.append(f"figure with no registered producer: {f}")

    if not check:
        lines = ["# Figure manifest — STOPGAP phase-randomised FSC study", "",
                 "Every figure here is produced by a committed script in the STOPGAP-python",
                 "repo (`benchmarks/fsc_phase_randomization/`); the copies in [`code/`](code/)",
                 "are mirrored by `tools/sync_figure_code.py` (run `--check` to detect drift).",
                 "Run the commands from `benchmarks/fsc_phase_randomization/`.", "",
                 "See [`../FINDINGS.md`](../FINDINGS.md) for the write-up.", "",
                 "| output | produced by | command |", "|---|---|---|"]
        for fig in sorted(FIGURE_CODE):
            script, cmd = FIGURE_CODE[fig]
            lines.append(f"| `{fig}` | `{script}` | `{cmd}` |")
        for pre, script, cmd in FIGURE_PATTERNS:
            lines.append(f"| `{pre}<set>.png` | `{script}` | `{cmd}` |")
        lines += ["", "## Supporting files mirrored into `code/`", ""]
        for rel in SUPPORT:
            lines.append(f"- `{rel}`")
        lines += ["", "## Inputs", "",
                  "- Half-maps: `../extracted/4_FSC/ref_{A,B}_{21,31}.mrc` — 32³ @ 7.16 Å/px",
                  "- MATLAB oracle: MCR R2020b + `STOPGAP/exec/lib/sg_toolbox` console,",
                  "  driven by `oracle_console.sh` with `fsc_oracle.sgcmds`",
                  "- VA comparison (`va_comparison/`): half-map sets under `../extracted/`; EMDB VA",
                  "  0.0.1.dev135 sdist and an emdb-predep-web checkout, both outside the repo", ""]
        with open(os.path.join(figures, "MANIFEST.md"), "w") as fh:
            fh.write("\n".join(lines))

    if stale:
        print(f"STALE ({figures}):")
        for s in stale:
            print("  -", s)
        return 1 if check else 0
    print(f"{figures}: " + ("figure code in sync" if check
                            else f"mirrored {len(scripts)} scripts -> {code_dir}"))
    return 0


if __name__ == "__main__":
    main()
