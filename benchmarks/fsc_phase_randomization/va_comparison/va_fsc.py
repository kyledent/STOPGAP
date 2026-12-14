#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Half-map FSC exactly as EMDB Validation Analysis computes it, for comparison work.

Calls VA's own, unmodified ``ValidationAnalysis.new_fsc`` (va 0.0.1.dev135, EMBL-EBI,
Apache-2.0) on a bare instance, so neither the ``va`` CLI nor its unshipped PATHS.py is
needed. Then it runs VA's ``FSCChecks`` and ``fsc_assessment`` on the result, as VA does.

VA is not vendored here. Point ``--va-src`` at an unpacked sdist (the directory that holds
the ``va/`` package)::

    pip download --no-deps --no-binary :all: va==0.0.1.dev135   # sdist sha256 c0d128ef…29bf4
    tar -xzf va-0.0.1.dev135.tar.gz

VA needs biopython, opencv and ``distutils`` (Python <= 3.11, or setuptools < 70 on 3.12).

Usage:
    python3 va_fsc.py --va-src <dir> --half1 a.mrc --half2 b.mrc --out va.json [--asym 1]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import contextlib


def run_va(va_src, half1, half2, asym=1.0):
    sys.path.insert(0, va_src)
    import mrcfile
    import va
    from va.validationanalysis import ValidationAnalysis
    from va.utils.Checker import fsc_assessment

    va_version = getattr(va, "__version__", "unknown")
    with tempfile.TemporaryDirectory() as work:
        obj = ValidationAnalysis.__new__(ValidationAnalysis)   # skip VA's heavy constructor
        obj.workdir = work + "/"
        obj.check_dir = work
        obj.mapname = "map"
        obj.resolution = None
        odd = mrcfile.open(half1, permissive=True)
        even = mrcfile.open(half2, permissive=True)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            obj.new_fsc(odd, even, asym=asym, label="")
        out_json = os.path.join(work, "map_fsc.json")
        if not os.path.exists(out_json):
            raise SystemExit("VA wrote no FSC JSON; its log:\n" + log.getvalue())
        with open(out_json) as fh:
            data = json.load(fh)["fsc"]
        if "err" in data:
            raise SystemExit(f"VA reported an error: {data['err']}")
        with open(os.path.join(work, "check_fsc.json")) as fh:
            checks = json.load(fh)
    return {
        "va_version": va_version,
        "curves": data["curves"],
        "intersections": data["intersections"],
        "checks": checks,
        "assessment": fsc_assessment(checks),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--va-src", required=True, help="unpacked VA sdist (holds va/)")
    ap.add_argument("--half1", required=True)
    ap.add_argument("--half2", required=True)
    ap.add_argument("--asym", type=float, default=1.0)
    ap.add_argument("--out", required=True, help="JSON output")
    a = ap.parse_args()
    res = run_va(os.path.abspath(a.va_src), a.half1, a.half2, a.asym)
    res["inputs"] = {"half1": os.path.basename(a.half1), "half2": os.path.basename(a.half2),
                     "asym": a.asym}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    x = res["intersections"]["0.143"]["x"]
    print(f"VA {res['va_version']}: 0.143 at {'none' if x is None else f'{1/x:.2f} Å'}; "
          f"{res['assessment']['FSC_issue']['message']}")


if __name__ == "__main__":
    main()
