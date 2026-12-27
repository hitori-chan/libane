# SPDX-License-Identifier: LGPL-2.1-or-later
"""anecc IN.onnx OUT.onnx: IN with what the Neural Engine does as programs for it."""

import argparse
import sys

import onnx
from google.protobuf.message import DecodeError

from . import cost, graph


def main() -> int:
    ap = argparse.ArgumentParser(prog="anecc", description=__doc__)
    ap.add_argument("src", metavar="IN.onnx")
    ap.add_argument("dst", metavar="OUT.onnx")
    ap.add_argument("-v", "--verbose", action="store_true", help="where each node goes, and why")
    ap.add_argument(
        "-a",
        "--all",
        action="store_true",
        help="all the engine can do, where the CPU is faster too",
    )
    a = ap.parse_args()
    wrong = (DecodeError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError)
    try:
        model, report = graph.convert(onnx.load(a.src), None if a.all else cost.faster)
    except (OSError, ValueError, *wrong) as e:
        print(f"anecc: {a.src}: {e}", file=sys.stderr)
        return 1
    onnx.save(model, a.dst)
    programs = {r["program"] for r in report if "program" in r}
    inside = sum("program" in r for r in report)
    if a.verbose:
        for r in report:
            print(f"{r['node']}: {r.get('program') or 'stays: ' + r['why']}")
    print(f"{inside} of {len(report)} nodes of the engine's kinds in {len(programs)} programs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
