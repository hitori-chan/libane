# SPDX-License-Identifier: LGPL-2.1-or-later
"""anecc: a compiler for the Apple Neural Engine of the M3 family (H15).

    model, report = anecc.convert(onnx.load("net.onnx"))
    onnx.save(model, "net-ane.onnx")

The converted model holds programs for the engine as EPContext nodes, which libane's ONNX Runtime
provider runs; what the engine does not do, or not faster, stays as it was. `python3 -m anecc` is
the command. anecc.engine writes a program from steps, without ONNX.
"""

from .engine import UnfitError
from .graph import convert

__all__ = ["UnfitError", "convert"]
