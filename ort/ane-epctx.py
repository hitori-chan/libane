#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""ane-epctx DIR [OUT] [--embed] [--float16]: an ONNX model that runs anehwx's program on the
Neural Engine through ONNX Runtime's ane provider (libonnxruntime_ane.so).

DIR holds model.hwx and its model.json. OUT (default DIR/model_ctx.onnx) gets one EPContext node
(com.microsoft) with source "ane": its inputs and outputs are model.json's, with their shapes,
typed float32 (float16 with --float16, or where model.json says float16). The program is named by
its path relative to OUT's directory, which must hold it (embed_mode 0), or with --embed its bytes
are in the node (embed_mode 1). Entries of model.json with an "index" give the node's
ane_src_index and ane_dst_index attributes; then every entry needs one.
"""

import argparse
import json
import os
import sys

import onnx
from onnx import TensorProto, helper

META_FORMAT = "ane-meta-1"
# an IR version that every ONNX Runtime the provider runs on reads (onnx's default may be newer)
IR_VERSION = 10


def value(spec: dict, half: bool) -> onnx.ValueInfoProto:
    # the engine's buffer is float16 whatever model.json's dtype, CoreML's interface, says
    t = TensorProto.FLOAT16 if half or spec.get("dtype") == "float16" else TensorProto.FLOAT
    return helper.make_tensor_value_info(spec["name"], t, [int(d) for d in spec["shape"]])


def indices(specs: list[dict], kind: str) -> list[int] | None:
    have = ["index" in s for s in specs]
    if not any(have):
        return None
    if not all(have):
        sys.exit(f"ane-epctx: some {kind} of model.json have an index and some do not")
    return [int(s["index"]) for s in specs]


def context(hwx: str, out: str, embed: bool) -> bytes | str:
    """ep_cache_context: the program's bytes, or its path relative to OUT's directory."""
    if embed:
        with open(hwx, "rb") as f:
            return f.read()
    rel = os.path.relpath(os.path.abspath(hwx), os.path.dirname(os.path.abspath(out)))
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        sys.exit("ane-epctx: OUT's directory must hold model.hwx (or use --embed)")
    return rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--embed", action="store_true", help="the program's bytes in the node")
    ap.add_argument("--float16", action="store_true", help="float16 inputs and outputs")
    a = ap.parse_args()
    with open(os.path.join(a.dir, "model.json")) as f:
        meta = json.load(f)
    if meta.get("format", META_FORMAT) != META_FORMAT:
        sys.exit(f"ane-epctx: metadata format {meta['format']!r}, not {META_FORMAT}")
    out = a.out or os.path.join(a.dir, "model_ctx.onnx")
    attrs = {
        "main_context": 1,
        "embed_mode": int(a.embed),
        "ep_cache_context": context(os.path.join(a.dir, "model.hwx"), out, a.embed),
        "source": "ane",
        "partition_name": "ane_0",
    }
    for kind, key in (("inputs", "ane_src_index"), ("outputs", "ane_dst_index")):
        x = indices(meta[kind], kind)
        if x is not None:
            attrs[key] = x
    node = helper.make_node(
        "EPContext",
        [s["name"] for s in meta["inputs"]],
        [s["name"] for s in meta["outputs"]],
        name="ane_0",
        domain="com.microsoft",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "ane",
        [value(s, a.float16) for s in meta["inputs"]],
        [value(s, a.float16) for s in meta["outputs"]],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        producer_name="ane-epctx",
    )
    model.ir_version = IR_VERSION
    onnx.save(model, out)
    print(out)


if __name__ == "__main__":
    main()
