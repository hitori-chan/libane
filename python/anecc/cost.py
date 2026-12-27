# SPDX-License-Identifier: LGPL-2.1-or-later
"""Which programs go to the engine: those it runs in less time than ONNX Runtime's CPU, by
measurement.

A step's time is a constant and its work over a rate, by kind, on either side; a program adds the
call and the conversion of its inputs and outputs between float32 and float16. The coefficients
are fitted to an M3 Max: 31 steps, each timed alone through ONNX Runtime, the CPU with its default
threads. Four chains and three networks that the fit had not seen fall on the right side.

The engine's times hang on the memory's and the fabric's speed, which nothing raises for it: a
call is some 0.9 ms with the machine quiet, as fitted here, and 0.3 ms where something else holds
them up. A single convolution of 100 million multiplications would pay then: it stays here.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .engine import Conv, Elementwise, Pool

if TYPE_CHECKING:
    from .graph import Graph, Item

Shape = tuple[int, int, int]

# microseconds: a constant, and a thousand of work's (see work())
ENGINE = {
    "conv1": (21.0, 0.00101),
    "convk": (30.6, 0.00038),
    "depthwise": (12.9, 0.0147),
    "elementwise": (13.9, 0.105),
    "pool": (18.7, 0.0818),
}
CPU = {
    "conv1": (33.2, 0.00314),
    "convk": (54.8, 0.00412),
    "depthwise": (17.2, 0.00536),
    "elementwise": (10.0, 0.0143),
    "pool": (14.2, 0.0364),
}
CALL = (895.0, 0.987)  # a program's call, and a thousand of its inputs' and outputs' values


def kind(op: Conv | Elementwise | Pool) -> str:
    if isinstance(op, Conv):
        return "depthwise" if op.depthwise else "conv1" if op.k == 1 else "convk"
    return "pool" if isinstance(op, Pool) else "elementwise"


def work(op: Conv | Elementwise | Pool, srcs: list[Shape], dst: Shape) -> float:
    """Thousands of multiplications for a convolution, else of values read."""
    return (op.macs(dst) if isinstance(op, Conv) else sum(map(math.prod, srcs))) / 1e3


def times(g: Graph, items: list[Item]) -> tuple[float, float]:
    """The microseconds of a program of ITEMS on the engine, and of its nodes on the CPU."""
    made, nodes = {x.dst for x in items}, {j for x in items for j in x.nodes}
    ends = {s for x in items for s in x.srcs} - made
    ends |= {y for y in made if y in g.results or set(g.readers.get(y, [])) - nodes}
    here = CALL[0] + CALL[1] * sum(math.prod(g.shape(x)) for x in ends) / 1e3
    there = 0.0
    for x in items:
        if x.op is None:
            continue
        w = work(x.op, [g.shape(s) for s in x.srcs], g.shape(x.dst))
        here += ENGINE[kind(x.op)][0] + ENGINE[kind(x.op)][1] * w
        there += CPU[kind(x.op)][0] + CPU[kind(x.op)][1] * w
    return here, there


def faster(g: Graph, items: list[Item]) -> str | None:
    """Why ITEMS stay on the CPU, or None: convert()'s rule."""
    here, there = times(g, items)
    return None if here < there else f"the CPU is faster ({there:.0f} us to {here:.0f})"
