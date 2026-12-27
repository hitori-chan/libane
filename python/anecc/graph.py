# SPDX-License-Identifier: LGPL-2.1-or-later
"""An ONNX model's steps for the engine: found, grouped into programs, put back as EPContext nodes.

A step is one or a few nodes that one descriptor does: a Conv with the BatchNormalization, Relu or
Clip that alone reads it, an elementwise node, a pool. A Concat of channels is no step: its parts
are written where the whole lies. Steps that follow one another with no other node between them
make one program, whose inner tensors never leave the engine's buffers; every other node stays as
it is, for ONNX Runtime's other providers.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from . import cost, engine, hwx
from .engine import Conv, Elementwise, Pool, Tensor, UnfitError

DOMAIN = "com.microsoft"
IR_VERSION = 10  # every ONNX Runtime the provider runs on reads it
HALF_MAX = 65504.0
MAX_BUFFERS = 40  # a program's inputs and outputs; the driver takes 64 in all
MAX_WEIGHTS = engine.MAX_BYTES - (2 << 20)  # a program's, with room for its steps and padding

Shape = tuple[int, int, int]


@dataclasses.dataclass
class Item:
    """A step of the graph: the NODES it stands for, the values it reads and the one it makes.
    OP None is a Concat."""

    nodes: list[int]
    op: Conv | Elementwise | Pool | None
    srcs: list[str]
    dst: str


def tidy(model: onnx.ModelProto) -> onnx.ModelProto:
    """MODEL for one item a batch: an input's open first size is 1, a weight that could be given as
    an input is no input any more, and a node that only passes its input on is gone."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    g = out.graph
    weights = {t.name for t in g.initializer}
    inputs = [v for v in g.input if v.name not in weights]
    del g.input[:]
    g.input.extend(inputs)
    out.ir_version = max(out.ir_version, 4)  # the first without that rule
    opened = False
    for v in g.input:
        dims = v.type.tensor_type.shape.dim
        if dims and not dims[0].HasField("dim_value"):
            dims[0].dim_value = 1
            opened = True
    results = {o.name for o in g.output}
    same: dict[str, str] = {}
    nodes = []
    for n in g.node:
        for i, x in enumerate(n.input):
            n.input[i] = same.get(x, x)
        # Dropout's third input, a constant here or not, may ask for training
        idle = n.op_type == "Identity" or (n.op_type == "Dropout" and len(n.input) < 3)
        alone = not any(n.output[1:]) and n.output[0] not in results
        if idle and alone and n.domain in ("", "ai.onnx"):
            same[n.output[0]] = n.input[0]
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    if opened:  # the shapes noted for an open batch say nothing now
        del g.value_info[:]
    return out


class Graph:
    """A model's nodes and what is known of its values."""

    def __init__(self, model: onnx.ModelProto):
        self.model = onnx.shape_inference.infer_shapes(model, data_prop=True)
        g = self.graph = self.model.graph
        if any(
            a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for n in g.node
            for a in n.attribute
        ):
            raise ValueError("a node holds a graph of its own (If, Loop, Scan)")
        self.nodes = list(g.node)
        self.weights = {t.name: t for t in g.initializer}
        for n in self.nodes:
            if n.op_type == "Constant" and n.attribute[0].name == "value":
                self.weights[n.output[0]] = n.attribute[0].t
        self.results = {o.name for o in g.output}
        self.types = {v.name: v.type.tensor_type for v in (*g.input, *g.value_info, *g.output)}
        self.readers: dict[str, list[int]] = {}
        for i, n in enumerate(self.nodes):
            for x in n.input:
                self.readers.setdefault(x, []).append(i)

    def shape(self, name: str) -> Shape:
        """(C, H, W) of a float32 value of one batch."""
        t = self.types.get(name)
        dims = [d.dim_value for d in t.shape.dim] if t is not None else []
        if t is None or t.elem_type != TensorProto.FLOAT:
            raise UnfitError("a value that is not float32 of a known shape")
        if len(dims) != 4 or dims[0] != 1 or min(dims) < 1:
            raise UnfitError(f"a value of shape {dims}")
        return dims[1], dims[2], dims[3]

    def constant(self, name: str) -> np.ndarray:
        if name not in self.weights:
            raise UnfitError("a weight that is not in the model")
        return numpy_helper.to_array(self.weights[name])

    def alone(self, i: int, kinds: Iterable[str]) -> int | None:
        """The one node of KINDS that alone reads node I's one result."""
        y = self.nodes[i].output[0]
        to = self.readers.get(y, [])
        if y in self.results or len(to) != 1 or self.nodes[to[0]].op_type not in kinds:
            return None
        return to[0] if self.nodes[to[0]].input[0] == y else None


def attributes(n: onnx.NodeProto) -> dict:
    return {a.name: helper.get_attribute_value(a) for a in n.attribute}


def pads(at: dict, size: tuple[int, int], k: list[int], s: list[int]) -> list[int]:
    """Above, left, below, right."""
    auto = at.get("auto_pad", b"NOTSET").decode()
    if auto == "NOTSET":
        return list(at.get("pads", [0, 0, 0, 0]))
    if auto == "VALID":
        return [0, 0, 0, 0]
    all_ = [max(0, (-(-n // t) - 1) * t + w - n) for n, w, t in zip(size, k, s, strict=True)]
    less, more = [p // 2 for p in all_], [p - p // 2 for p in all_]
    return less + more if auto == "SAME_UPPER" else more + less


def half(a: np.ndarray) -> np.ndarray:
    if not np.isfinite(a).all() or np.abs(a).max(initial=0) > HALF_MAX:
        raise UnfitError("a weight past float16")
    return a.astype(np.float16)


def limits(g: Graph, n: onnx.NodeProto) -> tuple[float, float]:
    """A Relu's or a Clip's."""
    if n.op_type == "Relu":
        return 0.0, float("inf")
    at = attributes(n)
    out = []
    for i, (name, default) in enumerate((("min", -float("inf")), ("max", float("inf"))), 1):
        given = len(n.input) > i and n.input[i]
        out.append(float(g.constant(n.input[i])) if given else float(at.get(name, default)))
    return out[0], out[1]


def find_conv(g: Graph, i: int) -> list[Item]:
    n = g.nodes[i]
    at = attributes(n)
    c, h, w = g.shape(n.input[0])
    weight = g.constant(n.input[1]).astype(np.float64)
    if weight.ndim != 4:
        raise UnfitError("weights not of four axes")
    outs, _, kh, kw = weight.shape
    group, stride = at.get("group", 1), list(at.get("strides", [1, 1]))
    depthwise = group > 1 and group == c == outs
    if group > 1 and not depthwise:
        raise UnfitError("groups")
    if set(at.get("dilations", [1, 1])) != {1} or stride[0] != stride[1] or stride[0] > 2:
        raise UnfitError(f"strides {stride}, dilations {at.get('dilations')}")
    if kh != kw or kh % 2 == 0 or kh > 7:
        raise UnfitError(f"a {kh}x{kw} kernel")
    pad = pads(at, (h, w), [kh, kw], stride)
    if min(pad) < 0 or max(pad) > (kh - 1) // 2:
        raise UnfitError(f"pads {pad}")
    bias = None
    if len(n.input) > 2 and n.input[2]:
        bias = g.constant(n.input[2]).astype(np.float64)
    nodes, last = [i], i
    j = g.alone(last, ("BatchNormalization",))
    if j is not None and not any(g.nodes[j].output[1:]):  # more outputs: it is training
        scale, shift, mean, var = (g.constant(x).astype(np.float64) for x in g.nodes[j].input[1:5])
        scale = scale / np.sqrt(var + attributes(g.nodes[j]).get("epsilon", 1e-5))
        weight = weight * scale[:, None, None, None]
        bias = shift - mean * scale + (0 if bias is None else bias * scale)
        nodes.append(last := j)
    j, clamp = g.alone(last, ("Relu", "Clip")), None
    if j is not None:
        clamp = limits(g, g.nodes[j])
        if clamp[0] != 0:
            clamp = None
        else:
            nodes.append(last := j)
    op = Conv(
        half(weight),
        None if bias is None else half(bias),
        stride[0],
        (pad[0], pad[1]),
        clamp is not None,
        depthwise,
    )
    y = g.nodes[last].output[0]
    if clamp is None or clamp[1] == float("inf"):
        return [Item(nodes, op, [n.input[0]], y)]
    # the convolutions' own activation has no upper limit: a step more
    return [
        Item(nodes, op, [n.input[0]], g.nodes[nodes[-2]].output[0]),
        Item(nodes, Elementwise(clamp=(0.0, clamp[1])), [g.nodes[nodes[-2]].output[0]], y),
    ]


def find_elementwise(g: Graph, i: int) -> list[Item]:
    n = g.nodes[i]
    op = {
        "Add": Elementwise(engine.ADD),
        "Sub": Elementwise(engine.ADD, negate=True),
        "Mul": Elementwise(engine.MUL),
        "Max": Elementwise(engine.MAX),
        "Min": Elementwise(engine.MIN),
    }[n.op_type]
    if len(n.input) != 2:
        raise UnfitError(f"{len(n.input)} inputs")
    if g.shape(n.input[0]) != g.shape(n.input[1]):
        raise UnfitError("sources of two shapes")
    nodes = [i]
    j = g.alone(i, ("Relu", "Clip"))
    if j is not None:
        op.clamp = limits(g, g.nodes[j])
        nodes.append(j)
    return [Item(nodes, op, list(n.input), g.nodes[nodes[-1]].output[0])]


def find_clamp(g: Graph, i: int) -> list[Item]:
    n = g.nodes[i]
    return [Item([i], Elementwise(clamp=limits(g, n)), [n.input[0]], n.output[0])]


def mean(c: int, h: int, w: int) -> Conv | Pool:
    """The average of each channel. The engine's pools end at windows of 5; a depthwise convolution
    of equal weights goes to 7."""
    if h == w and h % 2 and h <= 7:
        return Conv(np.full((c, 1, h, h), 1 / (h * w), np.float16), depthwise=True)
    return Pool(engine.POOL_AVG, (h, w), (1, 1))


def find_pool(g: Graph, i: int) -> list[Item]:
    n = g.nodes[i]
    at = attributes(n)
    c, h, w = g.shape(n.input[0])
    if n.op_type == "GlobalAveragePool":
        op = mean(c, h, w)
    else:
        k, s = list(at["kernel_shape"]), list(at.get("strides", [1, 1]))
        if len(n.output) > 1 or set(at.get("dilations", [1, 1])) != {1}:
            raise UnfitError("a pool with indices or a dilation")
        if at.get("ceil_mode", 0):
            raise UnfitError("a pool's size rounded up")
        pad = pads(at, (h, w), k, s)
        # where the window fits once its stride says nothing
        out = g.shape(n.output[0])[1:]
        s = [1 if o == 1 else t for o, t in zip(out, s, strict=True)]
        kind = engine.POOL_MAX if n.op_type == "MaxPool" else engine.POOL_AVG
        op = Pool(kind, (k[0], k[1]), (s[0], s[1]), (pad[0], pad[1]))
        op.count_pad = bool(at.get("count_include_pad", 0)) or not any(pad)
        if kind == engine.POOL_AVG and (k, pad, out) == ([h, w], [0] * 4, (1, 1)):
            op = mean(c, h, w)
    return [Item([i], op, [n.input[0]], n.output[0])]


def find_concat(g: Graph, i: int) -> list[Item]:
    n = g.nodes[i]
    if attributes(n).get("axis", 1) not in (1, -3):
        raise UnfitError("a Concat of another axis than the channels'")
    for x in n.input:
        g.shape(x)
    return [Item([i], None, list(n.input), n.output[0])]


FIND: dict[str, Callable[[Graph, int], list[Item]]] = {
    "Conv": find_conv,
    **dict.fromkeys(("Add", "Sub", "Mul", "Max", "Min"), find_elementwise),
    **dict.fromkeys(("Relu", "Clip"), find_clamp),
    **dict.fromkeys(("MaxPool", "AveragePool", "GlobalAveragePool"), find_pool),
    "Concat": find_concat,
}


def find(g: Graph) -> tuple[list[Item], dict[int, str]]:
    """The steps the engine can do, in the graph's order, and why each other node of a kind it
    does cannot be one."""
    items, why, taken = [], {}, set()
    for i, n in enumerate(g.nodes):
        if i in taken or n.op_type not in FIND or n.domain not in ("", "ai.onnx"):
            continue
        try:
            got = FIND[n.op_type](g, i)
            for x in got:
                g.shape(x.dst)
                if x.op is not None:
                    srcs = [Tensor(*g.shape(s)) for s in x.srcs]
                    engine.plan(engine.Step(x.op, srcs, Tensor(*g.shape(x.dst))))
        except UnfitError as e:
            why[i] = str(e)
            continue
        items += got
        taken.update(j for x in got for j in x.nodes)
    return items, why


def group(g: Graph, items: list[Item]) -> list[list[Item]]:
    """The programs: steps joined by a value that one makes and another reads, where no other node
    stands on any way from one of a program's steps to another."""
    inside = {j for x in items for j in x.nodes}
    # how often the way to a value goes over between the engine and the rest: two steps of one
    # level have no other node between them
    level: dict[str, tuple[int, bool]] = {}
    at = []
    for i, n in enumerate(g.nodes):
        mine = i in inside
        known = [level[x] for x in n.input if x in level and x not in g.weights]
        depth = max((d + (mine != theirs) for d, theirs in known), default=0)
        level.update(dict.fromkeys(n.output, (depth, mine)))
        at.append(depth)
    parent = list(range(len(items)))

    def root(k: int) -> int:
        while parent[k] != k:
            k = parent[k]
        return k

    maker = {x.dst: k for k, x in enumerate(items)}
    for k, x in enumerate(items):
        for s in x.srcs:
            if s in maker and at[items[maker[s]].nodes[-1]] == at[x.nodes[-1]]:
                parent[root(k)] = root(maker[s])
    groups: dict[int, list[Item]] = {}
    for k, x in enumerate(items):
        groups.setdefault(root(k), []).append(x)
    return [part for some in groups.values() for part in cut(some)]


def cut(items: list[Item]) -> list[list[Item]]:
    """A program whose weights are more than the driver takes at once, as several in a row."""
    out: list[list[Item]] = [[]]
    held = 0
    for x in items:
        size = 2 * x.op.weight.size if isinstance(x.op, Conv) else 0
        if out[-1] and held + size > MAX_WEIGHTS:
            out.append([])
            held = 0
        out[-1].append(x)
        held += size
    return out


@dataclasses.dataclass
class Place:
    """Where a value lies: its first channel in another value, or a buffer and an offset."""

    whole: str | None = None
    channel: int = 0
    bar: int = 0
    offset: int = 0


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Two places (first step, last step, start, end) that share a step and a byte."""
    return a[0] <= b[1] and b[0] <= a[1] and a[2] < b[3] and b[2] < a[3]


class Program:
    """The steps of one program, their values placed in its buffers. A copy's value has a NUL in
    its name, which no name of the model holds."""

    def __init__(self, g: Graph, items: list[Item], *, l2: bool = True):
        self.g = g
        self.made = {x.dst for x in items}
        self.at: dict[str, Place] = {}
        read = [s for x in items for s in x.srcs]
        self.inputs = list(dict.fromkeys(s for s in read if s not in self.made))
        inner = {j for x in items for j in x.nodes}
        self.outputs = [
            x.dst
            for x in items
            if x.dst in g.results or any(r not in inner for r in g.readers.get(x.dst, []))
        ]
        # a whole that is another's part comes before it in the graph: placed after it here
        joined = {x.dst: self.join(x) for x in reversed(items) if x.op is None}
        self.steps: list[tuple[Conv | Elementwise | Pool, list[str], str]] = []
        for x in items:
            self.steps += joined[x.dst] if x.op is None else [(x.op, x.srcs, x.dst)]
        # the engine reads no output: one that a step reads lies between the steps, and is copied
        inside = {self.whole(s) for _, srcs, _ in self.steps for s in srcs}
        inside |= {self.whole(y) for y in self.outputs if y in self.at}
        if len(self.inputs) + len(self.outputs) > MAX_BUFFERS:
            raise UnfitError("a program of too many inputs and outputs")
        bars = hwx.bars(len(self.inputs), len(self.outputs))
        self.at.update((x, Place(bar=b)) for x, b in zip(self.inputs, bars[0], strict=True))
        for y, bar in zip(self.outputs, bars[1], strict=True):
            name = y
            if self.whole(y) in inside:
                name = f"{y}\0out"
                self.g.types[name] = self.g.types[y]
                made = max(k for k, x in enumerate(self.steps) if self.whole(x[2]) == self.whole(y))
                self.steps.insert(made + 1, (Elementwise(), [y], name))
            self.at[name] = Place(bar=bar)
        self.rooms = [(0, engine.L2_BYTES)] * len(self.steps)
        life = self.life()
        if l2:
            self.stay(life)
        self.intermediate = self.allot(life)

    def join(self, x: Item) -> list[tuple[Elementwise, list[str], str]]:
        """A Concat: a part made here that lies nowhere yet is made in its place, any other is
        copied there by the steps returned."""
        channel, copies = 0, []
        for i, s in enumerate(x.srcs):
            name = s
            if s not in self.made or s in self.at:
                name = f"{x.dst}\0{i}"
                self.g.types[name] = self.g.types[s]
                copies.append((Elementwise(), [s], name))
            self.at[name] = Place(x.dst, channel)
            channel += self.g.shape(s)[0]
        return copies

    def whole(self, name: str) -> str:
        while self.at.get(name, Place()).whole is not None:
            name = self.at[name].whole
        return name

    def life(self) -> dict[str, tuple[int, int]]:
        """The first and the last step of each value between the steps, in order of the first."""
        out: dict[str, tuple[int, int]] = {}
        for k, (_, srcs, dst) in enumerate(self.steps):
            for v in {self.whole(v) for v in (*srcs, dst)} - self.at.keys():
                out[v] = out.get(v, (k, k))[0], k
        return out

    def stay(self, life: dict[str, tuple[int, int]]) -> None:
        """Keeps in the L2 what fits there for its whole life, as long as each step meanwhile has
        room for tiles of 16 rows from and to memory."""
        placed: list[tuple[int, int, int, int]] = []
        for v, (first, last) in life.items():
            size = Tensor(*self.g.shape(v)).l2_size
            ends = {0, engine.L2_BYTES - size}
            for _, _, a, b in placed:
                ends |= {b, a - size}
            for at in sorted(e for e in ends if 0 <= e <= engine.L2_BYTES - size):
                spot = (first, last, at, at + size)
                if any(overlap(spot, p) for p in placed):
                    continue
                self.at[v] = Place(bar=engine.IN_L2, offset=at)
                rooms = {k: self.room(k, [*placed, spot]) for k in range(first, last + 1)}
                if all(self.runs(k, room) for k, room in rooms.items()):
                    placed.append(spot)
                    for k, room in rooms.items():
                        self.rooms[k] = room
                    break
                del self.at[v]

    @staticmethod
    def room(k: int, placed: list[tuple[int, int, int, int]]) -> tuple[int, int]:
        """The largest gap in the L2 at step K."""
        best, at = (0, 0), 0
        now = sorted((a, b) for first, last, a, b in placed if first <= k <= last)
        for a, b in [*now, (engine.L2_BYTES, engine.L2_BYTES)]:
            if a - at > best[1]:
                best = (at, a - at)
            at = max(at, b)
        return best

    def runs(self, k: int, room: tuple[int, int]) -> bool:
        op, srcs, dst = self.steps[k]
        # a value not placed yet is taken as in memory
        known = [
            self.tensor(v) if self.whole(v) in self.at else self.sized(v) for v in (*srcs, dst)
        ]
        try:
            tile = engine.choose(op, known[:-1], known[-1], room[1]).tile
        except UnfitError:
            return False
        return tile >= min(16, known[-1].h)

    def allot(self, life: dict[str, tuple[int, int]]) -> int:
        """Places in memory for the other values between steps, first fit among those that live
        meanwhile; the bytes they take."""
        end, placed = 0, []
        for v, (first, last) in life.items():
            if v in self.at:
                continue
            size, at = hwx.round_up(self.sized(v).size, hwx.PAGE), 0
            for p in sorted(placed, key=lambda p: p[2]):
                if overlap((first, last, at, at + size), p):
                    at = p[3]
            placed.append((first, last, at, at + size))
            self.at[v] = Place(bar=hwx.BAR_INTERMEDIATE, offset=at)
            end = max(end, at + size)
        return end

    def sized(self, name: str) -> Tensor:
        return Tensor(*self.g.shape(name))

    def tensor(self, name: str) -> Tensor:
        channel, whole = 0, name
        while self.at[whole].whole is not None:
            channel += self.at[whole].channel
            whole = self.at[whole].whole
        at = self.at[whole]
        t = dataclasses.replace(self.sized(whole), bar=at.bar, offset=at.offset)
        return t.part(channel, self.g.shape(name)[0])

    def write(self) -> bytes:
        steps = [
            engine.Step(op, [self.tensor(s) for s in srcs], self.tensor(dst), room=room)
            for (op, srcs, dst), room in zip(self.steps, self.rooms, strict=True)
        ]
        return engine.program(
            steps,
            [self.sized(x).size for x in self.inputs],
            [self.sized(y).size for y in self.outputs],
            self.intermediate,
        )


def order(nodes: list[onnx.NodeProto], made: set[str]) -> list[onnx.NodeProto]:
    """NODES so that each comes after what it reads; MADE: every value a node makes."""
    out, ready, left = [], set(), nodes
    while left:
        rest = []
        for n in left:
            if all(x in ready or x not in made for x in n.input):
                out.append(n)
                ready.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(left):
            raise ValueError("the graph has a circle")
        left = rest
    return out


def convert(
    model: onnx.ModelProto,
    wanted: Callable[[Graph, list[Item]], str | None] | None = cost.faster,
    *,
    l2: bool = True,
) -> tuple[onnx.ModelProto, list[dict]]:
    """MODEL, for one item a batch, with its steps for the engine as programs, and a report: a row
    a node of a kind the engine does, with its program's name or why it stays. WANTED: a
    program's reason to stay, or None; by default the CPU being faster, and where it is None all
    that the engine can do goes there. L2: tensors between steps may stay in the engine."""
    onnx.checker.check_model(model)
    model = tidy(model)
    g = Graph(model)
    items, why = find(g)
    rows = {i: {"node": g.nodes[i].name or g.nodes[i].output[0], "why": w} for i, w in why.items()}
    new, gone = [], set()
    for some in group(g, items):
        nodes = sorted({j for x in some for j in x.nodes})
        reason = wanted(g, some) if wanted else None
        if reason is None and all(x.op is None for x in some):
            reason = "a Concat alone"
        name = f"ane_{len(new)}"
        if reason is None:
            try:
                p = Program(g, some, l2=l2)
                new.append(
                    helper.make_node(
                        "EPContext",
                        p.inputs,
                        p.outputs,
                        name=name,
                        domain=DOMAIN,
                        main_context=1,
                        embed_mode=1,
                        ep_cache_context=p.write(),
                        source="ane",
                        partition_name=name,
                    )
                )
                gone.update(nodes)
            except UnfitError as e:
                reason = str(e)
        for i in nodes:
            row = {"node": g.nodes[i].name or g.nodes[i].output[0]}
            rows[i] = row | ({"program": name} if reason is None else {"why": reason})
    out = onnx.ModelProto()
    out.CopyFrom(model)
    if new:
        kept = [n for i, n in enumerate(g.nodes) if i not in gone] + new
        nodes = order(kept, {y for n in kept for y in n.output})
        del out.graph.node[:]
        out.graph.node.extend(nodes)
        used = {x for n in nodes for x in n.input} | g.results
        first = [t for t in model.graph.initializer if t.name in used]
        del out.graph.initializer[:]
        out.graph.initializer.extend(first)
        # the provider takes a program's shapes from the values', the results' included
        del out.graph.output[:]
        out.graph.output.extend(g.graph.output)
        made = {y for n in nodes for y in n.output} - g.results
        values = [v for v in g.graph.value_info if v.name in made]
        del out.graph.value_info[:]
        out.graph.value_info.extend(values)
        if all(o.domain != DOMAIN for o in out.opset_import):
            out.opset_import.append(helper.make_opsetid(DOMAIN, 1))
        out.ir_version = min(out.ir_version, IR_VERSION)
    return out, [rows[i] for i in sorted(rows)]
