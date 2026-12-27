# SPDX-License-Identifier: LGPL-2.1-or-later
"""The engine's task descriptors: one per step, memory to memory.

A descriptor is a header of 8 words, then writes to the engine's registers, then relocations, which
the engine adds a buffer's address to. Registers it does not write stand at their reset values. A
step reads its sources from memory into the engine's 2 MiB of L2 a tile (a band of output rows) at
a time, computes, and writes its result back. Two units compute: the sixteen neural engines (NE),
which run convolutions, and the planar engine (PE), which runs elementwise steps and pools.

Everything is float16. A tensor of (channels, rows, columns) lies in memory a channel after
another, each row padded to 64 bytes.

A tensor between two steps may stay in the L2 instead, whole: a row of every channel after another,
each padded to 16 bytes.

The engine starts a descriptor before the one ahead of it has ended, and both use the L2, and often
the same memory. So each descriptor here waits for that end: a source from memory by its DMA's own
word, a buffer in the L2 by its marks. The steps then run one after another, in their order.
"""

from __future__ import annotations

import dataclasses
import struct

import numpy as np

from . import hwx

L2_BYTES = 0x200000
ENGINES = 16
STREAM_BYTES = 0x10000  # one engine's coefficient memory: a stream past it hangs the engine
ROW = 64  # a row's alignment in memory
UNIT = 16  # the L2's
PASS_OUTPUTS = 16  # the most an engine makes at once of half floats: past it, a hang
POOL_WINDOW = 5  # the pooling unit's largest; past it wrong results, then a hang
POOL_STRIDE = 2  # the pooling unit's largest
MAX_DIM = 0x7FFF
MAX_CHANNELS = 0x1FFFF
MAX_STEPS = 0xFFFE  # a descriptor's number has 16 bits
MAX_BYTES = 32 << 20  # a program's file: the driver takes no larger one

ADD, MUL, MAX, MIN = 0, 1, 2, 3  # the PE's elementwise operations
POOL_AVG, POOL_MAX, POOL_MIN = 0, 2, 3  # its pools

FP16_IO = 0x01002031  # a surface in memory: float16, one channel after another
L2_FP16 = 0x100  # an L2 buffer's format
L2_DMA = 0x142  # one that a DMA fills or drains
L2_FIFO = 0x008  # a result's: drained as it is made

L2_MARKS = 0x500030  # the buffer may be a source or a result, of either unit, still in use: wait
L2_CHUNK = 0x10000  # what a bit of a header's live mask stands for

# A source's DMA waits for the end of the descriptor before this one. 0x20 waits only until that one
# is some way ahead (0x1370, 0x1371 say how far): not enough where a place is used again.
WAIT_LAST = 0x10 << 24

# Read in recorded programs, the meaning of their bits not known. Without the last descriptor's
# block, the cache's DMA, no program ends: the end's events come from it.
END_DMA = {0x1640: 0x12, 0x1641: 0xA000A0, 0x1646: 0, 0x164A: 0x7F0000, 0x164B: 0x20010701}
END_DMA_TAG = 0x1642, 0xE0  # its register that holds the descriptor's number, over these bits
EVENTS_FIRST, EVENTS_LAST = 0x8, 0x3000022  # a header's events
HEAD_INNER, HEAD_ENDS = 0xFFF800, 0xFFF868  # its word 4: between, and of the first and last


IN_L2 = -1  # a tensor's bar where it stays in the L2, its offset an address there


class UnfitError(ValueError):
    """The engine, or this compiler, does not run the step; the reason."""


@dataclasses.dataclass(frozen=True)
class Tensor:
    """(C, H, W) float16 values at OFFSET of the buffer that BAR holds, or of the L2; there, where
    they are some channels of a larger tensor, WHOLE is its channels."""

    c: int
    h: int
    w: int
    bar: int = 0
    offset: int = 0
    whole: int = 0

    @property
    def in_l2(self) -> bool:
        return self.bar == IN_L2

    @property
    def channel(self) -> int:
        """The L2's bytes of a row of one channel."""
        return hwx.round_up(2 * self.w, UNIT)

    @property
    def line(self) -> int:
        """And of a row of all."""
        return self.channel * (self.whole or self.c)

    @property
    def l2_size(self) -> int:
        return self.line * self.h

    @property
    def row(self) -> int:
        return hwx.round_up(2 * self.w, ROW)

    @property
    def plane(self) -> int:
        return self.row * self.h

    @property
    def size(self) -> int:
        return self.plane * self.c

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.c, self.h, self.w

    def part(self, first: int, channels: int) -> Tensor:
        """CHANNELS channels of it from FIRST on."""
        at = self.offset + first * (self.channel if self.in_l2 else self.plane)
        return dataclasses.replace(self, c=channels, offset=at, whole=self.whole or self.c)


@dataclasses.dataclass
class Conv:
    """A convolution: WEIGHT (outputs, inputs, k, k), or (outputs, 1, k, k) for a depthwise one."""

    weight: np.ndarray
    bias: np.ndarray | None = None
    stride: int = 1
    pad: tuple[int, int] = (0, 0)  # above, left
    relu: bool = False
    depthwise: bool = False

    @property
    def k(self) -> int:
        return self.weight.shape[2]

    @property
    def grid(self) -> int:
        """The coefficients on a kernel's side: with stride 2 an even number, zeroes past it."""
        return self.k + self.k % self.stride

    @property
    def streams(self) -> int:
        return min(self.weight.shape[0], ENGINES)

    def macs(self, out: tuple[int, int, int]) -> int:
        return self.weight[0].size * int(np.prod(out))


@dataclasses.dataclass
class Elementwise:
    """OP of two sources of one shape, or one source as it is; NEGATE: the second one's sign
    turned; CLAMP: the result's least and most value."""

    op: int = ADD
    negate: bool = False
    clamp: tuple[float, float] | None = None


@dataclasses.dataclass
class Pool:
    kind: int
    k: tuple[int, int]  # rows, columns
    stride: tuple[int, int]
    pad: tuple[int, int] = (0, 0)  # above, left
    count_pad: bool = True  # an average over the padding too


@dataclasses.dataclass(frozen=True)
class Choice:
    """A step's schedule: ROWS the output rows of a work unit (a power of 2), TILE those of a
    tile."""

    rows: int
    tile: int


@dataclasses.dataclass
class Step:
    op: Conv | Elementwise | Pool
    srcs: list[Tensor]
    dst: Tensor
    choice: Choice | None = None  # the compiler's own where None
    room: tuple[int, int] = (0, L2_BYTES)  # the L2 for its transfers: address, bytes


def log2(n: int) -> int:
    """The least power of 2 that is N or more."""
    return (n - 1).bit_length()


class Descriptor:
    """The registers a step writes, and its relocations."""

    # the blocks in the order they are written
    BLOCKS = (0x1540, 0x0000, 0x1340, 0x1040, 0x1140, 0x1240, 0x1440, 0x1640)

    def __init__(self, number: int, last: bool, kernel: bool):
        self.number, self.last = number, last
        self.marks = 0  # L2_MARKS where the program has other steps
        self.live = 0  # the L2's chunks that a later step reads
        self.r: dict[int, int] = {}
        self.moves: list[tuple[int, int, int, bool]] = []
        self.r[0x1540] = last << 7 | (1 << 6 | 1 << 9 | (number + 1) << 16 if kernel else 0)
        self.engines = 0  # log2 of the neural engines in use, plus one
        if last:
            reg, bits = END_DMA_TAG
            self.r |= END_DMA | {reg: (number & 0xFFFF) << 16 | bits}

    def address(self, reg: int, bar: int, offset: int) -> None:
        self.moves.append((reg, bar, offset, True))

    def dma(self, reg: int, value: int) -> None:
        """A DMA's own word, with the descriptor's tag."""
        self.moves.append((reg, 8, value | (self.number & 0xFF) << 16, False))

    def common(self, src: Tensor, dst: Tensor, tile: int, window: int) -> None:
        self.r[0x0] = src.w | src.h << 16
        self.r[0x1] = 1
        self.r[0x2] = 0x2A  # both sources and the result float16
        self.r[0x3] = src.c
        self.r[0x4] = dst.c
        self.r[0x5] = dst.w | dst.h << 16
        self.r[0x6] = 1
        self.r[0x8] = window
        self.r[0xB] = tile

    def source(self, i: int, t: Tensor, base: int, rows: int) -> int:
        """Source I read through ROWS whole rows of L2 at BASE; returns their bytes."""
        cfg, l2, addr, hint, stride, fmt = (
            (0x1340, 0x1041, 0x1344, 0x1342, 0x1346, 0x135A),
            (0x1341, 0x1042, 0x134A, 0x1343, 0x134C, 0x135B),
        )[i]
        at = (0x1043, 0x1048)[i]
        self.r[at + 1] = t.channel
        if t.in_l2:
            self.r[l2] = L2_FP16 | L2_MARKS
            self.r[at] = t.offset
            self.r[at + 2] = t.line
            return 0
        self.address(addr, t.bar, t.offset)
        self.dma(cfg, 0x21 | (WAIT_LAST if self.number else 0))
        self.r[hint] = 0xCE
        if t.h > 1:
            self.r[stride] = t.row
        if t.c > 1:
            self.r[stride + 1] = t.plane
        self.r[fmt] = FP16_IO
        self.r[l2] = L2_DMA | self.marks
        line = t.channel * t.c
        self.r[at] = base
        self.r[at + 2] = line if rows > 1 else 0
        self.r[at + 3] = self.r[at + 4] = line
        return line * rows

    def result(self, t: Tensor, base: int, *, elementwise: bool = False) -> None:
        if t.in_l2:
            self.r[0x104D] = L2_FP16 | L2_MARKS | (0 if elementwise else 0x40)
            self.r[0x104E] = t.offset
            self.r[0x104F] = t.channel
            self.r[0x1050] = t.line
            return
        self.address(0x1442, t.bar, t.offset)
        self.dma(0x1440, 0x1000031)
        if t.h > 1:
            self.r[0x1444] = t.row
        if t.c > 1:
            self.r[0x1445] = t.plane
        self.r[0x144E] = FP16_IO | 3 << 20
        self.r[0x104D] = L2_DMA | L2_FIFO | self.marks
        self.r[0x104E] = base

    def write(self) -> bytes:
        body = []
        for block in self.BLOCKS:
            regs = sorted(r for r in self.r if block <= r < block + 0x100)
            while regs:
                n = 1
                while n < len(regs) and n < 64 and regs[n] == regs[0] + n:
                    n += 1
                values = (self.r[r] for r in regs[:n])
                body.append(struct.pack(f"<{n + 1}I", regs[0] | (n - 1) << 15, *values))
                del regs[:n]
        for reg, bar, value, wide in self.moves:
            word = 1 << 29 | bar << 22 | wide << 15 | reg
            body.append(struct.pack("<IQ" if wide else "<II", word, value))
        data = b"".join(body)
        words = 8 + len(data) // 4
        if words > 0x7FF:
            raise UnfitError("a descriptor of more than 2,047 words")
        events = (0 if self.number else EVENTS_FIRST) | (EVENTS_LAST if self.last else 0)
        state = 1 | self.last << 3 | self.engines << 16
        ends = self.last or not self.number
        head = (
            self.number | words << 16,
            1,
            events,
            0,
            HEAD_ENDS if ends else HEAD_INNER,
            0,
            self.live,
            state,
        )
        return struct.pack("<8I", *head) + data


# Convolutions


def stream_outputs(op: Conv) -> list[list[list[int]]]:
    """The outputs each engine makes, pass by pass."""
    n, s = op.weight.shape[0], op.streams
    if op.depthwise:  # one a pass
        return [[[o] for o in range(i, n, ENGINES)] for i in range(s)]
    each, more = divmod(n, s)
    out, at = [], 0
    for i in range(s):
        count = each + (i < more)
        out.append([list(range(at, at + count))])
        at += count
    return out


def stream_bytes(op: Conv, outputs: int) -> int:
    """The coefficients of an engine that makes OUTPUTS (all its passes)."""
    bias = op.bias is not None and op.weight.shape[0] > 1
    return hwx.round_up(2 * outputs * (bias + op.weight.shape[1] * op.grid**2), 64)


def most_outputs(op: Conv) -> int:
    """The outputs an engine makes at once: those its coefficient memory holds, up to a limit."""
    bias = op.bias is not None
    held = STREAM_BYTES // (2 * (bias + op.weight.shape[1] * op.grid**2))
    return min(held, PASS_OUTPUTS)


def coefficients(op: Conv, outputs: list[int]) -> np.ndarray:
    """A pass's: its outputs' biases, then per input channel and position the outputs' weights.
    With stride 2 the positions go by the parity of their row and column, each parity in rows."""
    w = op.weight[outputs]
    o, i, k, _ = w.shape
    g = op.grid
    if op.stride == 1:
        w = w.transpose(1, 2, 3, 0)
    else:
        full = np.zeros((o, i, g, g), w.dtype)
        full[:, :, :k, :k] = w
        w = full.reshape(o, i, g // 2, 2, g // 2, 2).transpose(1, 3, 5, 2, 4, 0)
    if op.bias is None or op.weight.shape[0] == 1:
        return w.reshape(-1)
    return np.concatenate([op.bias[outputs], w.reshape(-1)])


def kernel(op: Conv) -> tuple[bytes, list[tuple[int, int]]]:
    """The weights as each engine's stream, and each one's offset and bytes."""
    out, spans = bytearray(), []
    for passes in stream_outputs(op):
        data = np.concatenate([coefficients(op, p) for p in passes]).astype("<f2").tobytes()
        size = stream_bytes(op, sum(map(len, passes)))
        spans.append((len(out), size))
        out += data.ljust(size, b"\0")
    return bytes(out), spans


def conv_rows(op: Conv, tile: int, h: int) -> int:
    """The source rows a tile reads."""
    return min(h, (tile - 1) * op.stride + op.grid)


def conv_buffer(op: Conv) -> int:
    """The L2 a convolution's result passes through."""
    n = op.weight.shape[0]
    each = 1 if op.depthwise else -(-n // ENGINES)
    return 512 << (log2(each) + log2(op.streams))


def tiles(h: int, fits) -> int:
    """The tallest tile that FITS: all H rows, or a multiple of 16, or a power of 2."""
    if fits(h):
        return h
    for t in (*range((h - 1) // 16 * 16, 15, -16), 8, 4, 2, 1):
        if t < h and fits(t):
            return t
    raise UnfitError("a tile of one row does not fit the engine's L2")


def conv(d: Descriptor, step: Step, choice: Choice, streams: list[tuple[int, int]]) -> None:
    op, (src,), dst = step.op, step.srcs, step.dst
    n = op.weight.shape[0]
    each = 1 if op.depthwise else -(-n // ENGINES)
    window = op.k * 0x41 | op.stride * 0xA000 | op.pad[1] << 17 | op.pad[0] << 22 | 5 << 28
    d.common(src, dst, choice.tile, window)
    d.r[0x7] = log2(each)
    if op.depthwise:
        d.r[0xA] = 0x14001  # each output of one input channel of its own
    d.r[0xE] = log2(choice.rows) * 0x11100 | log2(op.streams) << 19
    d.r[0xF] = 1 << 20
    d.engines = log2(op.streams) + 1
    bias = op.bias is not None
    d.r[0x1241] = 0x101C00 | (bias and n > 1) << 4 | op.relu << 16
    if n == 1 and bias:
        d.r[0x1243] = int(op.bias.astype("<f2").view("<u2")[0])
    d.r[0x1244] = 0x3C00  # the result times 1.0
    for i, (at, size) in enumerate(streams):
        d.r[0x1548 + i] = 0x21 | (d.number & 0xFF) << 16
        d.r[0x1558 + i] = at
        d.r[0x1568 + i] = size
    base = step.room[0]
    base += d.source(0, src, base, conv_rows(op, choice.tile, src.h))
    d.result(dst, base)


# Elementwise steps and pools


def patch(w: int, tile: int, pool: bool) -> tuple[int, int]:
    """log2 of the columns and rows the PE takes at once, of an image W wide. It makes half of the
    columns at a time, which as a work unit's row must be 64 bytes or all of the image's."""
    columns = 6 if w > 32 else 5
    return columns, min(tile.bit_length() - 1, 4 if pool else 8 - columns)


def planar_buffer(columns: int, rows: int) -> int:
    return 32 << max(0, columns + rows - 3)


def l2_bytes(op: Conv | Elementwise | Pool, srcs: list[Tensor], dst: Tensor, tile: int) -> int:
    """The L2 a step's transfers hold at once: a tile's source rows, whole, and what its result
    passes through."""
    if isinstance(op, Conv):
        rows, buffer = conv_rows(op, tile, srcs[0].h), conv_buffer(op)
    else:
        pool = isinstance(op, Pool)
        rows = (tile - 1) * op.stride[0] + op.k[0] if pool else tile
        rows, buffer = min(srcs[0].h, rows), planar_buffer(*patch(dst.w, tile, pool))
    return (0 if dst.in_l2 else buffer) + rows * sum(s.line for s in srcs if not s.in_l2)


def choose(
    op: Conv | Elementwise | Pool, srcs: list[Tensor], dst: Tensor, room: int = L2_BYTES
) -> Choice:
    """The tallest tile, and for a convolution work units of ROWS rows of 128 / ROWS columns: a
    unit's row below 64 bytes leaves the FIFO only where the image is no wider than the unit. One
    row is 4 to 10 % faster for kernels of 1 and depthwise ones, and slower for wide 3x3 and 7x7."""
    rows = 1
    if isinstance(op, Conv):
        rows = 16 if dst.w <= 8 else 8 if dst.w <= 16 else 4
        if dst.w > 16 and (op.k == 1 or op.depthwise):
            rows = 1
    return Choice(rows, tiles(dst.h, lambda t: l2_bytes(op, srcs, dst, t) <= room))


def planar(d: Descriptor, step: Step, choice: Choice) -> None:
    op, srcs, dst = step.op, step.srcs, step.dst
    pool = isinstance(op, Pool)
    window, reach = 0x5000A041, choice.tile
    if pool:
        (kh, kw), (sh, sw), (top, left) = op.k, op.stride, op.pad
        window = kw | kh << 6 | sw << 13 | sh << 15 | left << 17 | top << 22 | 5 << 28
        reach = (choice.tile - 1) * sh + kh
    d.common(srcs[0], dst, choice.tile, window)
    columns, rows = patch(dst.w, choice.tile, pool)
    d.r[0xC] = rows << 4 | columns
    d.r[0xE] = 0x10 if pool else 0x30
    d.r[0xF] = 0
    if pool:
        # an average's mode: 0 without the padding, 1 over all of the window
        d.r[0x1140] = op.kind or int(op.count_pad)
        d.r[0x1040] = {POOL_AVG: 0x0, POOL_MAX: 0x4, POOL_MIN: 0xC}[op.kind]  # what pads
        if op.kind == POOL_MIN:
            d.r[0x1241] = 0x140000
    elif len(srcs) == 2:
        d.r[0x1140] = op.op << 2 | (3 if op.negate else 2) << 18
    else:
        d.r[0xE] = 0x20
        d.r[0x1140] = 0
    if not pool and op.clamp:
        # a curve of one slope: the limits of what goes in, then of what comes out
        d.r[0x1140] |= 1 << 5
        limits = (struct.unpack("<I", struct.pack("<f", x))[0] for x in op.clamp * 2)
        d.r.update(zip(range(0x1146, 0x114A), limits, strict=True))
    base = step.room[0]
    for i, s in enumerate(srcs):
        base += d.source(i, s, base, min(s.h, reach))
    d.result(dst, base, elementwise=not pool)


def check(op: Conv | Elementwise | Pool, srcs: list[Tensor], dst: Tensor) -> None:
    """UnfitError where the engine would hang or make another result."""
    for t in (*srcs, dst):
        if not (0 < t.h <= MAX_DIM and 0 < t.w <= MAX_DIM and 0 < t.c <= MAX_CHANNELS):
            raise UnfitError(f"a tensor of {t.shape}")
    if isinstance(op, Conv):
        n, i, k, k2 = op.weight.shape
        if k != k2 or not 1 <= k <= 7 or op.stride not in (1, 2):
            raise UnfitError(f"a {k}x{k2} kernel of stride {op.stride}")
        if (n, 1 if op.depthwise else srcs[0].c) != (dst.c, i) or (op.depthwise and n != srcs[0].c):
            raise UnfitError("the weights are not the tensors'")
        if not op.depthwise and most_outputs(op) < 1:
            raise UnfitError("one output's weights are past an engine's memory")
        if op.depthwise and stream_bytes(op, -(-n // ENGINES)) > STREAM_BYTES:
            raise UnfitError("the weights are past an engine's memory")
    elif isinstance(op, Pool) and not (
        all(1 <= k <= POOL_WINDOW for k in op.k) and all(1 <= s <= POOL_STRIDE for s in op.stride)
    ):
        raise UnfitError(f"a pool of {op.k}, stride {op.stride}")
    elif isinstance(op, Pool) and any(
        (n - 1) * s < p for n, s, p in zip((dst.h, dst.w), op.stride, op.pad, strict=True)
    ):
        raise UnfitError("a pool whose last window starts in the padding")


def split(step: Step) -> list[Step]:
    """A convolution whose streams are past an engine's memory as several of fewer outputs."""
    op = step.op
    if not isinstance(op, Conv) or op.depthwise:
        return [step]
    n, most = op.weight.shape[0], most_outputs(op) * ENGINES
    if n <= most or not most:
        return [step]
    out = []
    for lo in range(0, n, most):
        hi = min(n, lo + most)
        part = dataclasses.replace(
            op, weight=op.weight[lo:hi], bias=None if op.bias is None else op.bias[lo:hi]
        )
        out.append(dataclasses.replace(step, op=part, dst=step.dst.part(lo, hi - lo)))
    return out


def plan(step: Step) -> list[Step]:
    """STEP as the descriptors do it, each with its schedule."""
    check(step.op, step.srcs, step.dst)
    out = []
    for s in split(step):
        choice = s.choice or choose(s.op, s.srcs, s.dst, s.room[1])
        if not 1 <= choice.tile <= s.dst.h:
            raise UnfitError(f"a tile of {choice.tile} of {s.dst.h} rows")
        if l2_bytes(s.op, s.srcs, s.dst, choice.tile) > s.room[1]:
            raise UnfitError(f"a tile of {choice.tile} rows does not fit the engine's L2")
        if isinstance(s.op, Conv) and choice.rows not in (1, 2, 4, 8, 16):
            raise UnfitError(f"work units of {choice.rows} rows")
        if isinstance(s.op, Conv) and not s.dst.in_l2 and 128 // choice.rows < min(32, s.dst.w):
            raise UnfitError(f"work units of {choice.rows} rows: the FIFO would lose columns")
        out.append(dataclasses.replace(s, choice=choice))
    return out


def live(steps: list[Step]) -> list[int]:
    """The L2's chunks that hold, after each step, what a later one reads."""
    out = [0] * len(steps)
    ends: dict[int, int] = {}
    for i in reversed(range(len(steps))):
        for t in steps[i].srcs:
            if t.in_l2:
                for k in range(t.offset // L2_CHUNK, (t.offset + t.l2_size - 1) // L2_CHUNK + 1):
                    ends.setdefault(k, i)
        for k, last in ends.items():
            if i < last:
                out[i] |= 1 << k
    return out


def program(
    steps: list[Step], inputs: list[int], outputs: list[int], intermediate: int = 0
) -> bytes:
    """The .hwx of STEPS in their order; INPUTS, OUTPUTS and INTERMEDIATE: the buffers' bytes."""
    todo = [p for s in steps for p in plan(s)]
    if len(todo) > MAX_STEPS:
        raise UnfitError(f"a program of {len(todo)} steps")
    text = bytearray(struct.pack("<4I", 1, 0, 0, 0))
    weights = bytearray()
    marks = L2_MARKS if len(todo) > 1 else 0
    kept = live(todo)
    for i, s in enumerate(todo):
        d = Descriptor(i, i == len(todo) - 1, isinstance(s.op, Conv))
        d.marks, d.live = marks, kept[i]
        if isinstance(s.op, Conv):
            data, streams = kernel(s.op)
            d.address(0x1544, hwx.BAR_KERNEL, len(weights))
            weights += data
            conv(d, s, s.choice, streams)
        else:
            planar(d, s, s.choice)
        text += b"\0" * (-len(text) % 16) + d.write()
    data = hwx.write(
        bytes(text),
        len(todo),
        bytes(weights),
        inputs=inputs,
        outputs=outputs,
        intermediate=intermediate,
    )
    if len(data) > MAX_BYTES:
        raise UnfitError(f"a program of {len(data)} bytes, more than the driver takes")
    return data
