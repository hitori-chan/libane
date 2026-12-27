# SPDX-License-Identifier: LGPL-2.1-or-later
"""What a program of anecc's does, step by step in numpy: its file and descriptors read back.

It knows the registers anecc writes, by their meaning rather than by anecc's code, and stops at
one it does not know. A transfer outside its buffer, or a source that a step has not written, is
an error, so a run shows that the weights, the places and the order are right; that the engine
takes the program only the engine shows.

The engine runs steps over each other, this does not: so it also checks that each step waits for
the end of every earlier one whose places it writes, or whose result it reads.
"""

import struct

import numpy as np

LOST = 0xFDAD  # what memory holds that nobody wrote: a signalling NaN
MARKS = 0x500030  # an L2 buffer's: it may be one still in use
CHUNK = 0x10000
L2 = -1  # the L2, among the buffers' BARs


def segments(b):
    """The file's segments as (name, address, bytes, data, protection), and the operation."""
    magic, _, _, _, count, _, _, _ = struct.unpack_from("<8I", b)
    assert magic == 0xBEEFFACE
    at, segs, state = 32, [], None
    for _ in range(count):
        cmd, size = struct.unpack_from("<2I", b, at)
        if cmd == 0x19:
            name = b[at + 8 : at + 24].rstrip(b"\0").decode()
            vm, n, off, length, prot = struct.unpack_from("<4QI", b, at + 24)
            segs.append((name, vm, n, b[off : off + length], prot))
        elif cmd == 0x04:
            state = b[at + 16 : at + size]
        at += size
    return segs, state


def registers(td):
    """A descriptor's registers and its relocations {register: (BAR, offset)}."""
    regs, moves, at = {}, {}, 32
    while at < len(td):
        (w,) = struct.unpack_from("<I", td, at)
        if w >> 29 == 1:
            wide = w >> 15 & 1
            (v,) = struct.unpack_from("<Q" if wide else "<I", td, at + 4)
            moves[w & 0x7FFF] = (w >> 22 & 0x7F, v)
            at += 12 if wide else 8
        else:
            assert w >> 29 == 0
            n = (w >> 15 & 63) + 1
            regs.update(enumerate(struct.unpack_from(f"<{n}I", td, at + 4), w & 0x7FFF))
            at += 4 + 4 * n
    return regs, moves


class Sim:
    def __init__(self, hwx):
        segs, state = segments(hwx)
        slots = struct.unpack_from("<256Q", state)
        self.mem = {}  # BAR: bytes; a buffer's halves that nobody wrote are a signalling pattern
        self.inputs, self.outputs = [], []
        bars = {a: i for i, a in enumerate(slots) if a}
        for name, vm, n, data, prot in segs:
            if vm not in bars:
                continue
            bar = bars[vm]
            self.mem[bar] = np.frombuffer(data or struct.pack("<H", LOST) * (n // 2), "<u2").copy()
            if name == "__FVMLIB":
                (self.outputs if prot & 2 else self.inputs).append(bar)
        text = next(s for s in segs if s[0] == "__TEXT")[3]
        (words,) = struct.unpack_from("<I", state, 0x814)
        (count,) = struct.unpack_from("<I", state, 0x820)
        text, at, self.tds = text[: 4 * words], 16, []
        while at < len(text):
            (w,) = struct.unpack_from("<I", text, at)
            size = 4 * (w >> 16 & 0x7FF)
            self.tds.append((w & 0xFFFF, text[at : at + size]))
            at += (size + 15) & ~15
        assert [n for n, _ in self.tds] == list(range(count))
        self.l2, self.held = np.full(0x200000 // 2, LOST, "<u2"), []
        self.ended, self.places = [], []  # by step: those over when it starts; what it touches

    def surface(self, moves, regs, addr, stride, shape):
        bar, off = moves[addr]
        c, h, w = shape
        row, plane = regs.get(stride, 0), regs.get(stride + 1, 0)
        assert off % 64 == 0
        assert (h == 1 or row >= 2 * w) and (c == 1 or plane >= row * h)
        index = np.arange(c)[:, None, None] * plane + np.arange(h)[:, None] * row + 2 * np.arange(w)
        return self.mem[bar], (off + index) // 2, bar

    def resident(self, r, base, shape):
        """The L2's (channel, row, column) of a whole tensor there, or of some of its channels."""
        c, h, w = shape
        start, channel, line = r[base], r[base + 1], r[base + 2]
        assert channel >= 2 * w and line >= channel * c and not (start | channel | line) % 16
        assert start + line * (h - 1) + channel * c <= 0x200000
        at = np.arange(c)[:, None, None] * channel + np.arange(h)[:, None] * line
        index = (start + at + 2 * np.arange(w)) // 2
        self.held.append(index)
        return index

    def tile(self, r, base, shape, rows):
        """A transfer's rows go over what the L2 held there."""
        start, line = r[base], r[base + 3]
        assert line == r[base + 1] * shape[0]
        end = start + line * min(rows, shape[1])
        self.lose(start, end)

    def lose(self, start, end):
        assert end <= 0x200000
        self.held.append(slice(start // 2, end // 2))
        self.touched.append((L2, self.held[-1], True))
        self.l2[start // 2 : end // 2] = LOST

    def load(self, moves, r, i, shape, rows):
        """Source I: from memory through the L2, or there already."""
        addr, stride, cfg, base = (
            (0x1344, 0x1346, 0x1041, 0x1043),
            (0x134A, 0x134C, 0x1042, 0x1048),
        )[i]
        if addr in moves:
            assert r[cfg] & 3 == 2
            mem, index, bar = self.surface(moves, r, addr, stride, shape)
            self.touched.append((bar, index, False))
            assert bar not in self.outputs
            self.tile(r, base, shape, rows)
        else:
            assert r[cfg] == 0x100 | MARKS and stride not in r
            mem, index = self.l2, self.resident(r, base, shape)
            self.touched.append((L2, index, False))
        got = mem[index]
        assert not (got == LOST).any(), "a step reads what none wrote"
        return got.astype("<u2").view("<f2").astype(np.float32)

    def run(self, feeds):
        """FEEDS: each input's array; returns each output's memory."""
        for bar, x in zip(self.inputs, feeds, strict=True):
            c, h, w = x.shape
            row = (2 * w + 63 & ~63) // 2
            rows = np.zeros((c * h, row), "<f2")
            rows[:, :w] = x.reshape(-1, w)
            self.mem[bar][: rows.size] = rows.reshape(-1).view("<u2")
        for number, td in self.tds:
            self.step(number, td)
        return [self.mem[bar] for bar in self.outputs]

    @staticmethod
    def get(mem, shape):
        c, h, w = shape
        row = (2 * w + 63 & ~63) // 2
        return mem[: c * h * row].reshape(c, h, row)[..., :w].astype("<u2").view("<f2")

    def step(self, number, td):
        r, moves = registers(td)
        inp = r[3], r[0] >> 16, r[0] & 0xFFFF
        out = r[4], r[5] >> 16, r[5] & 0xFFFF
        last = struct.unpack_from("<I", td, 28)[0] >> 3 & 1
        assert last == (number == len(self.tds) - 1) == (r.get(0x1640) == 0x12)
        self.held = []  # the L2 of this step's sources, then of its result
        self.touched = []  # (a memory, halves of it, whether written)
        window = r[8]
        k = window >> 6 & 63, window & 63
        s = window >> 15 & 3, window >> 13 & 3
        pad = window >> 22 & 31, window >> 17 & 31
        task = r[0xE] >> 4 & 15
        rows = (r[0xB] - 1) * s[0] + k[0] + k[0] % s[0] * (task == 0)
        x = self.load(moves, r, 0, inp, rows)
        if r[0x1540] >> 6 & 1:
            y = self.conv(r, moves, x, out, (k, s, pad))
        elif task == 1:
            assert max(k) <= 5 and max(s) <= 2  # past these: zeroes, noise, a hang
            y = self.pool(r, x, out, (k, s, pad))
        else:
            y = self.planar(r, x, self.load(moves, r, 1, inp, rows) if task == 3 else None)
        with np.errstate(over="ignore"):
            y = y.astype("<f2")
        assert y.shape == out
        if 0x1442 in moves:
            # it passes through a buffer, over what the L2 held there
            assert r[0x104D] & 0xB == 0xA
            size = 32 << max(0, (r[0xC] & 15) + (r[0xC] >> 4) - 3) if task else 0
            size = size or 512 << (r[7] + (r[0xE] >> 19 & 7))
            self.lose(r[0x104E], r[0x104E] + size)
            mem, index, bar = self.surface(moves, r, 0x1442, 0x1444, out)
            self.touched.append((bar, index, True))
        else:
            assert r[0x104D] & ~0x40 == 0x100 | MARKS and 0x1444 not in r
            mem, index = self.l2, self.resident(r, 0x104E, out)
            self.touched.append((L2, index, True))
        self.order(number, r, moves)
        # the result is written while the sources are still read
        used = np.zeros(self.l2.size, bool)
        for source in self.held[:-1]:
            used[source] = True
        assert not used[self.held[-1]].any(), "a result over its source"
        mem[index] = y.view("<u2")
        # what the header says no later step reads may be lost
        (live,) = struct.unpack_from("<I", td, 24)
        for k in range(32):
            if not live >> k & 1:
                self.l2[k * CHUNK // 2 : (k + 1) * CHUNK // 2] = LOST

    def order(self, number, r, moves):
        """Refuses a step that may write a place which an earlier step still reads or writes, or
        read one that is still written."""

        def until(k):
            return {k} | self.ended[k] if k >= 0 else set()

        waits, ahead = [], set()
        for dma in {0x1340, 0x1341} & moves.keys():
            mode, back = moves[dma][1] >> 28 & 3, number - 1 - (moves[dma][1] >> 24 & 15)
            waits.append(until(back) if mode == 1 else set())  # for its end
            ahead |= {back} if mode == 2 else set()  # until it is ahead: enough to read its result
        ended = set.intersection(*waits) if waits else set()
        buffers = [0x1041, 0x104D] + [0x1042] * ((r[0xE] >> 4 & 15) == 3)
        if all(r[b] & MARKS == MARKS for b in buffers):
            ended |= until(number - 1)
        for k in set(range(number)) - ended:
            for bar, index, written in self.places[k]:
                used = np.zeros(self.l2.size if bar == L2 else self.mem[bar].size, bool)
                used[index] = True
                for other, now, writes in self.touched:
                    if other != bar or not (written or writes) or not used[now].any():
                        continue
                    if writes or bar == L2 or k not in ahead:
                        does = "writes" if writes else "reads"
                        raise AssertionError(f"step {number} {does} what step {k} may still use")
        self.ended.append(ended)
        self.places.append(self.touched)

    @staticmethod
    def windows(x, out, window, fill):
        k, s, pad = window
        end = [
            max(0, (o - 1) * t + w - n - p)
            for o, t, w, n, p in zip(out[1:], s, k, x.shape[1:], pad, strict=True)
        ]
        x = np.pad(x, ((0, 0), (pad[0], end[0]), (pad[1], end[1])), constant_values=fill)
        v = np.lib.stride_tricks.sliding_window_view(x, k, (1, 2))
        return v[:, :: s[0], :: s[1]][:, : out[1], : out[2]]

    def conv(self, r, moves, x, out, window):
        (k, _), (s, _), pad = window
        n, cin = out[0], x.shape[0]
        g, alone = k + k % s, r.get(0xA, 0) >> 14 & 1
        bias_on = r[0x1241] >> 4 & 1
        streams, bar = min(n, 16), moves[0x1544]
        assert r[7] <= 4  # 32 outputs a pass hang it
        weight = np.zeros((n, 1 if alone else cin, g, g), np.float32)
        bias = np.zeros(n, np.float32)
        grid = [(y, z) for y in range(g) for z in range(g)]
        if s == 2:
            grid.sort(key=lambda p: (p[0] % 2, p[1] % 2, p))
        first = 0
        for i in range(streams):
            at, size = r[0x1558 + i], r[0x1568 + i]
            assert size <= 65536 and r[0x1548 + i] & 1
            data = self.mem[bar[0]][(bar[1] + at) // 2 :][: size // 2].view("<f2")
            count = n // streams + (i < n % streams)
            sets = [[o] for o in range(i, n, 16)] if alone else [list(range(first, first + count))]
            first += count
            for os in sets:
                if bias_on:
                    bias[os], data = data[: len(os)], data[len(os) :]
                for c in range(weight.shape[1]):
                    for y, z in grid:
                        weight[os, c, y, z], data = data[: len(os)], data[len(os) :]
        if n == 1:
            bias[0] = np.uint16(r.get(0x1243, 0)).view(np.float16)
        assert not weight[..., k:, :].any() and not weight[..., k:].any()
        weight = weight[..., :k, :k]
        v = self.windows(x, out, ((k, k), (s, s), pad), 0)
        y = np.einsum(
            "cyxab,cab->cyx" if alone else "cyxab,ocab->oyx", v, weight[:, 0] if alone else weight
        )
        y += bias[:, None, None]
        return np.maximum(y, 0) if r[0x1241] >> 16 & 1 else y

    def pool(self, r, x, out, window):
        k = window[0]
        mode = r[0x1140] & 3
        if mode >= 2:
            v = self.windows(x, out, window, -np.inf if mode == 2 else np.inf)
            return v.max((3, 4)) if mode == 2 else v.min((3, 4))
        total = self.windows(x, out, window, 0).sum((3, 4))
        n = self.windows(np.ones_like(x), out, window, 0).sum((3, 4)) if not mode else k[0] * k[1]
        return total / n

    def planar(self, r, x, b):
        cfg = r[0x1140]
        y = x
        if b is not None:
            b = -b if cfg >> 18 & 1 else b
            y = (np.add, np.multiply, np.maximum, np.minimum)[cfg >> 2 & 7](x, b)
        else:
            assert not cfg >> 18
        if cfg >> 5 & 1:
            lo, hi, least, most = struct.unpack(
                "<4f", struct.pack("<4I", *(r[0x1146 + i] for i in range(4)))
            )
            y = np.where(y < lo, np.float32(least), np.where(y > hi, np.float32(most), y))
        return y
