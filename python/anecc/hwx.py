# SPDX-License-Identifier: LGPL-2.1-or-later
"""The container of a program: the Mach-O file (.hwx) that the apple-ane driver parses.

A program is one procedure of one operation. Its file holds a segment for each buffer (inputs,
outputs and the intermediates' one), the task descriptors in __TEXT,__text, the weights in
__KERN_0,__kern_0, and a thread command that names what each of the operation's base address
registers (BARs) points to. macOS's compiler adds symbols, names and notes, which nothing here
reads.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence

PAGE = 0x4000
MAGIC, CPU_TYPE, CPU_SUBTYPE, MH_EXECUTE = 0xBEEFFACE, 0x80, 6, 2
LC_SEGMENT_64, LC_THREAD = 0x19, 0x04
FLAVOR_SEGMENT = 4  # the thread state of an operation's segment of descriptors
STATE_BYTES = 0x868
R, W, X = 1, 2, 4
# segment flags: no relocation, and one buffer for the whole segment
SG_NORELOC, SG_FVMLIB = 4, 2
# section types: what the driver tells the firmware a section is
S_INPUT, S_OUTPUT, S_INTERMEDIATE, S_KERNEL, S_TEXT = 0x21, 0x23, 0x25, 0x26, 0x128

# The BARs of a program, which a relocation names. A buffer past the first input or output takes
# the next even number after BAR_MORE.
BAR_INTERMEDIATE, BAR_INPUT, BAR_OUTPUT, BAR_KERNEL, BAR_MORE = 6, 10, 12, 14, 16
BAR_LAST = 0x78


def round_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def bars(inputs: int, outputs: int) -> tuple[list[int], list[int]]:
    """The BAR of each input and of each output."""
    more = iter(range(BAR_MORE, BAR_LAST + 1, 2))
    try:
        return (
            [BAR_INPUT, *(next(more) for _ in range(inputs - 1))],
            [BAR_OUTPUT, *(next(more) for _ in range(outputs - 1))],
        )
    except (StopIteration, RuntimeError):
        raise ValueError(
            f"{inputs} inputs and {outputs} outputs: more than a program binds"
        ) from None


def _segment(
    name: bytes,
    vm: tuple[int, int],
    file: tuple[int, int],
    prot: int,
    *,
    flags: int,
    sections: Sequence[tuple[bytes, int, int, int, int, int]] = (),
) -> bytes:
    """VM and FILE: address or offset, and bytes. A section: name, address, bytes, offset, log2 of
    the alignment, type."""
    size = 72 + 80 * len(sections)
    n = len(sections)
    b = struct.pack("<II16s4Q4I", LC_SEGMENT_64, size, name, *vm, *file, prot, prot, n, flags)
    for sect, addr, length, off, align, kind in sections:
        b += struct.pack("<16s16s2Q8I", sect, name, addr, length, off, align, 0, 0, kind, 0, 0, 0)
    return b


def _thread(slots: dict[int, int], text: tuple[int, int], descriptors: int) -> bytes:
    """The operation: SLOTS maps a BAR to an address, TEXT is its segment's address and bytes."""
    st = bytearray(STATE_BYTES)
    for bar, addr in slots.items():
        struct.pack_into("<Q", st, 8 * bar, addr)
    struct.pack_into("<Q", st, 0x800, text[0])
    struct.pack_into("<2I", st, 0x810, 4, text[1] // 4)
    struct.pack_into("<I", st, 0x820, descriptors)
    struct.pack_into("<2i", st, 0x828, -1, -1)  # no segment after this one
    struct.pack_into("<I", st, 0x834, 0xFFFF)  # the 16 engines
    name = b"net\0\0\0\0\0"
    size = 16 + len(st) + len(name)
    return struct.pack("<4I", LC_THREAD, size, FLAVOR_SEGMENT, len(st) // 4) + bytes(st) + name


def write(
    text: bytes,
    descriptors: int,
    kernel: bytes,
    *,
    inputs: Sequence[int],
    outputs: Sequence[int],
    intermediate: int = 0,
) -> bytes:
    """The file of a program: TEXT its segment of DESCRIPTORS task descriptors, KERNEL the weights;
    INPUTS and OUTPUTS the bytes of each buffer, INTERMEDIATE those of the one between steps."""
    vm = 0x30000000
    segments = []  # each a function of the file's offset of __TEXT
    slots = {}

    def take(n: int) -> int:
        nonlocal vm
        at, vm = vm, vm + round_up(n, PAGE)
        return at

    def buffer(names: tuple[bytes, bytes], n: int, prot: int, flags: int, kind: int) -> int:
        name, sect = names
        size = round_up(n, PAGE)
        at = take(size)
        section = (sect, at, size, 0, 14, kind)
        segments.append(
            lambda _off: _segment(name, (at, size), (0, 0), prot, flags=flags, sections=[section])
        )
        return at

    segments.append(lambda _off: _segment(b"__PAGEZERO", (0, PAGE), (0, 0), 0, flags=SG_NORELOC))
    if intermediate:
        slots[BAR_INTERMEDIATE] = buffer(
            (b"__DATA", b"__bss"), intermediate, R | W, SG_NORELOC, S_INTERMEDIATE
        )
    shared = SG_NORELOC | SG_FVMLIB
    bar_in, bar_out = bars(len(inputs), len(outputs))
    for bar, n in zip(bar_in, inputs, strict=True):
        slots[bar] = buffer((b"__FVMLIB", b"__const"), n, R, shared, S_INPUT)
    for bar, n in zip(bar_out, outputs, strict=True):
        slots[bar] = buffer((b"__FVMLIB", b"__data"), n, W, shared, S_OUTPUT)

    # the descriptors, then a page of zeroes: the kernel section the firmware wants named at load
    zeroes = round_up(len(text), 64)
    text_size = round_up(zeroes + PAGE, PAGE)
    text_at = take(text_size)
    slots[0], slots[2] = text_at, text_at + zeroes
    segments.append(
        lambda off: _segment(
            b"__TEXT",
            (text_at, text_size),
            (off, text_size),
            R | X,
            flags=0,
            sections=[
                (b"__text", text_at, len(text), off, 14, S_TEXT),
                (b"__const", text_at + zeroes, PAGE, off + zeroes, 6, S_KERNEL),
            ],
        )
    )
    kernel_size = round_up(len(kernel), PAGE)
    if kernel:
        kernel_at = take(kernel_size)
        slots[BAR_KERNEL] = kernel_at
        segments.append(
            lambda off: _segment(
                b"__KERN_0",
                (kernel_at, kernel_size),
                (off + text_size, kernel_size),
                R,
                flags=SG_NORELOC,
                sections=[(b"__kern_0", kernel_at, len(kernel), off + text_size, 6, S_KERNEL)],
            )
        )

    thread = _thread(slots, (text_at, len(text)), descriptors)
    size = sum(len(s(0)) for s in segments) + len(thread)
    off = round_up(32 + size, PAGE)
    head = struct.pack(
        "<8I", MAGIC, CPU_TYPE, CPU_SUBTYPE, MH_EXECUTE, len(segments) + 1, size, 0x200000, 0
    )
    head += b"".join(s(off) for s in segments) + thread
    return b"".join(
        (head.ljust(off, b"\0"), text.ljust(text_size, b"\0"), kernel.ljust(kernel_size, b"\0"))
    )
