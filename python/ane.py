# SPDX-License-Identifier: LGPL-2.1-or-later
"""ane: the Apple Neural Engine from numpy, over libane.

    with Model("model.hwx", "model.json") as m:
        outputs = m.run({"x": array})       # {output name: float16 array}

The metadata (a path or a dict) names the program's inputs and outputs and gives their shapes:

    {"format": "ane-meta-1",
     "inputs":  [{"name": "x", "shape": [16, 32, 32], "dtype": "float32"}],
     "outputs": [{"name": "y", "shape": [16, 32, 32], "dtype": "float16"}]}

An entry with an "index" key takes the buffer of that index in the program; the others take the
remaining buffers in the order of their index. The engine computes in float16: inputs of any
dtype are cast to it and outputs come back as float16 ("dtype" records the model's own). A buffer
holds the array's prod(shape[:-1]) rows of shape[-1] values, each row a multiple of 64 bytes; the
padding at a row's end stays zero.

A Model is one program; its run() calls are serialised, and separate Models run concurrently.
Closing a Device closes its Models first.
"""

from __future__ import annotations

import ctypes
import errno
import functools
import json
import math
import os
import threading
import weakref
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

__version__ = "0.1.0"
__all__ = ["META_FORMAT", "AneError", "Device", "Model"]
META_FORMAT = "ane-meta-1"

_vp, _ci = ctypes.c_void_p, ctypes.c_int
_PROTOTYPES = {
    "ane_open": (_ci, [ctypes.POINTER(_vp), ctypes.c_char_p]),
    "ane_close": (None, [_vp]),
    "ane_load": (_ci, [_vp, ctypes.c_char_p, ctypes.POINTER(_vp)]),
    "ane_free": (None, [_vp]),
    "ane_src_count": (_ci, [_vp, _ci]),
    "ane_dst_count": (_ci, [_vp, _ci]),
    "ane_src_size": (ctypes.c_ssize_t, [_vp, _ci, _ci]),
    "ane_dst_size": (ctypes.c_ssize_t, [_vp, _ci, _ci]),
    "ane_src_index": (_ci, [_vp, _ci, _ci]),
    "ane_dst_index": (_ci, [_vp, _ci, _ci]),
    "ane_src_ptr": (_vp, [_vp, _ci, _ci]),
    "ane_dst_ptr": (_vp, [_vp, _ci, _ci]),
    "ane_run": (_ci, [_vp, _ci, _ci]),
}


@functools.cache
def _lib() -> ctypes.CDLL:
    """The C library: $ANE_LIB, a build beside this file's directory, or the system's."""
    here = os.path.dirname(os.path.abspath(__file__))
    names = [os.environ.get("ANE_LIB"), os.path.join(here, "..", "libane.so.0"), "libane.so.0"]
    err = None
    for name in filter(None, names):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as e:
            err = e
    else:
        raise OSError(f"libane not found (set ANE_LIB to its path): {err}")
    for name, (res, args) in _PROTOTYPES.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


class AneError(OSError):
    """A libane call's negative errno, as an OSError."""


def _check(r: int, what: str) -> int:
    if r < 0:
        raise AneError(-r, f"{what}: {os.strerror(-r)}")
    return r


def _read_meta(meta: str | os.PathLike | Mapping) -> Mapping:
    if isinstance(meta, (str, os.PathLike)):
        with open(meta) as f:
            meta = json.load(f)
    if meta.get("format", META_FORMAT) != META_FORMAT:
        raise ValueError(f"metadata format {meta['format']!r}, not {META_FORMAT}")
    return meta


def _assign(specs: Sequence[Mapping], indices: Sequence[int], kind: str) -> list[int]:
    """The buffer each spec takes, given the program's buffer INDICES (ascending)."""
    if len(indices) != len(specs):
        raise ValueError(f"the program has {len(indices)} {kind}, the metadata {len(specs)}")
    at = {x: i for i, x in enumerate(indices)}
    named = [s["index"] for s in specs if "index" in s]
    for x in named:
        if x not in at:
            raise ValueError(f"the program has none of its {kind} at index {x}")
    if len(set(named)) != len(named):
        raise ValueError(f"the metadata names an index of its {kind} twice")
    rest = iter(at[x] for x in sorted(at) if x not in named)
    return [at[s["index"]] if "index" in s else next(rest) for s in specs]


def _layout(name: str, shape: tuple[int, ...], size: int) -> tuple[int, int, int]:
    """Rows, width and stride: SIZE bytes as rows of float16, one per index of shape[:-1].

    A row is a multiple of 64 bytes, and SIZE the rows' bytes rounded up to a 16 KiB page.
    """
    if not shape or min(shape) < 1:
        raise ValueError(f"{name}: shape {shape} is not a shape of one or more axes")
    rows, width = math.prod(shape[:-1]), shape[-1]
    stride = (2 * width + 63) & ~63
    if not 0 <= size - rows * stride < 16384:
        raise ValueError(f"{name}: a {size}-byte buffer is not {rows} rows of {width} halves")
    return rows, width, stride


class Device:
    """An open apple-ane node: NODE, else $ANE_DEVICE, else the first one under /dev/accel."""

    def __init__(self, node: str | os.PathLike | None = None):
        self._p = None
        self._models: weakref.WeakSet[Model] = weakref.WeakSet()
        self._lib = _lib()  # kept: __del__ may run after the module's globals are gone
        p = ctypes.c_void_p()
        arg = os.fsencode(node) if node else None
        _check(self._lib.ane_open(ctypes.byref(p), arg), "ane_open")
        self._p = p

    def close(self) -> None:
        """Close the Models on the device, then the device. Idempotent."""
        p, self._p = self._p, None
        if not p:
            return
        for m in list(self._models):
            m.close()
        self._lib.ane_close(p)

    def __enter__(self) -> Device:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        if hasattr(self, "_p"):
            self.close()


class _Buf:
    """An input or output: its mapping seen as rows of float16."""

    def __init__(self, spec: Mapping, ptr: int, size: int):
        self.name = spec["name"]
        self.shape = tuple(int(d) for d in spec["shape"])
        rows, width, stride = _layout(self.name, self.shape, size)
        raw = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(ptr))
        rows = raw[: rows * stride].reshape(rows, stride)  # the last page's end is no row
        self._rows = rows[:, : 2 * width].view(np.float16)

    def write(self, a) -> None:
        a = np.asarray(a)
        if a.shape != self.shape:
            raise ValueError(f"{self.name}: shape {a.shape}, the model takes {self.shape}")
        self._rows[:] = a.reshape(self._rows.shape)

    def read(self) -> np.ndarray:
        return self._rows.copy().reshape(self.shape)


class Model:
    """A program (HWX, a path) with its metadata (META, a path or a dict).

    It runs PROCEDURE on DEVICE, or on a Device of its own that closes with it.
    """

    def __init__(
        self,
        hwx: str | os.PathLike,
        meta: str | os.PathLike | Mapping,
        device: Device | None = None,
        procedure: int = 0,
    ):
        self._lock = threading.Lock()
        self._nn = None
        self._dev = None
        self._own = device is None
        self._proc = procedure
        self.inputs: tuple[_Buf, ...] = ()
        self.outputs: tuple[_Buf, ...] = ()
        meta = _read_meta(meta)
        self._lib = _lib()
        self._dev = Device() if device is None else device
        try:
            if not self._dev._p:
                raise ValueError("the device is closed")
            nn = ctypes.c_void_p()
            _check(self._lib.ane_load(self._dev._p, os.fsencode(hwx), ctypes.byref(nn)), "ane_load")
            self._nn = nn
            self._dev._models.add(self)
            self.inputs = self._bind(meta["inputs"], out=False)
            self.outputs = self._bind(meta["outputs"], out=True)
        except BaseException:
            self.close()
            raise

    def _bind(self, specs: Sequence[Mapping], out: bool) -> tuple[_Buf, ...]:
        side, kind = ("dst", "outputs") if out else ("src", "inputs")
        lib, nn, proc = self._lib, self._nn, self._proc
        count, size, index, ptr = (
            getattr(lib, f"ane_{side}_{f}") for f in ("count", "size", "index", "ptr")
        )
        n = _check(count(nn, proc), f"the {kind}' count")
        indices = [_check(index(nn, proc, i), "a buffer's index") for i in range(n)]
        bufs = []
        for s, i in zip(specs, _assign(specs, indices, kind), strict=True):
            p = ptr(nn, proc, i)
            if not p:
                raise AneError(errno.EIO, f"{s['name']}: no mapping")
            bufs.append(_Buf(s, p, _check(size(nn, proc, i), "a buffer's size")))
        return tuple(bufs)

    def run(self, feeds: Mapping[str, npt.ArrayLike], timeout_ms: int = 0) -> dict[str, np.ndarray]:
        """FEEDS: {input name: array of its shape}. Returns {output name: float16 array}."""
        with self._lock:
            if not self._nn:
                raise ValueError("the model is closed")
            unknown = set(feeds) - {b.name for b in self.inputs}
            if unknown:
                raise ValueError(f"the model has no input {sorted(unknown)[0]!r}")
            for b in self.inputs:
                b.write(feeds[b.name])
            _check(self._lib.ane_run(self._nn, self._proc, timeout_ms), "ane_run")
            return {b.name: b.read() for b in self.outputs}

    def close(self) -> None:
        """Unload the program, and close the device if it is the Model's own. Idempotent."""
        with self._lock:
            self.inputs = self.outputs = ()
            if self._nn:
                self._lib.ane_free(self._nn)
                self._nn = None
        dev, self._dev = self._dev, None
        if self._own and dev:
            dev.close()

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        if hasattr(self, "_lock"):
            self.close()
