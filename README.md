# libane

The Apple Neural Engine (ANE) on Linux: a small C library over the `apple-ane` accel driver, a Python (numpy) wrapper and an ONNX Runtime execution provider. It loads a program that Apple's compiler built for the engine, maps the program's buffers and runs it.

## Requirements

- The M3 family's Neural Engine (H15) and a kernel with the `apple-ane` driver, which makes `/dev/accel/accelN`: my kernel fork ([hitori-chan/linux](https://github.com/hitori-chan/linux), branch `m3-wip`), packaged as `linux-asahi` r224 or later in [my package repository](https://github.com/hitori-chan/PKGBUILDs), with a device tree that gives the engine its own IOMMUs.
- For an ordinary user: the driver's `user_programs` parameter (on by default), which lets a user load programs because the engine's memory access is confined to the caller's own buffers, and read-write access to the node (systemd's udev rules make accel nodes `0666`). Without the confinement, loading a program needs `CAP_SYS_ADMIN`.
- A program: a `.hwx`. [`anecc`](#programs-from-onnx-anecc) compiles ONNX models to programs here; [`anehwx`](#programs-from-coreml-anehwx) has Apple's compiler build one from a CoreML model on macOS.
- To build: a C compiler, `make` and the kernel's uAPI headers (`linux-api-headers`); numpy for the Python wrapper; ONNX Runtime's C headers (1.24 or later) for the provider.

## Build and install

```
$ make
# make install PREFIX=/usr
```

This installs `libane.so.0`, `libane.a`, the header `ane.h` and `libane.pc`. The Python modules are the wrapper `python/ane.py` and the compiler `python/anecc/`: copy them onto Python's path. The Arch packages are `libane`, `python-ane` and `onnxruntime-ep-ane`.

## C

```c
#include <ane.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
	struct ane *dev;
	struct ane_nn *nn;
	int r;

	r = ane_open(&dev, NULL);
	if (r) {
		fprintf(stderr, "ane_open: %s\n", strerror(-r));
		return 1;
	}
	r = ane_load(dev, "model.hwx", &nn);
	if (r) {
		fprintf(stderr, "ane_load: %s\n", strerror(-r));
		ane_close(dev);
		return 1;
	}
	printf("%d inputs, %d outputs\n", ane_src_count(nn, 0), ane_dst_count(nn, 0));
	/* write input 0 in the engine's layout (below), run procedure 0, read output 0 */
	memset(ane_src_ptr(nn, 0, 0), 0, ane_src_size(nn, 0, 0));
	r = ane_run(nn, 0, 0);
	if (!r) {
		const unsigned short *y = ane_dst_ptr(nn, 0, 0);

		printf("y[0] = 0x%04x (float16)\n", y[0]);
	}
	ane_free(nn);
	ane_close(dev);
	return r ? 1 : 0;
}
```

```
$ cc example.c $(pkg-config --cflags --libs libane)
```

| Call | What it does |
|---|---|
| `ane_open(&dev, node)` | opens `node`, or with `NULL` `$ANE_DEVICE`, or else the first `apple-ane` node |
| `ane_load(dev, path, &nn)`, `ane_load_mem(dev, buf, size, &nn)` | loads a `.hwx` |
| `ane_procs(nn)` | its procedure count |
| `ane_src_count`, `ane_dst_count` | a procedure's inputs and outputs |
| `ane_src_size`, `ane_dst_size`, `ane_src_index`, `ane_dst_index` | a buffer's bytes and its index in the program |
| `ane_src_ptr`, `ane_dst_ptr` | a buffer's mapping |
| `ane_send`, `ane_read` | a copy into an input, out of an output |
| `ane_run(nn, proc, timeout_ms)` | runs a procedure once and waits for it |
| `ane_free(nn)`, `ane_close(dev)` | unloads, closes |

The inputs and outputs of a procedure are numbered from 0 in the order of their index in the program. The library maps every buffer a procedure binds, intermediates included, at the procedure's first use. Errors are negative errno values; `ane.h` lists them and states what may be shared between threads.

## Python

```python
import numpy as np
import ane

with ane.Model("model.hwx", "model.json") as m:
    y = m.run({"x": np.zeros((16, 32, 32), np.float32)})["y"]   # a float16 array
```

`Model` takes the program and its metadata, a JSON file or a dict that names the inputs and outputs and gives their shapes:

```json
{"format": "ane-meta-1",
 "inputs":  [{"name": "x", "shape": [16, 32, 32], "dtype": "float32"}],
 "outputs": [{"name": "y", "shape": [16, 32, 32], "dtype": "float16"}]}
```

The names pair with the procedure's inputs and outputs in the order of their index in the program, or by an `"index"` key giving that index. The shapes are the CoreML model's. `anehwx` writes this file beside the `.hwx`; it can be written by hand.

Several `Model`s can share one `ane.Device()`. A `Model`'s runs are serialised; separate `Model`s run concurrently. `$ANE_LIB` names the shared library when it is not installed or beside `python/`.

## Programs from ONNX: anecc

`anecc` compiles an ONNX model for the M3 family's engine (H15), with no macOS. It needs Python's `onnx`.

```sh
$ python3 -m anecc net.onnx net-ane.onnx
$ python3 -m anecc -v net.onnx net-ane.onnx   # where each node goes, and why
$ python3 -m anecc -a net.onnx net-ane.onnx   # all the engine can do, where the CPU is faster too
```

The result is an ONNX model whose `EPContext` nodes hold the programs, for the [provider](#onnx-runtime); every other node stays for ONNX Runtime's CPU. In Python: `model, report = anecc.convert(onnx.load("net.onnx"))`.

The engine takes, for one item a batch (an open batch size becomes 1) and shapes known in advance:

- `Conv` with a square odd kernel up to 7, stride 1 or 2, pads up to half the kernel, one group or depthwise; the `BatchNormalization` and the `Relu` or `Clip` after it go with it.
- `Add`, `Sub`, `Mul`, `Max` and `Min` of two tensors of one shape; `Relu` and `Clip`.
- `MaxPool` and `AveragePool` with a window up to 5 and a stride up to 2, the unit's own limits; an average of a whole 3×3, 5×5 or 7×7 image, `GlobalAveragePool` too.
- `Concat` of channels, which costs nothing where its parts are made by the engine.

It computes in float16. A program goes to the engine only where that takes less time than ONNX Runtime's CPU, by a rule measured on an M3 Max (`anecc/cost.py`): a call costs about 1 ms, so whole networks and large convolutions pay, a small layer alone does not. One with more weights than the driver takes at once (32 MiB) becomes several.

On an M3 Max, a call through ONNX Runtime against its CPU provider, with the machine quiet and with the memory and the fabric held up by another load, and the largest error as a part of the answer's range:

| Network (ONNX model zoo) | CPU | Engine, quiet | Engine, held up | Error |
|---|---|---|---|---|
| ResNet-18 v1 | 9.2 ms | 2.1 ms | 1.8 ms | 0.13 % |
| SqueezeNet 1.1 | 2.2 ms | 1.7 ms | 1.2 ms | 0.12 % |
| super-resolution-10 | 13.5 ms | 8.2 ms | 3.2 ms | 0.08 % |

These are medians; five blocks of calls spread by up to 0.1 ms, SqueezeNet's on the CPU and on a quiet engine by 0.7 and 0.4 ms.

`anecc.engine` writes a program from steps, without ONNX.

## Programs from CoreML: anehwx

`macos/anehwx.m` compiles a CoreML model for the engine on macOS, as an ordinary user, with no change to the system:

```
% clang -fobjc-arc -O2 -o anehwx anehwx.m -framework Foundation -framework CoreML
% ./anehwx model.mlmodel h15g out
```

`out/` then holds `model.hwx`, its metadata `model.json`, and CoreML's outputs on the CPU and on the engine for one fixed input (`in.bin`, `out-cpu.bin`, `out-ane.bin`, float32) to compare libane's with. `h15g` is the M3 Max's engine. The compiler is one of macOS's private frameworks, reached at run time.

## ONNX Runtime

`ort/` holds a plugin execution provider for ONNX Runtime 1.24 or later, `libonnxruntime_ane.so`, with libane built into it. It runs an ONNX model whose node is a program for the engine: an `EPContext` node (domain `com.microsoft`) with `source` set to `ane`. It runs no other operator and does not compile; ONNX Runtime runs the rest of a model on another provider.

```
$ make ort                                        # ORT_INC=... where onnxruntime_c_api.h is
# make install-ort PREFIX=/usr                    # /usr/lib/libonnxruntime_ane.so
$ ort/ane-epctx.py out                            # out/model_ctx.onnx beside out/model.hwx
$ ort/ane-epctx.py out out/embedded.onnx --embed  # the program inside the model
```

`ane-epctx.py` writes the model from `anehwx`'s output: one `EPContext` node with the inputs and outputs of `model.json`, typed `float32` (or `float16` with `--float16`). The program is a path relative to the model's directory (`embed_mode` 0), or with `--embed` its bytes are in the node. The node's inputs and outputs are the program's, in the order of their buffer index, or as the `ane_src_index` and `ane_dst_index` attributes give (from `model.json`'s `"index"` keys). The engine computes in `float16`; the provider converts `float32` tensors.

```python
import onnxruntime as ort

ort.register_execution_provider_library("ane", "/usr/lib/libonnxruntime_ane.so")
so = ort.SessionOptions()
so.add_provider_for_devices([d for d in ort.get_ep_devices() if d.ep_name == "AneExecutionProvider"], {})
sess = ort.InferenceSession("out/model_ctx.onnx", sess_options=so)
y = sess.run(None, {"x": x})
```

- The provider is `AneExecutionProvider` on an NPU device of its own (vendor ID `0x106B`), as ONNX Runtime finds accel nodes by a PCI identity the engine has not. It is offered only where `ane_open()` succeeds; ONNX Runtime's `PREFER_NPU` policy picks it too.
- A program named by path is a relative path with no `..`, opened beneath the model's directory: no symlink leads out of it, and it must be a regular file. A model loaded from memory that names its program by path needs the session option `ep.context_file_path`, whose directory then holds it.
- Session options: `ep.AneExecutionProvider.device` (the node) and `ep.AneExecutionProvider.timeout_ms` (a run's, in ms, 3000 by default). A model's nodes are compiled already, so `ep.context_enable` is refused.
- A program's runs are serialised; programs run concurrently. Built against newer headers, the provider still runs on ONNX Runtime 1.24.

## The engine's buffers

The engine computes in float16. An input or output of shape `(…, w)` is `prod(shape[:-1])` rows of `w` float16 values, each row rounded up to 64 bytes and the whole up to a 16 KiB page; the padding is zero on input. The Python wrapper and the provider do this layout; a C caller does it itself.

## Tests and lint

```
$ make check MODELS="conv16 net3"
$ make check SAN=1 MODELS=conv16
$ make check-ort MODELS="out ..."
$ make check-ort SAN=1 MODELS="out ..."
$ make check-anecc
$ make lint
```

A model directory holds a `model.hwx` and its `model.json`. `make check` runs the C tests (`test/test.c`) on each model and the Python tests (`test/test_ane.py`) on the first. Without an `apple-ane` node, or without models, only the checks that need neither run. With them, each program is checked for:

- the API's contracts and errors, refused programs included;
- reruns that match bit for bit;
- recovery from a run that outlasts its timeout;
- load-run-free cycles that leak no descriptor or memory;
- runs from several threads at once.

`make check-ort` tests the provider through `onnxruntime`'s and `onnx`'s Python packages. On each model directory with one input and one output that also holds `anehwx`'s `in.bin` and `out-ane.bin`, each output must equal CoreML's on the engine: the program beside the model and in it, `float16` inputs and outputs, a model from memory, 50 sessions that leak no descriptor, and four threads. On the first model directory, broken models must be refused: a program path that is absolute, holds `..` or leads out of the directory through a symlink, a FIFO, a buffer index the program has not, more inputs than the program's, an omitted input, a bad `timeout_ms` and `ep.context_enable`.

`make check-anecc` converts networks made in the test with `anecc` and compares them with ONNX Runtime's CPU: in a simulator of the programs (`test/anesim.py`), which needs no engine, and on the engine through the provider.

`SAN=1` builds the C tests as `test/test-san` and the provider as `ort/libonnxruntime_ane-san.so`, with AddressSanitizer and UBSan. `make lint` runs clang-format, clang-tidy (`.clang-tidy`; the provider's only where `ORT_INC` holds ONNX Runtime's headers), `ruff format` and `ruff check` (`ruff.toml`).

## Licence

LGPL-2.1-or-later ([LICENSE](LICENSE)), `anehwx` included, so programs under other licences can link the library. `apple_ane_accel.h` is a copy of the driver's uAPI header (GPL-2.0-only WITH Linux-syscall-note). The function names follow those of [ane](https://github.com/eiln/ane), the library for the M1's engine; the code is new.
