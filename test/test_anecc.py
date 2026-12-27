# SPDX-License-Identifier: LGPL-2.1-or-later
"""anecc's tests: python3 test/test_anecc.py (make check-anecc).

Networks made here are converted, and their programs run twice against ONNX Runtime's CPU: in
anesim.py, which needs no engine, and on the engine through the provider ($ANE_ORT_EP, default
ort/libonnxruntime_ane.so) where there is an apple-ane node. Needs onnx and onnxruntime; without
them the tests skip.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

try:
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    onnx = ort = None

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "python"), HERE]
EP = os.environ.get("ANE_ORT_EP") or os.path.join(HERE, "..", "ort", "libonnxruntime_ane.so")
NAME = "AneExecutionProvider"

if onnx:
    import anecc
    from anecc import engine
    from anesim import Sim


class Net:
    """A network of one input x, built node by node; each method returns the new value's name."""

    def __init__(self, c, h, w, seed=1):
        self.r = np.random.default_rng(seed)
        self.nodes, self.init, self.shape = [], [], {"x": (c, h, w)}

    def node(self, kind, srcs, shape, **attrs):
        y = f"v{len(self.nodes)}"
        self.nodes.append(
            helper.make_node(kind, srcs, [y], name=f"{kind}{len(self.nodes)}", **attrs)
        )
        self.shape[y] = shape
        return y

    def weight(self, a):
        name = f"w{len(self.init)}"
        self.init.append(numpy_helper.from_array(np.asarray(a, np.float32), name))
        return name

    def conv(self, x, n, k, s=1, *, depthwise=False, bias=True, pad=None):
        c, h, w = self.shape[x]
        n, each = (c, 1) if depthwise else (n, c)
        p = (k - 1) // 2 if pad is None else pad
        wt = self.r.standard_normal((n, each, k, k)) * (2 / (k * k * each)) ** 0.5
        srcs = [x, self.weight(wt.astype(np.float16))]
        if bias:
            srcs.append(self.weight((self.r.standard_normal(n) * 0.1).astype(np.float16)))
        out = tuple((d + 2 * p - k) // s + 1 for d in (h, w))
        kw = {"kernel_shape": [k, k], "pads": [p] * 4, "strides": [s, s]}
        return self.node("Conv", srcs, (n, *out), group=c if depthwise else 1, **kw)

    def norm(self, x):
        n = self.shape[x][0]
        a = [1 + 0.2 * self.r.random(n), 0.1 * self.r.random(n)]
        a += [0.1 * self.r.random(n), 0.5 + self.r.random(n)]
        return self.node("BatchNormalization", [x, *map(self.weight, a)], self.shape[x])

    def relu(self, x):
        return self.node("Relu", [x], self.shape[x])

    def relu6(self, x):
        return self.node("Clip", [x, self.weight(0.0), self.weight(6.0)], self.shape[x])

    def two(self, kind, a, b):
        return self.node(kind, [a, b], self.shape[a])

    def concat(self, *xs):
        c = sum(self.shape[x][0] for x in xs)
        return self.node("Concat", list(xs), (c, *self.shape[xs[0]][1:]), axis=1)

    def pool(self, x, kind, k, s, p=0, **kw):
        c, h, w = self.shape[x]
        out = tuple((d + 2 * p - k) // s + 1 for d in (h, w))
        kw |= {"kernel_shape": [k, k], "strides": [s, s], "pads": [p] * 4}
        return self.node(kind, [x], (c, *out), **kw)

    def mean(self, x):
        return self.node("GlobalAveragePool", [x], (self.shape[x][0], 1, 1))

    def other(self, x):
        """A node the engine does not do."""
        return self.node("Tanh", [x], self.shape[x])

    def model(self, *outs):
        def value(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, *self.shape[name]])

        g = helper.make_graph(self.nodes, "net", [value("x")], list(map(value, outs)), self.init)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        onnx.checker.check_model(m, full_check=True)
        return m


def chain(shape, *convs):
    """CONVS: (outputs, k, stride), 0 outputs for a depthwise one."""
    n = Net(*shape)
    x = "x"
    for c in convs:
        x = n.relu(n.conv(x, *c, depthwise=c[0] == 0))
    return n.model(x)


def residual():
    n = Net(16, 32, 40)
    a = n.relu(n.norm(n.conv("x", 32, 3, 2, bias=False)))
    b = n.relu(n.norm(n.conv(a, 32, 3, bias=False)))
    b = n.norm(n.conv(b, 32, 3, bias=False))
    return n.model(n.relu(n.two("Add", a, b)))


def fire():
    """Two branches joined, the whole read twice, and an output that a step reads too."""
    n = Net(24, 27, 27)
    a = n.relu(n.conv("x", 16, 1))
    b = n.concat(n.relu(n.conv(a, 32, 1)), n.relu(n.conv(a, 48, 3)))
    c = n.concat(n.pool(b, "MaxPool", 3, 2), n.conv(b, 8, 3, 2, pad=0))
    return n.model(b, c)


def fires():
    """Values that take each other's place in memory, some made two steps before."""
    n = Net(64, 55, 55)
    x = "x"
    for few, many in ((16, 64), (32, 64), (16, 48)):
        a = n.relu(n.conv(x, few, 1))
        x = n.concat(n.relu(n.conv(a, many, 1)), n.relu(n.conv(a, many, 3)))
    return n.model(n.conv(n.pool(x, "MaxPool", 3, 2), 16, 1))


def nested():
    """A part of two wholes, an input as a part, and a whole in a whole."""
    n = Net(5, 20, 24)
    a = n.conv("x", 7, 3)
    b = n.concat(a, "x")
    c = n.concat(b, a, n.relu(a))
    return n.model(n.conv(c, 9, 1), b)


def between():
    """The engine's steps around a node of the CPU's, which a way past it joins again."""
    n = Net(16, 24, 24)
    a = n.relu(n.conv("x", 16, 3))
    b = n.other(a)
    c = n.two("Mul", a, b)
    return n.model(n.relu6(n.conv(c, 8, 3)))


def mobile():
    n = Net(24, 28, 28)
    a = n.relu6(n.norm(n.conv("x", 96, 1, bias=False)))
    b = n.relu6(n.norm(n.conv(a, 0, 3, depthwise=True, bias=False)))
    return n.model(n.two("Add", n.norm(n.conv(b, 24, 1, bias=False)), "x"))


def one(shape, make):
    n = Net(*shape)
    return n.model(make(n))


# name: the model, and the most error, as a part of the answer's range
CASES = {
    "conv3": (lambda: chain((16, 32, 32), (16, 3)), 1e-3),
    "conv1_out": (lambda: one((32, 20, 24), lambda n: n.conv("x", 1, 3)), 1e-3),
    "conv_uneven": (lambda: chain((17, 20, 24), (5, 3), (37, 1)), 1e-3),
    "conv_wide": (lambda: chain((8, 40, 181), (16, 5), (8, 7)), 1e-3),
    "conv_one_wide": (lambda: chain((8, 40, 1), (16, 3)), 1e-3),
    "conv_7x7_map": (lambda: chain((64, 7, 7), (64, 3), (128, 1)), 1e-3),
    "conv_14x14_map": (lambda: chain((64, 14, 14), (64, 3), (128, 1)), 1e-3),
    "stride2": (lambda: chain((16, 33, 45), (32, 3, 2), (32, 1, 2), (16, 5, 2), (16, 7, 2)), 1e-3),
    "stem": (lambda: chain((3, 224, 224), (64, 7, 2)), 1e-3),
    "depthwise": (lambda: chain((40, 30, 30), (0, 5), (0, 3, 2)), 1e-3),
    "split": (lambda: chain((256, 14, 14), (512, 3), (200, 1)), 1e-3),
    "tiles": (lambda: chain((96, 160, 160), (32, 3), (16, 5)), 1e-3),
    "residual": (residual, 2e-3),
    "fire": (fire, 2e-3),
    "fires": (fires, 2e-3),
    "wide": (lambda: chain((1, 224, 224), (64, 5), (64, 3), (32, 3), (9, 3)), 1e-3),
    "nested": (nested, 2e-3),
    "between": (between, 2e-3),
    "mobile": (mobile, 2e-3),
    "add": (lambda: one((16, 32, 32), lambda n: n.two("Add", "x", n.relu("x"))), 1e-3),
    "sub": (lambda: one((7, 37, 53), lambda n: n.two("Sub", "x", n.relu("x"))), 1e-3),
    "mul_relu": (lambda: one((8, 9, 64), lambda n: n.relu(n.two("Mul", "x", n.relu("x")))), 1e-3),
    "max": (lambda: one((8, 16, 100), lambda n: n.two("Max", "x", n.relu6("x"))), 1e-3),
    "min": (lambda: one((8, 16, 7), lambda n: n.two("Min", "x", n.relu6("x"))), 1e-3),
    "add_large": (lambda: one((96, 90, 90), lambda n: n.two("Add", "x", n.relu("x"))), 1e-3),
    "conv1_wide_pass": (lambda: chain((64, 14, 14), (1100, 1), (16, 1)), 1e-3),
    "maxpool": (lambda: one((16, 56, 56), lambda n: n.pool("x", "MaxPool", 3, 2, 1)), 1e-3),
    "maxpool_odd": (lambda: one((9, 27, 55), lambda n: n.pool("x", "MaxPool", 3, 2)), 1e-3),
    "avgpool": (lambda: one((16, 32, 32), lambda n: n.pool("x", "AveragePool", 2, 2)), 2e-3),
    "avgpool_edge": (
        lambda: one((16, 32, 32), lambda n: n.pool("x", "AveragePool", 3, 1, 1)),
        2e-3,
    ),
    "avgpool_all": (
        lambda: one(
            (16, 32, 32), lambda n: n.pool("x", "AveragePool", 3, 1, 1, count_include_pad=1)
        ),
        2e-3,
    ),
    "mean": (lambda: one((64, 7, 7), lambda n: n.mean(n.conv("x", 100, 1))), 2e-3),
    "mean3": (lambda: one((32, 3, 3), lambda n: n.mean("x")), 2e-3),
    "avgpool5_edge": (
        lambda: one((16, 24, 40), lambda n: n.pool("x", "AveragePool", 5, 1, 2)),
        2e-3,
    ),
    "maxpool5": (lambda: one((16, 32, 32), lambda n: n.pool("x", "MaxPool", 5, 2, 2)), 1e-3),
}


def session(model, devices=None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if devices is None:
        return ort.InferenceSession(model.SerializeToString(), so, ["CPUExecutionProvider"])
    so.add_provider_for_devices(devices, {})
    s = ort.InferenceSession(model.SerializeToString(), so)
    s.disable_fallback()
    return s


def simulate(model, x):
    """MODEL's outputs, its programs in the simulator and its other nodes on the CPU."""
    values = {"x": x}
    types = {v.name: v for v in (*model.graph.input, *model.graph.value_info, *model.graph.output)}
    shape = {k: tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for k, v in types.items()}
    for n in model.graph.node:
        if n.op_type == "EPContext":
            code = next(a.s for a in n.attribute if a.name == "ep_cache_context")
            sim = Sim(code)
            with np.errstate(over="ignore"):
                got = sim.run([values[v][0].astype(np.float16) for v in n.input])
            for y, mem in zip(n.output, got, strict=True):
                values[y] = sim.get(mem, shape[y][1:]).astype(np.float32)[None]
            continue
        g = helper.make_graph(
            [n],
            "one",
            [types[v] for v in dict.fromkeys(n.input) if v in values],
            [helper.make_empty_tensor_value_info(y) for y in n.output],
            [t for t in model.graph.initializer if t.name in n.input],
        )
        m = helper.make_model(g, opset_imports=model.opset_import)
        m.ir_version = 9
        out = session(m).run(None, {v: values[v] for v in n.input if v in values})
        values.update(zip(n.output, out, strict=True))
    return [values[o.name] for o in model.graph.output]


def programs(model):
    return [n for n in model.graph.node if n.op_type == "EPContext"]


@unittest.skipUnless(onnx, "no onnx or onnxruntime")
class TestConvert(unittest.TestCase):
    def same(self, name, got, want, most):
        for i, (y, ref) in enumerate(zip(got, want, strict=True)):
            err = float(np.abs(y - ref).max() / max(float(np.ptp(ref)), 1e-6))
            self.assertLessEqual(err, most, f"{name}, output {i}: {err:.3g} of the range")

    def sample(self, model, seed=3):
        shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
        return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)

    def test_simulated(self):
        for name, (make, most) in CASES.items():
            with self.subTest(name):
                model = make()
                got, report = anecc.convert(model, None)
                onnx.checker.check_model(got)
                left = {n.op_type for n in got.graph.node} - {"EPContext"}
                self.assertEqual(left, {"Tanh"} if name == "between" else set(), report)
                self.assertEqual(len(programs(got)), 2 if name == "between" else 1)
                x = self.sample(model)
                want = session(model).run(None, {"x": x})
                self.same(name, simulate(got, x), want, most)
                got, _ = anecc.convert(model, None, l2=False)
                self.same(name, simulate(got, x), want, most)

    def test_random(self):
        """Networks of random steps on values made before."""

        def grow(n, r, have):
            a = have[r.integers(len(have))]
            like = [v for v in have if n.shape[v] == n.shape[a]]
            b = like[r.integers(len(like))]
            make = (
                lambda: n.conv(a, int(r.integers(1, 40)), int(r.choice([1, 3, 5]))),
                lambda: n.relu6(n.conv(a, int(r.integers(1, 40)), 3)),
                lambda: n.relu(a),
                lambda: n.two("Add", a, b),
                lambda: n.two("Max", a, b),
                lambda: n.concat(a, b),
                lambda: n.pool(a, "MaxPool", 3, 1, 1),
                lambda: n.other(a),
            )
            return make[r.integers(len(make))]()

        for seed in range(int(os.environ.get("ANECC_RANDOM", "12"))):
            with self.subTest(seed=seed):
                r = np.random.default_rng(seed)
                n = Net(int(r.integers(1, 20)), 16, int(r.integers(8, 40)), seed)
                have = ["x"]
                for _ in range(10):
                    have.append(grow(n, r, have))
                read = {x for m in n.nodes for x in m.input}
                model = n.model(*[v for v in have[1:] if v not in read or r.random() < 0.2])
                got, _ = anecc.convert(model, None)
                x = self.sample(model, seed)
                self.same(seed, simulate(got, x), session(model).run(None, {"x": x}), 1e-2)

    def test_stays(self):
        """What the engine cannot do stays, with its reason."""

        def why(model):
            got, report = anecc.convert(model, None)
            self.assertFalse(programs(got))
            self.assertEqual(
                [n.SerializeToString() for n in got.graph.node],
                [n.SerializeToString() for n in model.graph.node],
            )
            return report[0]["why"]

        self.assertIn("kernel", why(one((8, 32, 32), lambda n: n.conv("x", 8, 9))))
        self.assertIn("pads", why(one((8, 32, 32), lambda n: n.conv("x", 8, 3, pad=2))))
        self.assertIn("pool", why(one((8, 64, 64), lambda n: n.pool("x", "MaxPool", 7, 1))))
        self.assertIn("pool", why(one((8, 66, 66), lambda n: n.pool("x", "MaxPool", 3, 3))))
        self.assertIn("pool", why(one((8, 13, 13), lambda n: n.mean("x"))))
        m = chain((8, 32, 32), (8, 3))
        m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
        del m.graph.output[0].type.tensor_type.shape.dim[:]
        self.assertIn("shape", why(m))
        m = one((8, 32, 32), lambda n: n.conv("x", 8, 3))
        m.graph.initializer[0].CopyFrom(
            numpy_helper.from_array(np.full((8, 8, 3, 3), 1e6, np.float32), "w0")
        )
        self.assertIn("float16", why(m))
        n = Net(8, 32, 32)
        a = n.conv("x", 8, 3)
        self.assertIn("inputs and outputs", why(n.model(*[n.relu(a) for _ in range(60)])))

    def test_names(self):
        """A value of the model named as a copy's might be is not taken for it."""
        n = Net(8, 32, 32)
        both = n.concat("x", "x")
        model = n.model(n.conv(n.conv(both, 24, 3, 2), 8, 1), both)
        for new in (f"{both}/0", f"{both}/out"):
            m = onnx.ModelProto()
            m.CopyFrom(model)
            m.graph.node[1].output[0] = m.graph.node[2].input[0] = new
            x = self.sample(m, 0)
            got, _ = anecc.convert(m, None)
            self.assertEqual(len(programs(got)), 1)
            self.same(new, simulate(got, x), session(m).run(None, {"x": x}), 2e-3)

    def test_old_file(self):
        """Weights as inputs too, an open batch, and a Dropout on the way."""
        n = Net(8, 7, 7)
        a = n.relu(n.conv("x", 16, 3))
        a = n.node("Dropout", [a], n.shape[a])
        m = n.model(n.pool(a, "AveragePool", 7, 7))
        want = session(m).run(None, {"x": self.sample(m)})
        x = self.sample(m)
        for t in m.graph.initializer:
            m.graph.input.append(helper.make_tensor_value_info(t.name, t.data_type, t.dims))
        for v in (m.graph.input[0], m.graph.output[0]):
            v.type.tensor_type.shape.dim[0].dim_param = "N"
        m.ir_version = 3
        got, _ = anecc.convert(m, None)
        self.assertEqual([k.op_type for k in got.graph.node], ["EPContext"])
        for v in (got.graph.input[0], got.graph.output[0]):  # the provider reads the shapes there
            self.assertEqual(v.type.tensor_type.shape.dim[0].dim_value, 1)
        self.same("old", simulate(got, x), want, 2e-3)

    def test_command(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "in.onnx"), os.path.join(d, "out.onnx")
            onnx.save(residual(), src)
            env = os.environ | {"PYTHONPATH": os.path.join(HERE, "..", "python")}

            def run(*args):
                cmd = [sys.executable, "-m", "anecc", *args]
                return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

            r = run("-a", "-v", src, dst)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            self.assertIn("10 of 10 nodes of the engine's kinds in 1 programs", r.stdout)
            self.assertEqual(len(programs(onnx.load(dst))), 1)
            with open(os.path.join(d, "noise.onnx"), "wb") as f:
                f.write(b"\x08\xff not a model")
            for name in ("none.onnx", "noise.onnx"):
                r = run(os.path.join(d, name), dst)
                self.assertEqual(r.returncode, 1)
                self.assertIn(name, r.stderr)
                self.assertNotIn("Traceback", r.stderr)

    def test_rule(self):
        """By default a program goes to the engine only where that is faster."""
        small, large = chain((64, 28, 28), (64, 1)), chain((64, 112, 112), *[(64, 3)] * 6)
        got, report = anecc.convert(small)
        self.assertFalse(programs(got))
        self.assertIn("the CPU is faster", report[0]["why"])
        self.assertEqual(len(programs(anecc.convert(large)[0])), 1)

    def test_cut(self):
        """Weights past what the driver takes at once make several programs, one after another."""
        n = Net(32, 12, 12)
        a = n.relu(n.conv("x", 32, 3))
        b = n.concat(n.conv(a, 32, 3), n.conv(a, 32, 3))
        model = n.model(n.conv(n.two("Add", b, b), 16, 3), a)
        x = self.sample(model, 0)
        with mock.patch.object(anecc.graph, "MAX_WEIGHTS", 40000):
            got, _ = anecc.convert(model, None)
        self.assertEqual(len(programs(got)), 2)
        self.same("cut", simulate(got, x), session(model).run(None, {"x": x}), 2e-3)
        with mock.patch.object(engine, "MAX_BYTES", 40000):
            got, report = anecc.convert(model, None)
        self.assertFalse(programs(got))
        self.assertIn("more than the driver takes", report[0]["why"])

    def test_wanted(self):
        """The caller's rule keeps a program from the engine."""
        got, report = anecc.convert(residual(), lambda g, items: "not today")
        self.assertFalse(programs(got))
        self.assertEqual({r["why"] for r in report}, {"not today"})

    def test_engine_limits(self):
        t = engine.Tensor
        w = np.zeros((16, 16, 3, 3), np.float16)
        ok = engine.Step(engine.Conv(w, pad=(1, 1)), [t(16, 8, 8)], t(16, 8, 8))
        self.assertEqual(len(engine.plan(ok)), 1)
        for op, src, dst in (
            (engine.Conv(w, stride=3), t(16, 8, 8), t(16, 8, 8)),
            (engine.Conv(w), t(8, 8, 8), t(16, 8, 8)),
            (engine.Pool(engine.POOL_MAX, (6, 6), (1, 1)), t(16, 16, 16), t(16, 11, 11)),
            (engine.Pool(engine.POOL_MAX, (3, 3), (1, 1), (1, 1)), t(16, 1, 16), t(16, 1, 16)),
            (engine.Conv(np.zeros((1, 40000, 1, 1))), t(40000, 8, 8), t(1, 8, 8)),
            (engine.Conv(np.zeros((16, 2, 3, 3))), t(2, 9, 0x8000), t(16, 9, 0x8000)),
        ):
            with self.assertRaises(engine.UnfitError):
                engine.plan(engine.Step(op, [src], dst))
        # a schedule given: past the L2, past the image, and one whose rows the FIFO would cut
        w = np.zeros((64, 64, 3, 3), np.float16)
        large = t(64, 224, 224)
        for choice in (engine.Choice(4, 224), engine.Choice(4, 225), engine.Choice(8, 16)):
            with self.assertRaises(engine.UnfitError):
                engine.plan(engine.Step(engine.Conv(w, pad=(1, 1)), [large], large, choice))

    def test_order(self):
        """A step that may run into the ones before it is refused: with waits only for progress,
        as 0x20 is, and with none."""
        model = fires()
        x = self.sample(model, 0)
        for wait in (0x20 << 24, 0):
            with (
                mock.patch.multiple(engine, WAIT_LAST=wait, L2_MARKS=0),
                self.assertRaisesRegex(AssertionError, "may still use"),
            ):
                simulate(anecc.convert(model, None, l2=False)[0], x)


@unittest.skipUnless(onnx and os.path.exists(EP), "no onnxruntime or no provider built")
class TestEngine(TestConvert):
    """The same networks on the engine."""

    test_random = test_stays = test_old_file = test_command = None
    test_wanted = test_engine_limits = test_order = test_rule = test_cut = None

    @classmethod
    def setUpClass(cls):
        ort.register_execution_provider_library(NAME, EP)
        cls.devices = [d for d in ort.get_ep_devices() if d.ep_name == NAME]
        if not cls.devices:
            raise unittest.SkipTest("no apple-ane device")

    def test_simulated(self):
        failed = ""  # the network that got no answer: after a hang no other result says anything
        for name, (make, most) in CASES.items():
            if failed:
                self.fail(f"{failed} got no answer: {name} and the rest not run")
            with self.subTest(name):
                model = make()
                off = session(model)
                on = [
                    session(anecc.convert(model, None, l2=l2)[0], self.devices)
                    for l2 in (True, False)
                ]
                for seed in range(3):
                    x = {"x": self.sample(model, seed)}
                    want = off.run(None, x)
                    for s in on:
                        failed = name
                        y = s.run(None, x)
                        failed = ""
                        self.same(name, y, want, most)


if __name__ == "__main__":
    unittest.main()
