# SPDX-License-Identifier: LGPL-2.1-or-later
"""The Python wrapper's tests: python3 test/test_ane.py [MODEL_DIR...].

A MODEL_DIR holds model.hwx and its model.json; the first one given is used. Without an apple-ane
node, or without a MODEL_DIR, only the checks that need neither run.
"""

import copy
import errno
import json
import os
import re
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import ane

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = None


def fds():
    return len(os.listdir("/proc/self/fd"))


class NoDevice(unittest.TestCase):
    def test_not_ane(self):
        with self.assertRaises(ane.AneError) as c:
            ane.Device("/dev/null")
        self.assertEqual(c.exception.errno, errno.ENODEV)

    def test_missing(self):
        with self.assertRaises(ane.AneError) as c:
            ane.Device("/nonexistent/accel0")
        self.assertEqual(c.exception.errno, errno.ENOENT)

    def test_format(self):
        with self.assertRaisesRegex(ValueError, "format"):
            ane.Model("/nonexistent.hwx", {"format": "other", "inputs": [], "outputs": []})

    def test_version(self):
        with open(os.path.join(HERE, "..", "ane.h")) as f:
            (version,) = re.findall(r'#define ANE_VERSION "(.*)"', f.read())
        self.assertEqual(ane.__version__, version)

    def test_assign(self):
        specs = [{"name": "a"}, {"name": "b", "index": 9}, {"name": "c"}]
        self.assertEqual(ane._assign(specs, [2, 5, 9], "inputs"), [0, 2, 1])
        self.assertEqual(ane._assign(specs[:1], [4], "inputs"), [0])
        with self.assertRaisesRegex(ValueError, "has 2 inputs, the metadata 3"):
            ane._assign(specs, [2, 9], "inputs")
        with self.assertRaisesRegex(ValueError, "index 9"):
            ane._assign(specs, [2, 5, 7], "inputs")
        with self.assertRaisesRegex(ValueError, "twice"):
            ane._assign([{"name": "a", "index": 5}, {"name": "b", "index": 5}], [2, 5], "inputs")

    def test_layout(self):
        self.assertEqual(ane._layout("x", (16, 32, 32), 16 * 32 * 64), (512, 32, 64))
        self.assertEqual(ane._layout("x", (3,), 16384), (1, 3, 64))
        self.assertEqual(ane._layout("x", (16, 65, 65), 13 * 16384), (1040, 65, 192))
        self.assertEqual(ane._layout("x", (1, 32, 59, 33), 15 * 16384), (1888, 33, 128))
        for shape, size, msg in [
            ((), 16384, "shape"),
            ((2, 0), 16384, "shape"),
            ((3, 7, 1000003), 16384, "rows"),
            ((2, 9000), 16384, "rows"),  # the rows do not fit
            ((16, 32, 32), 3 * 16384, "rows"),  # a whole page is left over
            ((257, 8), 16384, "rows"),  # 64 bytes too few
        ]:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, msg):
                ane._layout("x", shape, size)

    def test_rows_of_whole_pages(self):
        """A buffer's last page may go on past its last row."""
        raw = np.zeros(13 * 16384, np.uint8)
        x = np.arange(16 * 65 * 65).reshape(16, 65, 65) % 1000
        b = ane._Buf({"name": "x", "shape": x.shape}, raw.ctypes.data, raw.size)
        b.write(x)
        np.testing.assert_array_equal(b.read(), x)
        np.testing.assert_array_equal(raw[:130].view(np.float16), x[0, 0])
        np.testing.assert_array_equal(raw[192:322].view(np.float16), x[0, 1])


class WithModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL:
            raise unittest.SkipTest("no MODEL_DIR given")
        try:
            ane.Device().close()
        except OSError as e:
            raise unittest.SkipTest(f"no usable apple-ane node: {e}") from e
        cls.hwx = os.path.join(MODEL, "model.hwx")
        with open(os.path.join(MODEL, "model.json")) as f:
            cls.meta = json.load(f)
        rng = np.random.default_rng(1)
        cls.feeds = {
            s["name"]: rng.uniform(-1, 1, s["shape"]).astype(np.float32) for s in cls.meta["inputs"]
        }
        with ane.Model(cls.hwx, cls.meta) as m:
            cls.ref = m.run(cls.feeds)

    def same(self, out):
        self.assertEqual(out.keys(), self.ref.keys())
        for s in self.meta["outputs"]:
            v = out[s["name"]]
            self.assertEqual(v.dtype, np.float16)
            self.assertEqual(v.shape, tuple(s["shape"]))
            np.testing.assert_array_equal(v, self.ref[s["name"]])

    def matches(self, out):
        return all(np.array_equal(v, self.ref[k]) for k, v in out.items())

    def test_rerun(self):
        with ane.Model(self.hwx, self.meta) as m:
            self.same(m.run(self.feeds))
            self.same(m.run(self.feeds))

    def test_meta_path(self):
        with ane.Model(self.hwx, os.path.join(MODEL, "model.json")) as m:
            self.same(m.run(self.feeds))

    def test_outputs_follow_inputs(self):
        with ane.Model(self.hwx, self.meta) as m:
            out = m.run({k: -v for k, v in self.feeds.items()})
        self.assertFalse(self.matches(out))

    def test_feed_errors(self):
        name = self.meta["inputs"][0]["name"]
        with ane.Model(self.hwx, self.meta) as m:
            with self.assertRaisesRegex(ValueError, "shape"):
                m.run({**self.feeds, name: np.zeros((1, *self.feeds[name].shape), np.float32)})
            with self.assertRaisesRegex(ValueError, "no input"):
                m.run({**self.feeds, "nonesuch": 0})
            with self.assertRaises(KeyError):
                m.run({})
            self.same(m.run(self.feeds))

    def test_meta_errors(self):
        def edited(edit):
            m = copy.deepcopy(self.meta)
            edit(m)
            return m

        cases = [
            (lambda m: m["inputs"].append(dict(m["inputs"][0], name="extra")), "has"),
            (lambda m: m["outputs"][0].update(index=10**6), "index"),
            (lambda m: m["outputs"][0].update(shape=[3, 7, 1000003]), "rows"),
            (lambda m: m["outputs"][0].update(shape=[]), "shape"),
        ]
        n0 = fds()
        for edit, msg in cases:
            with self.assertRaisesRegex(ValueError, msg):
                ane.Model(self.hwx, edited(edit))
        self.assertEqual(fds(), n0, "a failed Model leaks no descriptor")

    def test_load_error_closes_device(self):
        n0 = fds()
        try:
            ane.Model("/nonexistent.hwx", self.meta)
        except ane.AneError as e:
            err = e  # its traceback holds the Model
        else:
            self.fail("a missing program loaded")
        self.assertEqual(err.errno, errno.ENOENT)
        self.assertEqual(fds(), n0, "a Model whose load failed closes its own Device at once")

    def test_close(self):
        m = ane.Model(self.hwx, self.meta)
        m.close()
        m.close()
        with self.assertRaisesRegex(ValueError, "closed"):
            m.run(self.feeds)

    def test_shared_device(self):
        with ane.Device() as d:
            a, b = ane.Model(self.hwx, self.meta, d), ane.Model(self.hwx, self.meta, d)
            self.same(a.run(self.feeds))
            self.same(b.run(self.feeds))
            b.close()
            self.same(a.run(self.feeds))
        with self.assertRaisesRegex(ValueError, "closed"):
            a.run(self.feeds)
        with self.assertRaisesRegex(ValueError, "closed"):
            ane.Model(self.hwx, self.meta, d)

    def test_threads(self):
        errs = []

        def work(m):
            try:
                for _ in range(30):
                    out = m.run(self.feeds)
                    if not self.matches(out):
                        errs.append("mismatch")
            except Exception as e:  # a thread's failure is the test's
                errs.append(repr(e))

        with ane.Device() as d:
            ms = [ane.Model(self.hwx, self.meta, d) for _ in range(3)]
            ts = [threading.Thread(target=work, args=(m,)) for m in (*ms, ms[0])]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        self.assertEqual(errs, [])

    def test_cycles(self):
        n0 = fds()
        for _ in range(50):
            with ane.Model(self.hwx, self.meta) as m:
                m.run(self.feeds)
        for _ in range(20):
            ane.Model(self.hwx, self.meta).run(self.feeds)  # closed by the collector
        self.assertEqual(fds(), n0)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        MODEL = sys.argv.pop(1)
        del sys.argv[1:]
    unittest.main(verbosity=2)
