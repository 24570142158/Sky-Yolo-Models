"""Run with python -B test_convert.py. Fixtures are read-only and optional."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx

from convert import FILENAME, build_rgb, constants, convert, resize_constants, shape

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "sky.onnx"
if not ORIGINAL.is_file():
    ORIGINAL = ROOT.parent / "framework/modules/yolo/sky.onnx"
LEGACY = ROOT / "sky-v1.0.0.onnx"
if not LEGACY.is_file():
    LEGACY = ROOT.parent / "yolo/sky.onnx"


class ConversionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "中文 路径" / FILENAME
        self.enterContext(redirect_stdout(StringIO()))

    def test_renamed_shapes_and_shared_grid(self):
        # These inputs use arbitrary names, without relying on a local checkpoint.
        expected = constants(1280)
        weights = [onnx.numpy_helper.from_array(value, "new_" + role)
                   for role, value in expected.items()]
        node = onnx.helper.make_node
        nodes = [
            node("Reshape", ["qkv", "new_tokens"], ["q"], name="/attn/Reshape"),
            node("Reshape", ["q", "new_spatial"], ["features"], name="/attn/Reshape_1"),
            node("Sub", ["new_grid", "left"], ["lo"]),
            node("Add", ["right", "new_grid"], ["hi"]),
            node("Mul", ["boxes", "new_strides"], ["out"]),
        ]
        graph = onnx.helper.make_graph(nodes, "shared", [], [], initializer=weights)
        resize_constants(graph)
        result = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
        for role, value in constants(768).items():
            np.testing.assert_array_equal(result["new_" + role], value)

    @unittest.skipUnless(ORIGINAL.is_file(), "需要原版 sky.onnx")
    def test_reference_and_protection(self):
        before = ORIGINAL.read_bytes()
        convert(ORIGINAL, self.output)
        data = self.output.read_bytes()
        if sha256(before).hexdigest() == "5eadb9137a0330122f72cb34c6de7d72157f9dc484a02931b3cf5fb213cc51e8":
            self.assertEqual(sha256(data).hexdigest(),
                             "8d6fa6f6d5e5fbad661ad0947563013516c741a92670f266cd083946c8198416")
        convert(ORIGINAL, self.output)
        self.assertEqual(self.output.read_bytes(), data)
        with self.assertRaises(ValueError):
            convert(self.output, self.output.with_name("twice.onnx"))
        copy = self.output.with_name("copy.onnx")
        copy.write_bytes(before)
        with self.assertRaises(ValueError):
            convert(copy, copy)
        self.assertEqual(copy.read_bytes(), before)
        self.output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            convert(ORIGINAL, self.output)
        self.assertEqual(self.output.read_bytes(), b"keep")

    @unittest.skipUnless(ORIGINAL.is_file(), "需要原版 sky.onnx")
    def test_invalid_constants(self):
        model = onnx.load(ORIGINAL)
        item = next(t for t in model.graph.initializer if list(t.dims) == [1, 33600])
        item.ClearField("raw_data")
        item.dims[:] = [1]
        item.int32_data.append(0)
        with self.assertRaisesRegex(ValueError, "网格常量"):
            build_rgb(model)

    @unittest.skipUnless(LEGACY.is_file(), "需要旧版模型")
    def test_six_classes(self):
        if sha256(LEGACY.read_bytes()).hexdigest() != "9277f27fc17fa0ca4284190e0e03027b1f73a5a72de0b5b971675ab0f2063a56":
            self.skipTest("当前文件不是 v1.0.0")
        convert(LEGACY, self.output)
        g = onnx.load(self.output).graph
        self.assertEqual(shape(g.input[0]), [1, 720, 1280, 3])
        self.assertEqual(shape(g.output[0]), [1, 10, 20160])


if __name__ == "__main__":
    unittest.main(verbosity=2)
