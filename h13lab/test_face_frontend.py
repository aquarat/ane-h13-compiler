"""Set BUFFALO_L_DIR to a local immich-app/buffalo_l tree for the pinned model tests."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from face_frontend import prepare_face_graph


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def model(nodes, params, shape, outputs, opset=11):
    tensors = [numpy_helper.from_array(np.asarray(v, np.float32), k) for k, v in params.items()]
    graph = helper.make_graph(nodes, "source", [value("x", shape)],
                              [value(k, s) for k, s in outputs], tensors)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


def run(graph, x, outputs=None):
    # Disable ORT's own Conv+BN folding to keep the oracle independent.
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return sess.run(outputs, {graph.graph.input[0].name: x})


class FaceFrontend(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1203)
        self.shape = (1, 4, 7, 9)
        self.features = (1, 6, 4, 5)
        self.x = self.rng.normal(size=self.shape).astype(np.float32)
        self.params = dict(
            w=self.rng.normal(size=(6, 2, 3, 3)), b=self.rng.normal(size=6),
            gamma=[-2, 0, .5, 1, -3, 1.5], beta=self.rng.normal(size=6),
            mu=self.rng.normal(size=6), var=[0, .1, .2, 1, 2, 3],
        )

    def conv_bn(self, bias=True, branch=False):
        conv = helper.make_node("Conv", ["x", "w"] + (["b"] if bias else []), ["c"],
                                group=2, strides=[2, 2], pads=[1] * 4)
        bn = helper.make_node("BatchNormalization", ["c", "gamma", "beta", "mu", "var"], ["y"],
                              epsilon=.125)
        nodes = [conv, bn]
        if branch:
            nodes.append(helper.make_node("Add", ["c", "y"], ["z"]))
        return model(nodes, self.params, self.shape, [("z" if branch else "y", self.features)])

    def test_fold_grouped_conv_bn(self):
        for bias in (False, True):
            with self.subTest(bias=bias):
                src = self.conv_bn(bias)
                original = src.SerializeToString()
                prepared = prepare_face_graph(src, self.shape)
                self.assertEqual(src.SerializeToString(), original)
                conv, = prepared.graph.node
                self.assertEqual(conv.op_type, "Conv")
                self.assertEqual(list(conv.output), ["y"])
                self.assertEqual(len(conv.input), 3)
                weights = {v.name: numpy_helper.to_array(v) for v in prepared.graph.initializer}
                gain = np.array(self.params["gamma"]) / np.sqrt(np.array(self.params["var"]) + .125)
                np.testing.assert_allclose(weights[conv.input[1]], self.params["w"] * gain[:, None, None, None],
                                           rtol=2e-6)
                expected_b = (self.params["b"] * bias - self.params["mu"]) * gain + self.params["beta"]
                np.testing.assert_allclose(weights[conv.input[2]], expected_b, rtol=2e-6)
                got, = run(prepared, self.x)
                self.assertEqual(got.shape, self.features)
                np.testing.assert_allclose(got, run(src, self.x)[0], rtol=2e-5, atol=5e-6)

    def test_preserve_branch_and_requested_intermediate(self):
        src = self.conv_bn(branch=True)
        prepared = prepare_face_graph(src, self.shape, outputs=["c", "z"])
        self.assertEqual([n.op_type for n in prepared.graph.node], ["Conv", "Conv", "Add"])
        first, combined = run(prepared, self.x)
        np.testing.assert_allclose(combined, run(src, self.x)[0], rtol=2e-5, atol=5e-6)
        single = self.conv_bn()
        single.graph.output.extend([value("c", self.features)])
        prepared = prepare_face_graph(single, self.shape)
        y, c = run(prepared, self.x)
        want_y, want_c = run(single, self.x)
        np.testing.assert_array_equal(first, want_c)
        np.testing.assert_array_equal(c, want_c)
        np.testing.assert_allclose(y, want_y, rtol=2e-5, atol=5e-6)

    def test_prelu_semantics(self):
        slope = np.array([-.31140062, .8874317, 0, 1.75], np.float32)
        slopes = (slope.reshape(4, 1, 1), slope.reshape(1, 4, 1, 1), np.float32(-2),
                  np.array([1.5], np.float32))
        for s in slopes:
            with self.subTest(shape=s.shape):
                node = helper.make_node("PRelu", ["x", "s"], ["y"])
                src = model([node], {"s": s}, self.shape, [("y", self.shape)])
                y, = run(prepare_face_graph(src, self.shape), self.x)
                np.testing.assert_array_equal(y, np.where(self.x < 0, self.x * s, self.x))
                np.testing.assert_array_equal(y, run(src, self.x)[0])

    def test_standalone_bn_before_padded_conv(self):
        # Matches the recognition residual branch: the zero pad is applied
        # *after* BN. Moving a channel offset across this pad changes corners.
        bn = helper.make_node("BatchNormalization", ["x", "g", "b", "m", "v"], ["a"])
        conv = helper.make_node("Conv", ["a", "w"], ["y"], pads=[1] * 4)
        params = dict(g=[1]*4, b=[3]*4, m=[0]*4, v=[1]*4, w=np.ones((1, 4, 3, 3)))
        src = model([bn, conv], params, self.shape, [("y", (1, 1, 7, 9))])
        prepared = prepare_face_graph(src, self.shape)
        self.assertEqual([n.op_type for n in prepared.graph.node], ["Conv", "Conv"])
        x = np.zeros_like(self.x)
        y, = run(prepared, x)
        np.testing.assert_array_equal(y, run(src, x)[0])
        self.assertEqual(y[0, 0, 0, 0], 48)
        self.assertEqual(y[0, 0, 1, 1], 108)

    def test_output_selection_and_specialization(self):
        relu = helper.make_node("Relu", ["x"], ["a"])
        flat = helper.make_node("Flatten", ["a"], ["y"])
        src = model([relu, flat], {}, ("N", 3, "H", "W"), [("y", ("N", "HW"))])
        with self.assertRaisesRegex(ValueError, "Flatten"):
            prepare_face_graph(src, [1, 3, 112, 112])
        selected = prepare_face_graph(src, [1, 3, 112, 112], ["a"])
        self.assertEqual([d.dim_value for d in selected.graph.output[0].type.tensor_type.shape.dim],
                         [1, 3, 112, 112])
        with self.assertRaisesRegex(ValueError, "declared shape"):
            prepare_face_graph(src, [1, 1, 112, 112], ["a"])
        with self.assertRaisesRegex(ValueError, "batch-one"):
            prepare_face_graph(src, [2, 3, 112, 112], ["a"])
        with self.assertRaisesRegex(ValueError, "unknown"):
            prepare_face_graph(src, [1, 3, 112, 112], ["no-such-value"])

    def test_reject_wrong_constants_and_shapes(self):
        for slope in (np.ones(9), np.ones(4), np.full((4, 1, 1), np.nan)):
            node = helper.make_node("PRelu", ["x", "s"], ["y"])
            src = model([node], {"s": slope}, self.shape, [("y", self.shape)])
            with self.assertRaisesRegex(ValueError, "slope|nonfinite"):
                prepare_face_graph(src, self.shape)
        src = self.conv_bn()
        src.graph.initializer[0].CopyFrom(numpy_helper.from_array(np.ones((6, 2, 3, 3), np.float16), "w"))
        with self.assertRaisesRegex(ValueError, "frozen FP32"):
            prepare_face_graph(src, self.shape)
        self.params["var"] = [-1] * 6
        with self.assertRaisesRegex(ValueError, "variance"):
            prepare_face_graph(self.conv_bn(), self.shape)
        self.params["var"] = [1]
        with self.assertRaisesRegex(ValueError, "one parameter per channel"):
            prepare_face_graph(self.conv_bn(), self.shape)
        src = self.conv_bn()
        src.opset_import[0].version = 14
        src.graph.node[1].attribute.extend([helper.make_attribute("training_mode", 1)])
        with self.assertRaisesRegex(ValueError, "training"):
            prepare_face_graph(src, self.shape)

    def test_fold_keeps_shared_weights_and_biases(self):
        src = self.conv_bn()
        conv2 = helper.make_node("Conv", ["x", "w", "b"], ["untouched"],
                                 group=2, strides=[2, 2], pads=[1] * 4)
        src.graph.node.extend([conv2])
        src.graph.output.extend([value("untouched", self.features)])
        prepared = prepare_face_graph(src, self.shape)
        y, untouched = run(prepared, self.x)
        want, want_untouched = run(src, self.x)
        np.testing.assert_array_equal(untouched, want_untouched)
        np.testing.assert_allclose(y, want, rtol=2e-5, atol=5e-6)


@unittest.skipUnless(os.getenv("BUFFALO_L_DIR"), "set BUFFALO_L_DIR to test the public models")
class BuffaloL(unittest.TestCase):
    """immich-app/buffalo_l revision d09715916a0778919a770c343533641e250b8699."""

    def load(self, name, digest):
        path = Path(os.environ["BUFFALO_L_DIR"]) / name / "model.onnx"
        with path.open("rb") as f:
            self.assertEqual(hashlib.file_digest(f, "sha256").hexdigest(), digest)
        return onnx.load(path)

    def check_prefix(self, src, size, outputs, channels_and_sizes, counts, tolerance):
        shape = (1, 3, size, size)
        front = prepare_face_graph(src, shape, outputs=outputs)
        self.assertEqual(Counter(n.op_type for n in front.graph.node), counts)
        expected = [(1, c, hw, hw) for c, hw in channels_and_sizes]
        actual = [tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in front.graph.output]
        self.assertEqual(actual, expected)
        # Expose the source intermediates without modifying their producers.
        src.graph.output.extend(front.graph.output)
        x = np.random.default_rng(112).uniform(-1, 1, shape).astype(np.float32)
        for got, want in zip(run(front, x), run(src, x, outputs)):
            np.testing.assert_allclose(got, want, rtol=0, atol=tolerance)

    def test_recognition_spatial_trunk(self):
        src = self.load("recognition", "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43")
        params = {v.name: v for v in src.graph.initializer}
        slopes = np.concatenate([numpy_helper.to_array(params[n.input[1]]).ravel()
                                 for n in src.graph.node if n.op_type == "PRelu"])
        self.assertEqual((slopes.size, np.count_nonzero(slopes < 0)), (5888, 5699))
        self.assertAlmostEqual(float(slopes.min()), -.31140062, places=7)
        self.assertAlmostEqual(float(slopes.max()), .8874317, places=7)
        with self.assertRaisesRegex(ValueError, "Flatten"):
            prepare_face_graph(src, (1, 3, 112, 112))
        self.check_prefix(src, 112, ["684", "479", "480", "680"], [(64, 112)] * 3 + [(512, 7)],
                          dict(Conv=78, Less=25, Mul=25, Where=25, Add=24), 2e-5)

    def test_detection_stem(self):
        src = self.load("detection", "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91")
        with self.assertRaisesRegex(ValueError, "MaxPool"):
            prepare_face_graph(src, (1, 3, 640, 640))
        self.check_prefix(src, 640, ["277", "279", "280", "285"], [(28, 320)] * 3 + [(56, 320)],
                          dict(Conv=3, Relu=3), 0)


if __name__ == "__main__":
    unittest.main()
