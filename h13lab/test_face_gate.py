from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from face_gate import STAGES, gate
from face_runtime import open_model


class BufferProgram:
    """Return recognizable bytes from the *packed* input without opening a device."""
    def __init__(self, input_size, output_size):
        self.x = np.zeros(input_size, "<f2")
        self.y = np.zeros(output_size, "<f2")
        self.handle = object()
        self.calls = []
        self.closed = False
        self.stale_at = None

    def call(self):
        self.calls.append(float(self.x[0]))
        if self.stale_at != len(self.calls):
            self.y.fill(self.x[0])
        return self.y

    def close(self):
        self.closed = True


def detector_layout():
    laterals = {name: dict(base=64*i, hw=[1, 1], planes=[0])
                for i, name in enumerate(STAGES["detection"]["laterals"])}
    bridge = {name: dict(spec, source=name, upsample=1) for name, spec in laterals.items()}
    heads = {}
    offset = 0
    for name, cols in zip(STAGES["detection"]["heads"], [1]*3 + [4]*3 + [10]*3):
        heads[name] = dict(base=offset, hw=[1, 1], planes=list(range(2*cols)), cols=cols)
        offset += 128*cols
    first = dict(input=dict(base=0, hw=[640, 640], planes=[0, 1, 2], channels=3, form=1),
                 input_bytes=3*640*640*2, output_bytes=3*64, outputs=laterals)
    second = dict(input_bytes=3*64, output_bytes=offset, inputs=bridge, outputs=heads, unit=1)
    return {"programs": [first, second]}


class FaceGate(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch("face_runtime.check_device"))
        self.stack.enter_context(patch("face_runtime._api"))

    def recognizer(self):
        (self.folder / "layout.json").write_text("{}")
        self.first = BufferProgram(3*112*128, 512*7*32)
        self.stack.enter_context(patch("face_runtime.Program", return_value=self.first))
        weights = dict(matrix=np.broadcast_to(0., (512, 512*7*7)), bias=np.zeros(512))
        self.stack.enter_context(patch("face_runtime.np.load", return_value=nullcontext(weights)))
        projection = self.stack.enter_context(patch("face_runtime.Projector")).return_value
        projection.side_effect = lambda y, *_: np.full(512, y[0], np.float32)
        inputs = [np.full((1, 3, 112, 112), v, np.float32) for v in (-1, 1)]
        refs = [{"683": np.full((1, 512), v, np.float32)} for v in (-1, 1)]
        return inputs, refs

    def detector(self):
        layout = detector_layout()
        (self.folder / "layout.json").write_text(json.dumps(layout))
        p1, p2 = layout["programs"]
        self.first, self.second = [BufferProgram(p["input_bytes"]//2, p["output_bytes"]//2) for p in (p1, p2)]
        self.stack.enter_context(patch("face_runtime.Program", side_effect=[self.first, self.second]))
        inputs = [np.full((1, 3, 640, 640), v, np.float32) for v in (0, 1)]
        refs = []
        for v in (0, 1):
            ref = {name: np.full((1, 1, 1, 1), v, np.float32) for name in p1["outputs"]}
            ref.update({name: np.full((2, spec["cols"]), v, np.float32) for name, spec in p2["outputs"].items()})
            refs.append(ref)
        return inputs, refs

    def test_recognizer_alternates_actual_packed_inputs(self):
        inputs, refs = self.recognizer()
        with open_model("recognition", self.folder) as infer:
            gate("recognition", infer, inputs, refs, 4)
        self.assertEqual(self.first.calls, [-1, 1, -1, 1])
        self.assertTrue(self.first.closed)

    def test_recognizer_rejects_late_stale_output(self):
        inputs, refs = self.recognizer()
        self.first.stale_at = 4
        with open_model("recognition", self.folder) as infer, self.assertRaisesRegex(ValueError, "embedding/683"):
            gate("recognition", infer, inputs, refs, 8)

    def test_glintr100_uses_its_own_output_name(self):
        inputs, buffalo_refs = self.recognizer()
        refs = [{"1333": ref["683"]} for ref in buffalo_refs]
        with open_model("glintr100", self.folder) as infer:
            gate("glintr100", infer, inputs, refs, 4)
        self.assertEqual(self.first.calls, [-1, 1, -1, 1])
        self.assertEqual(len(self.first.calls), 4)

    def test_rounding_cannot_hide_duplicate_inputs(self):
        inputs, refs = self.recognizer()
        inputs[0][:] = 1 + 1e-5
        with open_model("recognition", self.folder) as infer, self.assertRaisesRegex(ValueError, "FP16"):
            gate("recognition", infer, inputs, refs, 2)
        self.assertFalse(self.first.calls)

    def test_detector_alternates_both_submissions(self):
        inputs, refs = self.detector()
        with open_model("detection", self.folder) as infer:
            gate("detection", infer, inputs, refs, 4)
        self.assertEqual(self.first.calls, [0, 1, 0, 1])
        self.assertEqual(self.second.calls, self.first.calls)
        self.assertTrue(self.first.closed and self.second.closed)

    def test_wrong_lateral_stops_before_bridge(self):
        inputs, refs = self.detector()
        self.first.stale_at = 3
        with open_model("detection", self.folder) as infer, self.assertRaisesRegex(ValueError, "laterals/380"):
            gate("detection", infer, inputs, refs, 4)
        self.assertEqual(self.second.calls, [0, 1])

    def test_wrong_head_fails_after_good_backbone(self):
        inputs, refs = self.detector()
        self.second.stale_at = 4
        with open_model("detection", self.folder) as infer, self.assertRaisesRegex(ValueError, "heads/448"):
            gate("detection", infer, inputs, refs, 4)
        self.assertEqual(len(self.second.calls), 4)

    def test_unchanged_bridge_input_stops_before_second_submission(self):
        inputs, refs = self.detector()
        # A broken bridge updates its buffer only once.
        with patch("face_runtime.DetectorGlue.bridge"), open_model("detection", self.folder) as infer:
            with self.assertRaisesRegex(ValueError, "heads: packed input repeats"):
                gate("detection", infer, inputs, refs, 4)
        self.assertEqual(self.second.calls, [0])

    def test_indistinguishable_references_and_missing_checks_fail(self):
        inputs, refs = self.recognizer()
        with open_model("recognition", self.folder) as infer:
            with self.assertRaisesRegex(ValueError, "other input"):
                gate("recognition", infer, inputs, [refs[0], refs[0]], 2)
            with self.assertRaisesRegex(RuntimeError, "missing validated"):
                gate("recognition", lambda x, check: infer(x), inputs, refs, 2)
