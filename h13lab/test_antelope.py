import hashlib
import os
import unittest

from antelope import GLINTR100_ONNX, GLINTR100_PRESET, GLINTR100_PROGRAM
from real_recognition import MEASURED_LIMITS, RealRecognizer


class AntelopeTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("GLINTR100_ONNX"), "set GLINTR100_ONNX to the recognition graph")
    def test_recognizer_program(self):
        path = os.environ["GLINTR100_ONNX"]
        with open(path, "rb") as source:
            self.assertEqual(hashlib.file_digest(source, "sha256").hexdigest(), GLINTR100_ONNX)
        model = RealRecognizer(prelu="relu", point="native", tiling="measured", ones="persist",
                               split="greedy", limits=MEASURED_LIMITS, stem="fold", **GLINTR100_PRESET)
        program, _, layout = model.compile(path)
        self.assertEqual((len(model.blocks), model.output_name, layout["tasks"]), (49, "1333", 321))
        self.assertEqual(hashlib.sha256(program).hexdigest(), GLINTR100_PROGRAM)
