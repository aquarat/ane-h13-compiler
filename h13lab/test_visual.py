import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from clip.gate import gate
from clip.model import GRAPH, QUALIFIED, Package
from clip.model_projection import GALLERY


class VisualTest(unittest.TestCase):
    def test_gate_rejects_stale_second_embedding(self):
        images = [np.full((1, 3, 378, 378), i, np.float32) for i in range(2)]
        refs = np.eye(2, 1024, dtype=np.float32)
        session = Mock()
        session.run.return_value = [refs[:1]]
        with self.assertRaisesRegex(ValueError, "call 2"):
            gate(session, images, refs, 4)

    def test_changed_unit_is_not_a_qualified_package(self):
        specs = {name: dict(spec) for name, spec in QUALIFIED["projections"].items()}
        self.assertEqual(len(specs), 130)
        specs["0.out"]["output_unit"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {"graph_sha256": GRAPH, "variant": GALLERY,
                        "assets": {"host.npz": QUALIFIED["host_sha256"]}, "projections": specs}
            (Path(tmp)/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "0.out: unqualified"):
                Package(tmp)
