"""Adapter for the visual session inference API."""
from threading import Lock
from typing import NamedTuple

import numpy as np


class Node(NamedTuple):
    name: str
    shape: tuple[int, ...]


class VisualSession:
    """Wrap a prepared VisualModel with the fork's `session.run` convention.

    Construction/lifetime of the backend and its host guard belong to the
    caller. All calls in a worker share these weights and must be serialized.
    On any backend error retire this adapter; no in-place fallback or retry.
    """
    def __init__(self, model):
        self.model = model
        self.lock = Lock()
        self.retired = False

    def get_inputs(self):
        return [Node("image", (1, 3, 378, 378))]

    def get_outputs(self):
        return [Node("embedding", (1, 1024))]

    def get_metadata(self):
        return {}

    def run(self, output_names, input_feed, run_options=None):
        if output_names not in (None, [], ["embedding"]) or set(input_feed) != {"image"}:
            raise ValueError("expected image -> embedding")
        if run_options is not None:
            raise ValueError("run options are not supported")
        x = np.asarray(input_feed["image"])
        if x.shape != (1, 3, 378, 378) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("expected one finite, preprocessed FP32 RGB image")
        with self.lock:
            if self.retired:
                raise RuntimeError("visual session retired after an inference failure")
            try:
                vector = self.model.encode(x)
                if (vector.shape != (1024,) or vector.dtype != np.float32
                        or not np.isclose(np.linalg.norm(vector), 1., rtol=1e-5)):
                    raise ValueError("expected a normalized FP32 visual embedding")
                return [vector.reshape(1, 1024)]
            except BaseException:
                self.retired = True
                raise
