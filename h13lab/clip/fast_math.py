"""Explicit, resident CPU host kernels for the v3 visual model.

Pin the worker before creating thread pools (e.g. taskset or a cpuset).
``level="ort"`` retains the supplied pinned HostAttention; ``level="neon"``
opts into tiled FP32 attention instead. Neither changes projection gates.
"""
import ctypes as ct
import os
from threading import Lock

import numpy as np

from .model import VisualModel, patches


def _tensor(x, shape, *, writable=False):
    if x.dtype != np.float32 or x.shape != shape:
        raise ValueError(f"expected {shape} FP32, got {x.shape} {x.dtype}")
    a = np.ascontiguousarray(x)
    if writable and not a.flags.writeable:
        return a.copy()
    return a


class FastVisualModel(VisualModel):
    def __init__(self, package, projections, *, library, threads, level,
                 attention_fn, check_against=None, tolerance=.005, times=None):
        super().__init__(package, projections, check_against=check_against,
                         tolerance=tolerance, attention_fn=attention_fn)
        if level not in ("ort", "neon"):
            raise ValueError("explicit attention level must be ort or neon")
        if not callable(attention_fn):
            raise ValueError("supply the existing pinned CPU attention implementation")
        if type(threads) != int or not 1 <= threads <= min(4, len(os.sched_getaffinity(0))):
            raise ValueError("threads must be 1..4 within caller's affinity")
        self.threads = threads
        self.level = level
        self.lock = Lock()
        self.times = times
        self.lib = ct.CDLL(str(library))
        ptr, integer = ct.c_void_p, ct.c_int
        for name, args in {"clip_gelu": [ptr, integer],
                           "clip_norm": [ptr]*5+[integer, integer],
                           "clip_attention": [ptr]*3+[integer]}.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = None
        self.norm_out = np.empty((730, 1280), dtype=np.float32)
        if level == "neon":
            self.lib.clip_workspace_floats.argtypes = []
            self.lib.clip_workspace_floats.restype = ct.c_size_t
            self.workspace = np.empty(self.lib.clip_workspace_floats(), dtype=np.float32)
            self.attn_out = np.empty_like(self.norm_out)
            self.attention = self.native_attention

    def native_attention(self, qkv):
        qkv = _tensor(qkv, (730, 3840))
        self.lib.clip_attention(qkv.ctypes.data, self.attn_out.ctypes.data,
                                self.workspace.ctypes.data, self.threads)
        return self.attn_out

    def gelu(self, hidden):
        hidden = _tensor(hidden, (730, 5120), writable=True)
        self.lib.clip_gelu(hidden.ctypes.data, self.threads)
        return hidden

    def residual_norm(self, x, name, delta=None, *, out=None):
        rows = len(x)
        if rows not in (1, 730):
            raise ValueError("unexpected LayerNorm token count")
        # The caller owns x: a layout/writability copy here would silently
        # lose the in-place update to the residual stream.
        if x.shape != (rows, 1280) or x.dtype != np.float32 or not x.flags.c_contiguous or not x.flags.writeable:
            raise ValueError("expected a writable row-major FP32 residual stream")
        if delta is not None:
            delta = _tensor(delta, x.shape)
        if out is None:
            out = self.norm_out[:rows]
        if _tensor(out, x.shape, writable=True) is not out:
            raise ValueError("expected writable row-major destination")
        w = _tensor(self.host[name+".weight"], (1280,))
        b = _tensor(self.host[name+".bias"], (1280,))
        self.lib.clip_norm(x.ctypes.data, delta.ctypes.data if delta is not None else None,
                           w.ctypes.data, b.ctypes.data, out.ctypes.data, rows, self.threads)
        return out

    def encode(self, pixel_values):
        # Workspaces and the thread-affine device client are per worker.
        with self.lock:
            return self._encode(pixel_values)

    def _encode(self, pixel_values):
        def call(name, fn, *args, **kwargs):
            if self.times is None:
                return fn(*args, **kwargs)
            return self.times.call(name, lambda: fn(*args, **kwargs))

        patch = self.project("patch", call("patchify", patches, pixel_values))
        x = call("class_position", lambda: np.ascontiguousarray(
            np.concatenate((self.host["class"], patch)) + self.host["position"]))
        x = call("ln_pre", self.residual_norm, x, "ln_pre", out=np.empty_like(self.norm_out))
        delta = None
        for i in range(32):
            block = f"transformer.resblocks.{i}"
            qkv = self.project(f"{i}.qkv", call("ln_1", self.residual_norm, x, block+".ln_1", delta))
            out = self.project(f"{i}.out", call("attention_inclusive", self.attention, qkv))
            hidden = self.project(f"{i}.fc", call("ln_2", self.residual_norm, x, block+".ln_2", out))
            delta = self.project(f"{i}.proj", call("quickgelu", self.gelu, hidden))
        # Only the class token feeds the pooled projection.
        y = self.project("pooled", call("ln_post", self.residual_norm, x[:1], "ln_post", delta[:1]))[0]

        def normalize():
            length = np.linalg.norm(y)
            if not np.isfinite(length) or length <= 0:
                raise ValueError("nonfinite or zero CLIP embedding")
            return y / length

        return call("normalize", normalize)
