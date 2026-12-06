"""ctypes wrapper for libproj.so: the recognizer's host projection with FP32, FP16 or INT8 weights.

Projector(matrix, bias, kind, threads) prepares weights once:
  f32  W as is, scale 1
  f16  W / rowmax in FP16, scale rowmax
  i8   rint(W / rowmax * 127) in INT8, scale rowmax / 127
and __call__(surface, planes, h, w, row_halfwords) returns the 512 FP32 outputs.

The default is f16. The optional i8 weights add about 0.006 relative L2
error to the embedding on the measured inputs.
"""
import ctypes as C
from pathlib import Path
from threading import Lock

import numpy as np

KINDS = {"f32": 0, "f16": 1, "i8": 2}
_pool = Lock()  # The C library has one process-wide worker pool and gather buffer.


def library(path):
    lib = C.CDLL(str(Path(path or Path(__file__).with_name("libproj.so")).resolve()))
    lib.proj_run.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int,
                             C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p]
    lib.proj_threads.argtypes = [C.c_int]
    lib.proj_stop.argtypes = []
    lib.proj_stop.restype = None
    return lib


def prepare(matrix, kind):
    m = np.asarray(matrix, np.float32)
    if kind == "f32":
        return np.ascontiguousarray(m), np.ones(m.shape[0], np.float32)
    rmax = np.abs(m).max(1).astype(np.float32)
    rmax[rmax == 0] = 1  # all-zero rows still produce exactly the bias
    if kind == "f16":
        return np.ascontiguousarray((m / rmax[:, None]).astype(np.float16)), rmax
    s = (rmax / 127).astype(np.float32)
    q = np.rint(m / s[:, None]).clip(-127, 127).astype(np.int8)
    return np.ascontiguousarray(q), s


class Projector:
    def __init__(self, matrix, bias, kind="f16", threads=1, *, lib=None):
        self.kind = KINDS[kind]
        self.w, self.scale = prepare(matrix, kind)
        self.bias = np.ascontiguousarray(bias, np.float32)
        self.rows, self.cols = self.w.shape
        if self.bias.shape != (self.rows,) or not 1 <= self.cols <= 65536 or self.rows <= 0:
            raise ValueError("invalid projection dimensions")
        self.y = np.zeros(self.rows, np.float32)
        self.lib = library(lib)
        if not _pool.acquire(blocking=False):
            raise RuntimeError("another host projector is active")
        try:
            if self.lib.proj_threads(threads):
                raise RuntimeError("proj_threads failed")
        except BaseException:
            _pool.release()
            raise
        self.active = True

    def reference(self, feat):
        """FP64 result of the same quantized weights (feat in (c, h, w) order)."""
        return (self.w.astype(np.float64) @ feat.astype(np.float64)) * self.scale + self.bias

    def __call__(self, surface, planes, h, w, row_halfwords):
        if not self.active:
            raise RuntimeError("projector is closed")
        if (surface.dtype != np.float16 or not surface.flags.c_contiguous or min(planes, h, w) <= 0
                or w > row_halfwords or planes * h * w != self.cols or planes * h * row_halfwords > surface.size):
            raise ValueError("invalid projection surface")
        rc = self.lib.proj_run(self.kind, self.w.ctypes.data, self.scale.ctypes.data, self.bias.ctypes.data,
                               self.rows, self.cols, surface.ctypes.data, planes, h, w, row_halfwords,
                               self.y.ctypes.data)
        if rc:
            raise RuntimeError(f"proj_run {rc}")
        return self.y

    def close(self):
        if self.active:
            self.lib.proj_stop()
            self.active = False
            _pool.release()
