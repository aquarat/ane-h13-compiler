"""Resident execution of the qualified H13 face packages."""
from contextlib import ExitStack, contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np

from host_projection import Projector
from antelope import GLINTR100_PROGRAM
from linked_detector_host import DetectorGlue, planes_view


# Only generated programs from the qualified builds may reach libane.
RECOGNIZERS = {
    "fe1de1a3a45b33e70bdcb2a56c12949fdc3b05438186947c39a4196a01bf250e",  # v10s
    "49de5bf56001be53b44f94834763904b557e5b22aed02628d48413bb04bc2a1e",  # v9cw14
    "308a75d1fb9904bbda04f102737175cecd7bc66ab780757d020bdf2e8cf3d2c8",  # v9cw
    "ea4f7aa8fc27f0fcf667e8bd56ccc39d94f873cfb05fd416d7e50cedb5197554",  # v8
    "e269762fd51c474cf1c4885246201d1778d6d566b9d9d3120a92ab0c5a5c421e",  # v7r
}
BACKBONES = {
    "fed524f3479d8666b867626f7babf8ab990bdf2f00f6ab300fbdc5ff9cb86251",  # d10b7p
    "ddccfa565c5319d456a891460165e33fc290ffec69b542010c8cb4eb0076868e",  # fullsci
    "42b4cfc2a8be48d910acf7644c633e424ebe341eefb67db554a653d350564cd5",  # d10b6
    "8791b5bde58dc9dd63c14ebfbabcdb1fdb4f99fbc6b47bb8ba9f86533a336bfb",  # d7
}
HEADS = {"7be9ddf4acf503251372c841316586e5cc15f792db8c40b61712f2b4273ea100"}


def check_device():
    boards = json.loads(Path(__file__).with_name("boards.json").read_text())
    compatible = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
    matches = [board for board, spec in boards.items()
               if f"apple,{board}".encode() in compatible and f"apple,{spec['soc']}".encode() in compatible]
    if len(matches) != 1:
        raise RuntimeError("expected T6001/J314c or T6000/J314s")
    board = matches[0]
    if board == "j314s":
        spec = boards[board]
        if (spec["activation"] not in Path("/proc/cmdline").read_text().split()
                or Path("/sys/module/ane/version").read_text().strip() != spec["driver"]):
            raise RuntimeError("expected the admitted J314s driver profile")
        device = Path("/sys/class/accel/accel0/device")
        if ((device/"wedged").read_text().strip() != "0" or
                (device/"scratch_intact").read_text().strip() != "1"):
            raise RuntimeError("device health check failed")
    if Path("/sys/module/ane/parameters/tm_timeout_ms").read_text().strip() != "1000":
        raise RuntimeError("expected the qualified 1000 ms driver deadline")
    return board


def _api(lib_dir):
    lib = C.CDLL(str(lib_dir / "libface.so"))
    lib.face_open.argtypes = [C.c_char_p, C.c_void_p, C.c_size_t, C.c_size_t, C.c_uint]
    lib.face_open.restype = C.c_void_p
    lib.face_call.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
    lib.face_call.restype = C.c_int
    lib.face_close.argtypes = [C.c_void_p]
    lib.face_close.restype = None
    return lib


class Program:
    def __init__(self, lib, path, spec, allowed, shared=None):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest not in allowed or digest != spec["sha256"]:
                raise ValueError(f"{path.name}: unqualified or mismatched program")
            f.seek(0)
            header = f.read(4096)
        self.tasks, = struct.unpack_from("<I", header, 12)
        if self.tasks != spec["tasks"]:
            raise ValueError(f"{path.name}: layout task count mismatch")
        dst, src = struct.unpack_from("<II", header, 56)
        self.x = np.zeros(src * 8192, "<f2")
        self.y = np.zeros(dst * 8192, "<f2")
        self.lib = lib
        self.handle = lib.face_open(os.fsencode(path), shared, self.x.nbytes, self.y.nbytes, self.tasks)
        if not self.handle:
            raise RuntimeError(f"failed to open {path}")

    def call(self):
        if not self.handle:
            raise RuntimeError("program is closed")
        if self.lib.face_call(self.handle, self.x.ctypes.data, self.y.ctypes.data):
            raise RuntimeError("ane_exec failed")
        return self.y

    def close(self):
        if self.handle:
            self.lib.face_close(self.handle)
            self.handle = None


def input_tensor(x, side):
    x = np.asarray(x)
    if x.dtype != np.float32 or x.shape != (1, 3, side, side) or not np.isfinite(x).all():
        raise ValueError(f"expected finite FP32 [1,3,{side},{side}] input")
    if np.abs(x).max() > 65504:
        raise ValueError("input does not fit FP16")
    return x


@contextmanager
def open_model(model, package, *, lib_dir=None):
    """Yield a synchronous inference function. Do not share across threads.

    An optional observer checks the packed input immediately before each
    submission, then its logical outputs before the next submission.
    """
    board = check_device()
    package = Path(package)
    layout = json.loads((package / "layout.json").read_text())
    lib_dir = Path(lib_dir or Path(__file__).parent).resolve()
    lib = _api(lib_dir)
    with ExitStack() as stack:
        def load(file, spec, allowed, shared=None):
            prog = Program(lib, package / file, spec, allowed, shared)
            stack.callback(prog.close)
            return prog

        if model in ("recognition", "glintr100"):
            allowed = RECOGNIZERS
            if model == "glintr100":
                allowed = {GLINTR100_PROGRAM}
            elif board == "j314s":
                allowed = {"fe1de1a3a45b33e70bdcb2a56c12949fdc3b05438186947c39a4196a01bf250e"}
            prog = load("recognizer.anec", layout, allowed)
            xin = prog.x[:3 * 112 * 128].reshape(3, 112, 128)[:, :, :112]
            if prog.y.size < 512 * 7 * 32:
                raise ValueError("recognition output buffer too small")
            with np.load(package / "projection.npz", allow_pickle=False) as weights:
                matrix, bias = weights["matrix"], weights["bias"]
                if matrix.shape != (512, 512 * 7 * 7) or bias.shape != (512,):
                    raise ValueError("incorrect projection shape")
                projection = Projector(matrix, bias, kind="f16", threads=2, lib=lib_dir / "libproj.so")
            stack.callback(projection.close)

            def infer(x, observer=None):
                xin[:] = input_tensor(x, 112)[0]
                if observer is not None:
                    observer.before("embedding", prog.x)
                embedding = projection(prog.call(), 512, 7, 7, 32).reshape(1, 512).copy()
                result = {"1333" if model == "glintr100" else "683": embedding}
                if observer is not None:
                    observer.after("embedding", result)
                return result

        elif model == "detection":
            glue = DetectorGlue(layout)
            allowed = BACKBONES
            if board == "j314s":
                allowed = {"fed524f3479d8666b867626f7babf8ab990bdf2f00f6ab300fbdc5ff9cb86251",
                           "ddccfa565c5319d456a891460165e33fc290ffec69b542010c8cb4eb0076868e"}
            first = load("p1.anec", glue.p1, allowed)
            second = load("p2.anec", glue.p2, HEADS, first.handle)
            for prog, spec in ((first, glue.p1), (second, glue.p2)):
                if prog.x.nbytes < spec["input_bytes"] or prog.y.nbytes < spec["output_bytes"]:
                    raise ValueError("detector channel smaller than layout")

            def infer(x, observer=None):
                glue.pack_input(input_tensor(x, 640), first.x[:glue.p1["input_bytes"] // 2])
                if observer is not None:
                    observer.before("laterals", first.x)
                buffer = first.call()
                if observer is not None:
                    laterals = {name: planes_view(buffer, spec)[None].astype(np.float32) / glue.p2["unit"]
                                for name, spec in glue.p1["outputs"].items()}
                    observer.after("laterals", laterals)
                glue.bridge(buffer, second.x[:glue.p2["input_bytes"] // 2])
                if observer is not None:
                    observer.before("heads", second.x)
                result = glue.heads(second.call())
                if observer is not None:
                    observer.after("heads", result)
                return result

        else:
            raise ValueError("unknown face model")
        yield infer
