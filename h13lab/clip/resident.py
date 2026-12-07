"""Guarded libane projection backend. A resident handle owns one validated program.

Use one session with a `with` statement, from one inference worker. Supply an
active device guard or a pair of host-specific callbacks:
before(name,tasks) -> snapshot; after(name,tasks,snapshot) checks completion.
No hardware is opened at import or construction. Any failure retires the session.
"""
import ctypes as ct
import json
from pathlib import Path
import tempfile
from threading import Lock
from time import perf_counter

import numpy as np

from .model import Package, dimensions
from .model_projection import admit, align, geometry, pack_input


class Resident:
    def __init__(self, package, library, *, guard=None, before=None, after=None, fast_io=None,
                 shared_owner=None, max_resident=None):
        if guard is not None:
            if before is not None or after is not None:
                raise ValueError("supply exactly one guard implementation")
            before, after = guard.before, guard.after
        if not callable(before) or not callable(after):
            raise ValueError("a submission guard or before/after callbacks are required")
        self.package = Package(package, release_file_cache=max_resident is not None)
        self.fast_io = None
        if fast_io is not None:
            from .fast_io import FastIO
            self.fast_io = FastIO(fast_io, self.package)
        self.lib = ct.CDLL(str(Path(library).resolve()))
        ptr, size = ct.c_void_p, ct.c_uint64
        self.lib.clip_open_shared.argtypes = [ct.c_char_p, ptr, size, size]
        self.lib.clip_open_shared.restype = ptr
        self.lib.clip_run.argtypes = [ptr, ptr, size, ptr, size]
        self.lib.clip_run.restype = ct.c_int
        self.lib.clip_close.argtypes = [ptr]
        self.lib.clip_close.restype = None
        self.before, self.after = before, after
        self.handles = {}
        # A longer-lived face program may own the device file. Only close our
        # own handles; the caller must keep its owner alive through close().
        self.shared_owner = shared_owner
        if max_resident is not None and max_resident < 1:
            raise ValueError("at least one resident handle is required")
        self.max_resident = max_resident
        self.validated = set()
        self.headroom = {}
        self.report_gate = self._report_gate if self.package.variant else None
        self.lock = Lock()
        self.closed = False
        self.jobs = 0
        self.pack_s = self.call_s = self.unpack_s = self.load_s = 0.

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _retire(self):
        self.closed = True
        for handle in reversed(self.handles.values()):
            self.lib.clip_close(handle)
        self.handles.clear()
        if self.fast_io is not None:
            self.fast_io.staging.clear()

    def close(self):
        with self.lock:
            self._retire()

    def project(self, name, x):
        with self.lock:
            if self.closed:
                raise RuntimeError("closed or retired resident session")
            try:
                return self._project(name, x)
            except BaseException:
                self._retire()
                raise

    def _report_gate(self, name, metrics):
        print(json.dumps({"projection": name, "unit": self.package.unit(name),
                          **self.headroom[name], **metrics}, allow_nan=False), flush=True)

    def _project(self, name, x):
        cin, cout, tokens = dimensions(name)
        h, w = geometry(tokens)
        row = align(w*2, 64)
        tasks = self.package.manifest["projections"][name]["tasks"]
        t0 = perf_counter()
        output_bytes = align(cout*h*row, 16384)
        unit = 1
        if self.fast_io is None:
            inp = pack_input(x, tokens, cin)
            if self.package.variant:
                spec = self.package.manifest["projections"][name]
                self.headroom[name] = admit(name, spec, inp, tight=False)
                unit = self.package.unit(name)
            out = np.empty(output_bytes//2, "<f2")
        else:
            inp, out, self.headroom[name] = self.fast_io.prepare(name, x)
        self.pack_s += perf_counter()-t0
        snapshot = self.before(name, tasks)
        if name not in self.handles:
            t0 = perf_counter()
            if name in self.validated:
                # Reuse shape/coefficient validation only for identical bytes.
                data = self.package.checked(f"{name}.anec", self.package.manifest["projections"][name]["sha256"])
            else:
                data = self.package.program(name)
                self.validated.add(name)
            # libane accepts a filename. Pass precisely the bytes just checked
            # (including the hash), via a private fd; never reopen mutable kit files.
            with tempfile.TemporaryFile() as blob:
                blob.write(data)
                blob.flush()
                path = f"/proc/self/fd/{blob.fileno()}".encode()
                owner = next(iter(self.handles.values()), self.shared_owner)
                handle = self.lib.clip_open_shared(path, owner, align(inp.nbytes, 16384), output_bytes)
            if not handle:
                raise RuntimeError(f"libane could not load {name}")
            self.handles[name] = handle
            self.load_s += perf_counter()-t0
        t0 = perf_counter()
        rc = self.lib.clip_run(self.handles[name], inp.ctypes.data, inp.nbytes,
                               out.ctypes.data, out.nbytes)
        self.call_s += perf_counter()-t0
        if rc:
            raise RuntimeError(f"{name}: ane_exec returned {rc}")
        self.jobs += 1
        self.after(name, tasks, snapshot)
        if self.max_resident is not None and len(self.handles) > self.max_resident:
            # Keep a hot prefix, stream the rest after checked completion.
            # The shared file's owner is always in the prefix.
            self.lib.clip_close(self.handles.pop(name))
        t0 = perf_counter()
        if self.fast_io is not None:
            y = self.fast_io.unpack(name, out)
            self.unpack_s += perf_counter()-t0
            return y
        extent = cout*h*(row//2)
        planar = out[:extent].reshape(cout, h, row//2)
        if np.any(out[extent:].view("<u2")) or np.any(planar[:, :, w:].view("<u2")):
            raise ValueError(f"{name}: output row or page padding modified")
        y = planar[:, :, :w].reshape(cout, h*w).T[:tokens].astype(np.float32)
        if not np.isfinite(y).all():
            raise ValueError(f"{name}: nonfinite projection output")
        self.unpack_s += perf_counter()-t0
        return y if unit == 1 else y / np.float32(unit)
