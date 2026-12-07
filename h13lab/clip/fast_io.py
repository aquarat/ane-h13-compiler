"""CPU staging for the mixed visual model. The native helper has no device access."""
import ctypes as ct
import errno
from pathlib import Path

import numpy as np

from .model import dimensions
from .model_projection import GALLERY, Q, admit, align, geometry


class FastIO:
    def __init__(self, library, package):
        if package.variant != GALLERY:
            raise ValueError("native staging requires the qualified visual model")
        self.package = package
        self.lib = ct.CDLL(str(Path(library).resolve()))
        ptr, i, size = ct.c_void_p, ct.c_int, ct.c_uint64
        self.lib.clip_pack_v1.argtypes = [ptr, ptr, i, i, size, ct.POINTER(ct.c_float)]
        self.lib.clip_pack_v1.restype = i
        self.lib.clip_unpack_v1.argtypes = [ptr, size, ptr, i, i, i]
        self.lib.clip_unpack_v1.restype = i
        self.staging = {}

    def prepare(self, name, x):
        cin, cout, tokens = dimensions(name)
        if np.shape(x) != (tokens, cin):
            raise ValueError(f"{name}: wrong projection input shape")
        # CLIP's normal caller supplies float32. Preserve NumPy's direct
        # rounding for other dtypes before entering the float32 native ABI.
        x = np.asarray(x)
        if x.dtype != np.float32:
            x = x.astype("<f2")
        x = np.require(x, dtype=np.float32, requirements=["C", "A"])
        h, w = geometry(tokens)
        # All handles execute under the same resident lock. Handles with the
        # same surface layout can reuse both arrays without retaining ~1 GB
        # of identical scratch shapes. Returned activations never alias these.
        key = (cin, cout, tokens)
        if key not in self.staging:
            row = align(2*w, 64)
            self.staging[key] = (np.empty((cin, h, row//2), "<f2"),
                                 np.empty(align(cout*h*row, 16384)//2, "<f2"))
        inp, out = self.staging[key]
        peak = ct.c_float()
        rc = self.lib.clip_pack_v1(x.ctypes.data, inp.ctypes.data, tokens, cin, inp.nbytes,
                                   ct.byref(peak))
        if rc != 0:
            raise ValueError(f"{name}: native pack failed ({rc})")
        spec = self.package.manifest["projections"][name]
        b = spec["bounds"]
        limit = 1024 if name == "0.out" else 32752
        total = int(peak.value*Q)*b["row_l1_q24"] + Q*b["bias_max_q24"]
        if total > limit*Q*Q:
            # Delegate the uncommon Cauchy case (or rejection) to the exact
            # v3 routine, on the very bytes that will be supplied to clip_run.
            summary = admit(name, spec, inp, tight=False)
        else:
            summary = {"input_peak": peak.value, "sum_abs_bound": total/(Q*Q), "limit": limit}
        return inp, out, summary

    def unpack(self, name, out):
        _, cout, tokens = dimensions(name)
        y = np.empty((cout, tokens), np.float32)
        rc = self.lib.clip_unpack_v1(out.ctypes.data, out.nbytes, y.ctypes.data, tokens, cout,
                                     self.package.unit(name))
        if rc == -errno.EBADMSG:
            raise ValueError(f"{name}: output row or page padding modified")
        if rc:
            raise ValueError(f"{name}: native unpack failed ({rc})")
        return y.T
