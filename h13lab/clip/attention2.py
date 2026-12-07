"""Explicit second-generation CPU host paths, using FastVisualModel's unchanged
projection contract and gates. Shares its per-worker encode lock/scratch.
"""
import ctypes as ct

import numpy as np

from .fast_math import FastVisualModel


class Attention2Model(FastVisualModel):
    def __init__(self, package, projections, *, library, threads, level, attention_fn,
                 gelu_layout="row", check_against=None, tolerance=.005, times=None):
        if level not in ("ort", "mixed") or gelu_layout not in ("row", "preserve"):
            raise ValueError("explicit attention and GELU layout required")
        super().__init__(package, projections, library=library, threads=threads,
                         level="ort", attention_fn=attention_fn, check_against=check_against,
                         tolerance=tolerance, times=times)
        self.level = level
        self.gelu_layout = gelu_layout
        self.hidden_out = np.empty((730,5120), dtype=np.float32) if gelu_layout=="row" else None
        for fn, pointers in (("clip_gelu2_linear",1),("clip_gelu2_planar",2)):
            f=getattr(self.lib,fn)
            f.argtypes=[ct.c_void_p]*pointers+[ct.c_int]
            f.restype=None
        if level == "mixed":
            self.lib.clip_attention2_planar.argtypes=[ct.c_void_p]*3+[ct.c_int]
            self.lib.clip_attention2_planar.restype=ct.c_int
            self.lib.clip_attention2_scratch_bytes.argtypes=[]
            self.lib.clip_attention2_scratch_bytes.restype=ct.c_size_t
            self.scratch=np.empty(self.lib.clip_attention2_scratch_bytes(),dtype=np.uint8)
            self.attn_out=np.empty_like(self.norm_out)
            self.attention=self.mixed_attention

    def mixed_attention(self,qkv):
        if qkv.shape != (730,3840) or qkv.dtype != np.float32:
            raise ValueError("unexpected QKV shape/type")
        qkv=np.asfortranarray(qkv)
        if self.lib.clip_attention2_planar(qkv.ctypes.data,self.attn_out.ctypes.data,
                                            self.scratch.ctypes.data,self.threads):
            raise ValueError("nonfinite mixed attention")
        return self.attn_out

    def gelu(self, hidden):
        if hidden.shape != (730,5120) or hidden.dtype != np.float32:
            raise ValueError("unexpected MLP shape/type")
        if hidden.flags.f_contiguous and self.gelu_layout=="row":
            self.lib.clip_gelu2_planar(hidden.ctypes.data,self.hidden_out.ctypes.data,self.threads)
            return self.hidden_out
        if not (hidden.flags.c_contiguous or hidden.flags.f_contiguous) or not hidden.flags.writeable:
            hidden=hidden.copy(order="C")
        self.lib.clip_gelu2_linear(hidden.ctypes.data,self.threads)
        return hidden
