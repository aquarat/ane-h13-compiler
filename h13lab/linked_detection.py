"""Lower the 640x640 buffalo_l SCRFD-10G detector to two linked H13 programs.

The compiler emits planar FP16 convolutions with optional fused ReLU.
Program 1 is the backbone and the
three lateral 1x1 convolutions; program 2 is the rest of the neck and the
three heads, including an on-device piecewise-linear sigmoid. Between them
the host performs the two nearest-neighbour FPN upsamplings as pure copies.

Layout techniques:

* In the optional folded stem, surfaces wider than 160 are stored
  space-to-depth at 160x160. A fine convolution of stride s between forms
  ``fi`` and ``fo`` with ``s*fo == S*fi`` is an ordinary 3x3 coarse
  convolution of hardware stride S with phase-expanded weights (`coarse`).
  The host performs the 4x4 space-to-depth of the input image in this mode.
  Shipping presets use the native stem.
* 2x2 max pooling of the post-ReLU stem uses max(a,b) = b + relu(a-b) on the
  four phase planes of each channel.
* A 128-plane writer clears its unused output lanes. Placement follows that:
  the residual add of a <=64-channel block is fused into its second
  convolution by reading [X | Y] from one window; 88-channel blocks split
  their second convolution into two output groups whose partial results are
  written beside the matching shortcut half; 224-channel blocks use
  recognizer-style joint accumulation.
* Linear neck sums are never materialised when every consumer is linear:
  the consumer reads both terms in one window with duplicated weights.

`DetectorLowering.compile(model)` returns both programs and a JSON-safe layout
that the host glue in `linked_detector_host.py` uses.

Coefficient and L2 options are selected by preset:

* ``sparse_ops={"chan"}``: channel operations (max-pool levels, residual and
  neck sums, copies; `channel_op`) that are stride-one 1x1 tasks in whole
  16-lane groups use the compressed (presence-mask) coefficient body.
* ``palette_ops``: "chan" gives the remaining stride-one channel operations
  exact 8-bit palettes; "conv20", "conv40", ... give stride-one convolutions
  with outputs of that size 8-bit k-means palettes that keep an exact zero
  (``palette_fit="multistart-zero"``), so window gaps and unused lanes stay
  zero. Stride-two tasks stay dense.
* ``l2_window`` / ``l2_stride2``: routed_link's L2 staging window and
  stride-two L2 users, with ``resident`` and a reuse policy.

Row bands (``bands=H``, enabled in ``KIT_DEFAULT``):
program 1's native stem and max pool run in bands of H pool-output rows with
every intermediate band in L2 (``band_stem``). Placing band regions by
search (``band_l2="pack"``) fits 7-row bands. The compiler also supports
residual-block bands (``block_bands=``, ``band_chain``; opt-in, see
``KIT_D10FSCI``).
"""
from dataclasses import dataclass
import hashlib
import itertools
import struct

import numpy as np

from native_conv import align, spatial_program
from routed_link import L2_PROBE_LIMIT, Region, Task, link_routed
from tiling import Tiler

ZERO = ("zero", 0)
# The d10b6 and d10b7p presets run the stem and max pool in L2 bands.
# Searching their placement in d10b7p allows seven rows per band.
KIT_D7 = dict(real=True, point=True, tiling="measured", stem="native", resident="", unfold160=True, wide=True,
              pool=(16, 2, False), exact=False, heads="packed", l2="unique")
KIT_D10B6 = dict(KIT_D7, bands=6)
KIT_D10B7P = dict(KIT_D7, bands=7, band_l2="pack")
KIT_DEFAULT = KIT_D10B7P
# The always-on preset uses the stem in 7-row bands placed by search, and every residual
# block from 160 down to 40 in L2 row bands (sparse band channel ops, halo rows carried, read-only inputs copied
# in). Opt-in. Recommended for an always-on host at the boot level (Immich): 21-25% less energy above idle per
# call there, at about 1.2 ms (7%) more device time; not at level 5, where it costs more above idle.
KIT_D10FSCI = dict(KIT_D10B7P, band_sparse=True, band_carry=True, band_copy_in=True,
                   block_bands={"b160": 12, "e80": 8, "b80": 16, "e40": 10, "b40": 40})
KIT_ALWAYS_ON_BOOT = KIT_D10FSCI
# ``DetectorLowering(block_bands=)`` chain groups: program 1's residual blocks by task label,
# each banded on its own (``band_chain``).
BLOCK_CHAINS = {
    "b160": (("287", "290", "290:sum"), ("294", "297", "297:sum"), ("301", "304", "304:sum")),
    "e80": (("308", "314", "311:z", "311:sum"),),
    "b80": (("318", "321:z", "321:sum"), ("325", "328:z", "328:sum"), ("332", "335:z", "335:sum")),
    "e40": (("339", "345", "342:z", "342:sum"),),
    "b40": (("349", "352:z", "352:sum"),),
}
# Largest local staging of a band task that reads DRAM into L2 or L2 into DRAM (bytes); longer tasks are
# split into row chunks (``band_chain``).
BAND_STAGING = 192 << 10
# Task classes for ``DetectorLowering(palette_ops=, sparse_ops=)``.
PALETTE_OPS = frozenset(("chan", "conv20", "conv40", "conv80", "conv160", "conv320"))
SPARSE_OPS = frozenset(("chan",))


def channel_op(label):
    """Whether a task label names a channel operation: the max-pool levels,
    the residual, accumulation and neck sums and the neck copy, whose weights
    are 0 and +-1 on the centre tap (one or two nonzeros per output)."""
    last = label.rsplit(":", 1)[-1]
    return (label.startswith("maxpool-") or label in ("422a", "422b")
            or last in ("sum", "sum-hi", "sum-lo") or (last[:3] == "sum" and last[3:].isdigit()))


def plane_bytes(hw):
    return hw[0]*align(2*hw[1], 64)


def coarse(w, stride, pad, fi, fo, S):
    """Rewrite a fine OIHW convolution between space-to-depth forms.

    Stored channels are phase-major: ``(py*f+px)*C + c``. The result is a
    3x3 coarse kernel for hardware stride ``S`` and pad one.
    """
    co, ci, kh, kw = w.shape
    if stride*fo != S*fi:
        raise ValueError("forms and strides do not preserve the coarse grid")
    out = np.zeros((fo*fo*co, fi*fi*ci, 3, 3))
    for qy, qx, ky, kx in itertools.product(range(fo), range(fo), range(kh), range(kw)):
        ty, py = divmod(stride*qy+ky-pad, fi)
        tx, px = divmod(stride*qx+kx-pad, fi)
        if not (-1 <= ty <= 1 and -1 <= tx <= 1):
            raise ValueError("tap outside the coarse 3x3 window")
        o = (qy*fo+qx)*co
        i = (py*fi+px)*ci
        out[o:o+co, i:i+ci, ty+1, tx+1] += w[:, :, ky, kx]
    return out


def centre(m):
    """A [out,in] matrix as a 3x3 kernel using only the centre tap."""
    k = np.zeros((*m.shape, 3, 3))
    k[:, :, 1, 1] = m
    return k


def average_1x1(w):
    """2x2/2 average pool followed by a 1x1 convolution, as one stride-2 kernel."""
    k = np.zeros((*w.shape[:2], 3, 3))
    k[:, :, 1:, 1:] = w[:, :, :1, :1]/4
    return k


@dataclass(eq=False)
class Tensor:
    """Device placement of stored channels: one plane index each."""
    name: str
    region: str
    hw: tuple
    planes: np.ndarray
    base: int = 0
    form: int = 1
    ref: tuple = None  # (onnx value, stored->logical description) for diagnostics
    unit: float = 1.0  # stored value = unit * logical value

    @property
    def key(self):
        return (self.region, self.base, self.hw)

    def __len__(self):
        return len(self.planes)


@dataclass
class Term:
    src: Tensor
    src_idx: np.ndarray
    dst: Tensor
    dst_idx: np.ndarray
    weights: np.ndarray  # [len(dst_idx), len(src_idx), 3, 3]


@dataclass
class TaskInfo:
    label: str
    hw: tuple
    stride: int
    out_hw: tuple
    relu: bool
    macs: int
    source: tuple
    target: tuple
    kernel: int = 3
    cin: int = 128
    cout: int = 128
    coding: str = "dense"  # "dense", "sparse" or the palette fit


def terms(src, dst, w, src_idx=None, dst_idx=None):
    si = np.arange(len(src)) if src_idx is None else np.asarray(src_idx)
    di = np.arange(len(dst)) if dst_idx is None else np.asarray(dst_idx)
    if w.shape[:2] != (len(di), len(si)):
        raise ValueError(f"weight shape {w.shape} does not match {len(di)}x{len(si)}")
    return Term(src, si, dst, di, w)


class DetectorLowering:
    # Change of units for the laterals and every program-2 activation up to
    # the last head layer. Their logical magnitudes (rms 0.003-0.03) sit near
    # an absolute precision floor of the device arithmetic;
    # a power of two keeps every weight and bias rescaling exact.
    UNIT = 32.0

    def __init__(self, unit=UNIT, real=False, point=False, tiling="legacy", stem="phase", resident=(),
                 unfold160=False, wide=False, pool=(16, 2, False), exact=False, heads="device", l2="unique",
                 palette_ops=(), sparse_ops=(), l2_window=None, l2_stride2=False, bands=None, band_l2="reuse1",
                 block_bands=None, band_staging=BAND_STAGING, band_sparse=False, band_carry=False,
                 band_copy_in=False, band_y_only=False):
        """``real``: program each task with the channel window it actually uses
        instead of 128 lanes: input lanes with nonzero weights, and the whole
        16-lane groups holding its assigned output lanes (all 128 lanes for
        the external output)."""
        self.unit = float(unit)
        self.real = bool(real)
        # ``point``: stride-one tasks whose weights use only the centre tap get
        # the native 1x1 kernel (real channel windows only).
        self.point = bool(point) and self.real
        # ``tiling``: tile height and strip shape per task (see tiling.py).
        self.tiler = Tiler(tiling)
        # ``stem``: "phase" runs the 320x320 stem space-to-depth at 160x160;
        # "native" runs it at 320x320 from a planar 640x640 input (real
        # channel windows only).
        if stem not in ("phase", "native") or (stem == "native" and not self.real):
            raise ValueError("unknown stem lowering")
        self.stem_mode = stem
        # ``resident``: scratch regions kept in L2 ("auto": all that qualify).
        self.resident = resident
        # ``l2``: routed_link L2 placement policy for ``resident`` ("unique",
        # or "reuse1": shared ranges with Dependent 1, measured 2026-12-05).
        self.l2 = l2
        # ``unfold160``: the 160x160 blocks compute conv2 into its own planes
        # and sum relu(z + x) in a 1x1 task, instead of reading [x | y] in
        # conv2 (which doubles its input channels). ``wide``: task windows of
        # up to 512 planes, so the 20x20 stage runs each 224-channel conv as
        # one task (real channel windows only).
        if (unfold160 or wide) and not self.real:
            raise ValueError("unfold160 and wide need real channel windows")
        self.unfold160, self.wide = bool(unfold160), bool(wide)
        # ``pool`` (native stem): (channels per L1 group, L1 groups per L2
        # task, L3 split per L2 task). Smaller groups cut the block-diagonal
        # zeros the engine computes; (16, 2, False) is the default.
        n, k, split = pool
        if n not in (8, 16) or k < 1 or 4*n*k > (512 if wide else 128) or (split and n*k % 16):
            raise ValueError("unsupported pool grouping")
        self.pool = (n, k, bool(split))
        # ``exact``: program 1's stride-one tasks write exactly their live
        # output lanes instead of whole 16-lane groups (the linker still
        # rejects any read of a plane no task wrote; program 2's neck reads
        # windows spanning two producers, so it keeps whole groups).
        self.exact = bool(exact) and self.real
        # ``heads``: "device" computes the sigmoid on the engine (ramp bank
        # plus a mixing task) and writes 128-lane output windows; "packed"
        # writes one 32-lane window per level (class logits, boxes,
        # landmarks) and leaves the sigmoid to the host glue (real channel
        # windows only).
        if heads not in ("device", "packed") or (heads == "packed" and not self.real):
            raise ValueError("unknown head lowering")
        self.packed_heads = heads == "packed"
        self.window = 512 if self.wide else 128
        # ``sparse_ops`` / ``palette_ops`` (real channel windows
        # only): see the module docstring and ``coding``. The task windows,
        # tiles and splits stay the dense ones; only the coefficient encoding
        # changes, and the linker is asked explicitly for ``sparse`` and
        # ``palette``.
        palette_ops, sparse_ops = frozenset(palette_ops), frozenset(sparse_ops)
        unknown = (palette_ops - PALETTE_OPS) | (sparse_ops - SPARSE_OPS)
        if unknown:
            raise ValueError(f"unknown palette_ops/sparse_ops {sorted(unknown)}")
        if (palette_ops or sparse_ops) and not self.real:
            raise ValueError("palette_ops and sparse_ops need real channel windows")
        self.palette_ops, self.sparse_ops = palette_ops, sparse_ops
        # ``l2_window`` / ``l2_stride2`` (routed_link._keep_in_l2): a region
        # clears only the staging of tasks within W positions of its users,
        # and stride-two tasks may use L2. They need ``resident`` and a reuse
        # policy; the measured window is W = 2.
        if (l2_window is not None or l2_stride2) and (not resident or l2 == "unique"):
            raise ValueError("l2_window and l2_stride2 need resident regions and a reuse policy")
        self.l2_window, self.l2_stride2 = l2_window, bool(l2_stride2)
        # ``bands`` (7 in KIT_DEFAULT): run program 1's native stem and
        # max pool (277, 280, 283 and the three pool levels) in row bands of
        # that many 160-row output rows, every intermediate in L2 (see
        # ``band_stem``). Needs the native stem with the default pool and no
        # other resident regions.
        if bands is not None and (not isinstance(bands, int) or not 1 <= bands <= 160 or stem != "native"
                                  or self.pool != (16, 2, False) or resident or palette_ops or sparse_ops):
            raise ValueError("bands needs the native stem, pool=(16, 2, False), no other resident regions and dense "
                             "coefficients")
        self.bands = bands
        # ``band_l2`` selects the placement of the band regions:
        # "reuse1" (first fit, d10b6) or "pack" (``routed_link.pack_l2``, the
        # same separation and window rules).
        if band_l2 not in ("reuse1", "pack") or (band_l2 != "reuse1" and bands is None):
            raise ValueError("band_l2 is reuse1 or pack, with bands")
        self.band_l2 = band_l2
        # ``block_bands``: {chain group: band rows} for
        # the residual blocks in ``BLOCK_CHAINS`` (see ``band_chain``); needs
        # stem bands and the pack placement. ``band_staging`` bounds the local
        # staging of a band task that moves data between DRAM and L2.
        block_bands = dict(block_bands or {})
        if block_bands and (bands is None or band_l2 != "pack" or not self.unfold160 or not self.wide
                            or set(block_bands) - set(BLOCK_CHAINS)
                            or not all(isinstance(r, int) and r >= 1 for r in block_bands.values())):
            raise ValueError("block_bands needs stem bands, pack placement, unfold160, wide windows and known "
                             f"chain groups {sorted(BLOCK_CHAINS)}")
        self.block_bands, self.band_staging = block_bands, int(band_staging)
        # ``band_sparse``: band tasks that are stride-one
        # 1x1 channel operations or copies get the compressed coefficient body
        # where its measured rules allow (``band_sparse_ok``).
        if band_sparse and bands is None:
            raise ValueError("band_sparse needs bands")
        self.band_sparse = bool(band_sparse)
        # ``band_carry``: block bands carry the rows the
        # previous band already holds (y's halo, x's overlap) L2 to L2 with a 1x1
        # identity instead of recomputing or re-reading them (``band_chain``).
        if band_carry and not block_bands:
            raise ValueError("band_carry needs block_bands")
        self.band_carry = bool(band_carry)
        # ``band_copy_in``: scratch a banded chain only
        # reads is also copied into L2 per band (``band_chain``).
        if band_copy_in and not block_bands:
            raise ValueError("band_copy_in needs block_bands")
        self.band_copy_in = bool(band_copy_in)
        # ``band_y_only``: a banded chain keeps in L2 only
        # the scratch regions it writes before it reads them (y), so nothing is
        # copied in; [z | x] and the sums stay in DRAM.
        if band_y_only and (not block_bands or band_copy_in):
            raise ValueError("band_y_only needs block_bands and excludes band_copy_in")
        self.band_y_only = bool(band_y_only)
        self.reset()

    def coding(self, label, stride, kernel, cin, cout, out_hw):
        """The coefficient encoding of one task: None (dense), "sparse",
        "exact" (palette of the segment's own values) or "multistart-zero"
        (k-means palette keeping an exact zero)."""
        if stride != 1:
            return None
        if channel_op(label):
            if ("chan" in self.sparse_ops and kernel == 1 and cout % 16 == 0 and cout//16 % 2 == 0
                    and cout//16*cin % 8 == 0):
                return "sparse"
            return "exact" if "chan" in self.palette_ops else None
        if out_hw[0] == out_hw[1] and f"conv{out_hw[0]}" in self.palette_ops:
            return "multistart-zero"
        return None

    def options(self):
        """Record the non-default coefficient, L2 and row-band options."""
        out = {}
        if self.palette_ops:
            out["palette_ops"] = sorted(self.palette_ops)
        if self.sparse_ops:
            out["sparse_ops"] = sorted(self.sparse_ops)
        if self.l2_window is not None:
            out["l2_window"] = self.l2_window
        if self.l2_stride2:
            out["l2_stride2"] = True
        if self.bands is not None:
            out["bands"] = self.bands
        if self.band_l2 != "reuse1":
            out["band_l2"] = self.band_l2
        if self.block_bands:
            out["block_bands"] = dict(sorted(self.block_bands.items()))
            out["band_staging"] = self.band_staging
        if self.band_sparse:
            out["band_sparse"] = True
        if self.band_carry:
            out["band_carry"] = True
        if self.band_copy_in:
            out["band_copy_in"] = True
        if self.band_y_only:
            out["band_y_only"] = True
        return out

    def band_sparse_ok(self, label, kernel, stride, cin, cout):
        """Whether a band task takes the compressed coefficient body
        (``band_sparse``): a stride-one 1x1 channel operation or band copy in
        whole 16-lane groups with an even lane count per segment and whole
        eight-value groups per segment."""
        base = label.split("@")[0].split("#")[0]
        return (self.band_sparse and kernel == 1 and stride == 1
                and (channel_op(base) or base.startswith(("copy:", "carry:")))
                and cout % 16 == 0 and cout//16 % 2 == 0 and cout//16*cin % 8 == 0)

    def link_options(self):
        return dict(resident=self.resident, l2_policy=self.l2, palette=bool(self.palette_ops),
                    sparse=bool(self.sparse_ops), l2_window=self.l2_window, l2_stride2=self.l2_stride2)

    def reset(self):
        self.tasks = []
        self.recipes = []
        self.info = []
        self.programs = {}
        self.memory = {}
        self.tensors = {}
        self.writer = {}

    # ------------------------------------------------------------------ core
    def tensor(self, name, region, hw, planes, base=0, form=1, ref=None, host=False, unit=1.0):
        t = Tensor(name, region, tuple(hw), np.asarray(planes, int), base, form, ref, unit)
        if len(set(t.planes.tolist())) != len(t.planes) or t.planes.min() < 0:
            raise ValueError("duplicate or negative planes")
        if name in self.tensors:
            raise ValueError(f"tensor {name} declared twice")
        self.tensors[name] = t
        if host:
            mem = self.memory.setdefault(t.key, {})
            for s, p in enumerate(t.planes):
                mem[int(p)] = (name, s)
        return t

    def emit(self, label, src_key, src_first, stride, dst_key, dst_first, parts, bias=(), relu=False):
        """One task over a window of ``self.window`` lanes (128 unless ``wide``).
        ``parts`` are Terms, ``bias`` (Tensor, idx, values)."""
        region, base, hw = src_key
        oh, ow = ((n-1)//stride+1 for n in hw)
        if dst_key[2] != (oh, ow):
            raise ValueError(f"{label}: destination {dst_key[2]} != output {(oh, ow)}")
        W = self.window
        w = np.zeros((W, W, 3, 3))
        b = np.zeros(W)
        live = {}
        mem = self.memory.get(src_key, {})
        for t in parts:
            if t.src.key != src_key or t.dst.key != dst_key:
                raise ValueError(f"{label}: term {t.src.name}->{t.dst.name} outside the task surfaces")
            lanes_in = t.src.planes[t.src_idx] - src_first
            lanes_out = t.dst.planes[t.dst_idx] - dst_first
            if lanes_in.min() < 0 or lanes_in.max() >= W or lanes_out.min() < 0 or lanes_out.max() >= W:
                raise ValueError(f"{label}: {t.src.name}->{t.dst.name} outside the {W}-lane window")
            used = np.abs(t.weights).sum(axis=(0, 2, 3)) != 0
            for s, p, u in zip(t.src_idx, t.src.planes[t.src_idx], used):
                if u and mem.get(int(p)) != (t.src.name, int(s)):
                    raise ValueError(f"{label}: plane {p} of {region} holds {mem.get(int(p))}, "
                                     f"not {t.src.name}[{s}]")
            w[np.ix_(lanes_out, lanes_in)] += t.weights
            for s, lane in zip(t.dst_idx, lanes_out):
                if live.setdefault(int(lane), (t.dst.name, int(s))) != (t.dst.name, int(s)):
                    raise ValueError(f"{label}: output lane {lane} has two meanings")
        for t, idx, values in bias:
            lanes = t.planes[np.asarray(idx)] - dst_first
            b[lanes] += values
            for s, lane in zip(idx, lanes):
                if live.get(int(lane)) != (t.name, int(s)):
                    raise ValueError(f"{label}: bias on a lane without a term")
        w16 = w.astype("<f2")
        b16 = b.astype("<f2")
        if not (np.isfinite(w16).all() and np.isfinite(b16).all()):
            raise ValueError(f"{label}: coefficient outside FP16")
        # The external output takes a 128-lane window unless the heads are packed.
        lo_i, hi_i, lo_o, hi_o = 0, W, 0, (128 if dst_key[0] == "output" else W)
        if self.real:
            used = np.flatnonzero(np.abs(w16.astype(np.float32)).sum(axis=(0, 2, 3)))
            if len(used):
                lo_i, hi_i = int(used.min()), int(used.max())+1
            if dst_key[0] != "output" or (self.packed_heads and not self.in_p1):
                # Whole 16-lane groups of the old window: a later reader's
                # window may span the gap between two producers' lanes.
                lo_o, hi_o = min(live)//16*16, -(-(max(live)+1)//16)*16
                if self.exact and self.in_p1 and stride == 1 and max(live)+1-min(live) >= 16:
                    lo_o, hi_o = min(live), max(live)+1
                if stride == 2 and (hi_o-lo_o)//16 % 2:
                    # Widen the output window to an even lane count.
                    hi_o, lo_o = (hi_o+16, lo_o) if hi_o < W else (hi_o, lo_o-16)
        if W > 128 and (hi_o-lo_o > 256 or (live and max(live) >= hi_o)):
            raise ValueError(f"{label}: wide window writes lanes {lo_o}..{hi_o}")
        out = self.memory.setdefault(dst_key, {})
        for lane in range(W):
            if lo_o <= lane < hi_o:
                out[dst_first+lane] = live.get(lane, ZERO)
            if lane not in live and (w16[lane].any() or b16[lane]):
                raise ValueError(f"{label}: unassigned lane {lane} is nonzero")
        cin, cout = hi_i-lo_i, hi_o-lo_o
        w16 = np.ascontiguousarray(w16[lo_o:hi_o, lo_i:hi_i])
        b16 = np.ascontiguousarray(b16[lo_o:hi_o])
        kernel = 3
        if self.point and stride == 1 and not w16.astype(np.float32)[:, :, [0, 0, 0, 1, 1, 2, 2, 2],
                                                                     [0, 1, 2, 0, 2, 0, 1, 2]].any():
            kernel = 1
            w16 = np.ascontiguousarray(w16[:, :, 1:2, 1:2])
        wb, bb = w16.tobytes(), b16.tobytes()
        coding = self.coding(label, stride, kernel, cin, cout, (oh, ow))
        key = (hashlib.sha256(wb+bb).digest(), hw, stride, relu, cin, cout, kernel) + ((coding,) if coding else ())
        if key not in self.programs:
            estimate = (cin*align(hw[1], 8)*2+48)*hw[0]+(cout*align(ow, 8)*2+32)*oh
            rows = oh if hw[1] <= 32 and estimate <= 1 << 20 else 1
            shape = None
            if self.tiler.policy != "legacy":
                rows, shape = self.tiler.choose(hw, stride, kernel, cin, cout)
            if (cin, cout, kernel, shape, coding) == (128, 128, 3, None, None):
                self.programs[key] = spatial_program(wb, bb, hw, stride, rows, relu)
            elif coding is None:
                self.programs[key] = spatial_program(wb, bb, hw, stride, rows, relu,
                                                     kernel=kernel, cin=cin, cout=cout, shape=shape)
            else:
                self.programs[key] = spatial_program(wb, bb, hw, stride, rows, relu, kernel=kernel, cin=cin,
                                                     cout=cout, shape=shape, sparse=coding == "sparse",
                                                     palette=0 if coding == "sparse" else 8, palette_fit=coding)
        self.tasks.append(Task(self.programs[key], Region(region, base+(src_first+lo_i)*plane_bytes(hw)),
                               Region(dst_key[0], dst_key[1]+(dst_first+lo_o)*plane_bytes(dst_key[2]))))
        self.recipes.append(dict(weights=wb, bias=bb, kernel=kernel, coding=coding))
        for name, _ in set(live.values()):
            self.writer[name] = len(self.tasks)-1
        self.info.append(TaskInfo(label, hw, stride, (oh, ow), relu, oh*ow*cin*cout*kernel*kernel,
                                  (region, src_first+lo_i), (dst_key[0], dst_first+lo_o), kernel, cin, cout,
                                  coding or "dense"))

    def scratch(self, name, hw):
        return (name, 0, tuple(hw))

    # --------------------------------------------------------- model access
    def load(self, path):
        import onnx
        from onnx import numpy_helper
        model = onnx.load(path)
        if {o.domain: o.version for o in model.opset_import} != {"": 11}:
            raise ValueError("expected the opset-11 SCRFD graph")
        g = model.graph
        self.const = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in g.initializer
                      if t.data_type == onnx.TensorProto.FLOAT}
        self.nodes = {n.output[0]: n for n in g.node}
        self.consumers = {}
        for n in g.node:
            for i in n.input:
                self.consumers.setdefault(i, []).append(n)
        self.outputs = [o.name for o in g.output]
        if self.outputs != ["448", "471", "494", "451", "474", "497", "454", "477", "500"]:
            raise ValueError("unexpected detector outputs")

    def conv(self, name, source=None, kernel=None, stride=None):
        from onnx import helper
        n = self.nodes[name]
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        w = self.const[n.input[1]]
        b = self.const[n.input[2]] if len(n.input) > 2 else np.zeros(len(w))
        k = w.shape[-1]
        if (n.op_type != "Conv" or a.get("group", 1) != 1 or a.get("dilations", [1, 1]) != [1, 1]
                or a.get("pads", [0]*4) != [k//2]*4 or k not in (1, 3)):
            raise ValueError(f"{name}: unsupported convolution")
        if source is not None and n.input[0] != source:
            raise ValueError(f"{name}: expected input {source}, found {n.input[0]}")
        if kernel is not None and k != kernel:
            raise ValueError(f"{name}: expected kernel {kernel}")
        s = a.get("strides", [1, 1])[0]
        if stride is not None and s != stride:
            raise ValueError(f"{name}: expected stride {stride}")
        return w, b

    def scaled_conv(self, name, source, kernel, stride):
        """Weights and bias for an input and output both in units of 1/unit."""
        w, b = self.conv(name, source, kernel, stride)
        return w, b*self.unit

    def relu_of(self, name):
        users = self.consumers.get(name, [])
        if len(users) != 1 or users[0].op_type != "Relu":
            raise ValueError(f"{name}: expected a single ReLU consumer")
        return users[0].output[0]

    def add_of(self, a, b):
        users = [n for n in self.consumers.get(a, []) if n.op_type == "Add" and set(n.input) == {a, b}]
        if len(users) != 1:
            raise ValueError(f"expected Add({a},{b})")
        return users[0].output[0]

    def pool_of(self, name, op):
        from onnx import helper
        users = [n for n in self.consumers.get(name, []) if n.op_type == op]
        if len(users) != 1:
            raise ValueError(f"expected one {op} of {name}")
        a = {x.name: helper.get_attribute_value(x) for x in users[0].attribute}
        # Every pooled surface here has even height and width, so ceil mode
        # and pad exclusion never select a partial window.
        if (a.get("kernel_shape") != [2, 2] or a.get("strides") != [2, 2]
                or a.get("pads", [0]*4) != [0]*4 or a.get("ceil_mode", 0) != (op == "AveragePool")):
            raise ValueError(f"{users[0].output[0]}: unsupported pooling")
        return users[0].output[0]

    def path(self, start, end, ops):
        """Require start -> ops... -> end through single-consumer nodes."""
        name = start
        for op in ops:
            users = self.consumers.get(name, [])
            if len(users) != 1 or users[0].op_type != op:
                raise ValueError(f"{start}: expected {ops} to {end}")
            if op == "Transpose":
                from onnx import helper
                perm = [helper.get_attribute_value(a) for a in users[0].attribute if a.name == "perm"]
                if perm != [[2, 3, 0, 1]]:
                    raise ValueError(f"{start}: unexpected head transpose")
            name = users[0].output[0]
        if name != end:
            raise ValueError(f"{start}: reaches {name}, not {end}")

    # ------------------------------------------------------------- program 1
    def stem(self):
        """277/280/283 at 320 in 2x2 phases on 160, then the 2x2 max pool."""
        x0 = self.tensor("x0", "input", (160, 160), range(48), form=4, ref=("input.1", "s2d4"), host=True)
        w, b = self.conv("277", "input.1", 3, 2)
        a = self.tensor("279", "sA", (160, 160), range(112), form=2, ref=("279", "s2d2"))
        self.emit("277", x0.key, 0, 1, a.key, 0, [terms(x0, a, coarse(w, 2, 1, 4, 2, 1))],
                  [(a, range(112), np.tile(b, 4))], relu=True)
        if self.relu_of("277") != "279":
            raise ValueError("stem structure")
        w, b = self.conv("280", "279", 3, 1)
        bt = self.tensor("282", "sB", (160, 160), range(112), form=2, ref=("282", "s2d2"))
        self.emit("280", a.key, 0, 1, bt.key, 0, [terms(a, bt, coarse(w, 1, 1, 2, 2, 1))],
                  [(bt, range(112), np.tile(b, 4))], relu=True)
        w, b = self.conv("283", "282", 3, 1)
        full = coarse(w, 1, 1, 2, 2, 1)  # 224 stored outputs, phase-major
        if self.relu_of("283") != "285" or self.pool_of("285", "MaxPool") != "286":
            raise ValueError("stem structure")
        groups = []
        for g in range(2):
            rows = [ph*56+28*g+j for ph in range(4) for j in range(28)]
            m = self.tensor(f"285g{g}", f"sM{g}", (160, 160), range(112),
                            ref=("285", ("s2d2-group", g)))
            self.emit(f"283g{g}", bt.key, 0, 1, m.key, 0, [terms(bt, m, full[rows])],
                      [(m, range(112), np.tile(b[28*g:28*g+28], 4))], relu=True)
            groups.append(m)
        # Max of four non-negative phases: L1 [relu(a-b), b, relu(c-d), d],
        # L2 [relu(max(a,b)-max(c,d)), max(c,d)], L3 the sum.
        eye = np.eye(28)
        z = np.zeros((28, 28))
        l1m = np.block([[eye, -eye, z, z], [z, eye, z, z], [z, z, eye, -eye], [z, z, z, eye]])
        l2m = np.block([[eye, eye, -eye, -eye], [z, z, eye, eye]])
        level2 = self.tensor("286pairs", "sL2", (160, 160), range(112), ref=("286", "pairs"))
        for g, m in enumerate(groups):
            l1 = self.tensor(f"286l1g{g}", f"sL1{g}", (160, 160), range(112))
            self.emit(f"maxpool-l1g{g}", m.key, 0, 1, l1.key, 0, [terms(m, l1, centre(l1m))], relu=True)
            idx = range(56*g, 56*g+56)
            self.emit(f"maxpool-l2g{g}", l1.key, 0, 1, level2.key, 56*g,
                      [terms(l1, level2, centre(l2m), dst_idx=idx)], relu=True)
        return level2

    def stem_native(self):
        """277/280/283 at 320x320 from a planar 640x640 input, then the pool.

        The 2x2 pool reads the four taps of one stride-two 3x3 window: per
        channel L1 = [a, relu(b-a), c, relu(d-c)] (a, c are already
        non-negative), L2 = [relu((c+relu(d-c)) - (a+relu(b-a))), a+relu(b-a)]
        and L3 sums the pair. L1 and L2 are block diagonal over 16-channel
        groups; every stride-two output window is a whole number of 16-lane
        groups.
        """
        x0 = self.tensor("x0", "input", (640, 640), range(3), ref=("input.1", "planar"), host=True)
        w, b = self.conv("277", "input.1", 3, 2)
        if self.relu_of("277") != "279":
            raise ValueError("stem structure")
        a = self.tensor("279", "sA", (320, 320), range(28), ref=("279", "normal"))
        self.emit("277", x0.key, 0, 2, a.key, 0, [terms(x0, a, w)], [(a, range(28), b)], relu=True)
        w, b = self.conv("280", "279", 3, 1)
        bt = self.tensor("282", "sB", (320, 320), range(28), ref=("282", "normal"))
        self.emit("280", a.key, 0, 1, bt.key, 0, [terms(a, bt, w)], [(bt, range(28), b)], relu=True)
        w, b = self.conv("283", "282", 3, 1)
        if self.relu_of("283") != "285" or self.pool_of("285", "MaxPool") != "286":
            raise ValueError("stem structure")
        m = self.tensor("285", "sM", (320, 320), range(56), ref=("285", "normal"))
        self.emit("283", bt.key, 0, 1, m.key, 0, [terms(bt, m, w)], [(m, range(56), b)], relu=True)
        N, per, _ = self.pool
        S = 4*N
        groups = [(c0, min(N, 56-c0)) for c0 in range(0, 56, N)]
        l1 = self.tensor("286taps", "sL1", (160, 160), range(224), ref=("286", "taps"))
        for g, (c0, n) in enumerate(groups):
            k = np.zeros((4*n, n, 3, 3))
            for j in range(n):
                k[j, j, 1, 1] = 1                                  # a
                k[n+j, j, 1, 2], k[n+j, j, 1, 1] = 1, -1           # relu(b-a)
                k[2*n+j, j, 2, 1] = 1                              # c
                k[3*n+j, j, 2, 2], k[3*n+j, j, 2, 1] = 1, -1       # relu(d-c)
            self.emit(f"maxpool-l1g{g}", m.key, c0, 2, l1.key, S*g,
                      [terms(m, l1, k, src_idx=range(c0, c0+n), dst_idx=range(S*g, S*g+4*n))], relu=True)
        # L2 in windows of ``per`` groups (at most 128 inputs); level2 holds,
        # per window, the differences then the first maxima.
        level2 = self.tensor("286pairs", "sL2", (160, 160), range(112), ref=("286", "pairs"))
        l3 = np.zeros((56, 112))
        out = 0
        self.pool_windows = []
        for half in (tuple(range(g, min(g+per, len(groups)))) for g in range(0, len(groups), per)):
            chans = [(g, j) for g in half for j in range(groups[g][1])]
            src = [p for g in half for p in range(S*g, S*g+4*groups[g][1])]
            k = np.zeros((2*len(chans), len(src), 3, 3))
            col = {p: i for i, p in enumerate(src)}
            for r, (g, j) in enumerate(chans):
                n = groups[g][1]
                pa, pu, pc, pv = (S*g+q*n+j for q in range(4))
                k[r, [col[pc], col[pv], col[pa], col[pu]], 1, 1] = 1, 1, -1, -1
                k[len(chans)+r, [col[pa], col[pu]], 1, 1] = 1, 1
                c = groups[g][0]+j
                l3[c, out+r] = l3[c, out+len(chans)+r] = 1
            self.emit(f"maxpool-l2h{half[0]//per}", l1.key, S*half[0], 1, level2.key, out,
                      [terms(l1, level2, k, src_idx=src, dst_idx=range(out, out+2*len(chans)))], relu=True)
            self.pool_windows.append((out, 2*len(chans), [groups[g][0]+j for g, j in chans]))
            out += 2*len(chans)
        self.pool_sum = l3
        return level2

    def backbone(self):
        self.pool_sum = None
        level2 = self.stem_native() if self.stem_mode == "native" else self.stem()
        # 286 = sum of the two L2 lanes per channel, written for the first block.
        surf = self.scratch("S0", (160, 160))
        x = self.tensor("286", "S0", (160, 160), range(64, 120), ref=("286", "normal"))
        l3 = np.zeros((56, 112))
        for c in range(56):
            g, j = divmod(c, 28)
            l3[c, 56*g+j] = l3[c, 56*g+28+j] = 1
        if self.pool_sum is not None:
            l3 = self.pool_sum
        if self.pool_sum is not None and self.pool[2]:
            # One sum per L2 window: it reads only that window's pairs.
            for w, (first, n, chans) in enumerate(self.pool_windows):
                rows = np.asarray(chans)
                self.emit(f"maxpool-l3w{w}", level2.key, first, 1, surf, 0,
                          [terms(level2, x, centre(l3[np.ix_(rows, range(first, first+n))]),
                                 src_idx=range(first, first+n), dst_idx=rows)])
        else:
            self.emit("maxpool-l3", level2.key, 0, 1, surf, 0, [terms(level2, x, centre(l3))])
        # Layer 1: three 56-channel blocks at 160, residual fused into conv2.
        name = "286"
        for i in range(3):
            c1 = self.consumer_conv(name)
            w1, b1 = self.conv(c1, name, 3, 1)
            r1 = self.relu_of(c1)
            c2 = self.consumer_conv(r1)
            w2, b2 = self.conv(c2, r1, 3, 1)
            out = self.relu_of(self.add_of(c2, name))
            surf = x.key
            y = self.tensor(r1, x.region, x.hw, range(128, 184), ref=(r1, "normal"))
            self.emit(c1, surf, 0, 1, surf, 128, [terms(x, y, w1)], [(y, range(56), b1)], relu=True)
            nxt = self.scratch(f"S{i+1}", (160, 160))
            xn = self.tensor(out, nxt[0], nxt[2], range(64, 120), ref=(out, "normal"))
            if self.unfold160:
                # z just below x (planes 8..63), so the sum reads one window.
                z = self.tensor(c2, x.region, x.hw, range(8, 64), ref=(c2, "normal"))
                self.emit(c2, surf, 128, 1, surf, 0, [terms(y, z, w2)], [(z, range(56), b2)])
                one = centre(np.eye(56))
                self.emit(c2+":sum", surf, 0, 1, nxt, 0, [terms(z, xn, one), terms(x, xn, one)], relu=True)
            else:
                self.emit(c2, surf, 64, 1, nxt, 0, [terms(y, xn, w2), terms(x, xn, centre(np.eye(56)))],
                          [(xn, range(56), b2)], relu=True)
            x, name = xn, out
        if name != "307":
            raise ValueError("layer 1 structure")
        x = self.layer88(x, 0, "307", (80, 80), "R")
        if self.current != "338":
            raise ValueError("layer 2 structure")
        x338 = x
        x = self.layer88(x, 128, "338", (40, 40), "Q")
        if self.current != "355":
            raise ValueError("layer 3 structure")
        x355 = x
        x379 = self.layer224(x355)
        return x338, x355, x379

    def consumer_conv(self, name, kernel=None, stride=None):
        users = [n for n in self.consumers.get(name, []) if n.op_type == "Conv"
                 and (kernel is None or self.const[n.input[1]].shape[-1] == kernel)
                 and (stride is None or self._stride(n) == stride)]
        if len(users) != 1:
            raise ValueError(f"expected one convolution of {name}, found {[n.output[0] for n in users]}")
        return users[0].output[0]

    def split88(self, region, hw, name, ref):
        """X layout for 88-channel blocks: [channels 44..87 | channels 0..43] at 128."""
        planes = np.array([172+c if c < 44 else 128+c-44 for c in range(88)])
        return self.tensor(name, region, hw, planes, ref=(ref, "normal"))

    def residual88(self, y, x, w2, b2, out_surface, out_name, label):
        """relu(conv(y) + x) for 88 channels, X in its split layout."""
        surf = x.key
        if self.wide:
            # One conv task writes z just below x (same split order), and one
            # 1x1 task sums the 176-plane window.
            zplanes = np.array([84+c if c < 44 else 40+c-44 for c in range(88)])
            z = self.tensor(label+":z", x.region, x.hw, zplanes)
            self.emit(label+":z", y.key, 0, 1, surf, 0, [terms(y, z, w2)], [(z, range(88), b2)])
            xn = self.split88(out_surface[0], out_surface[2], out_name, out_name)
            one = centre(np.eye(88))
            self.emit(label+":sum", surf, 0, 1, out_surface, 0, [terms(z, xn, one), terms(x, xn, one)], relu=True)
            return xn
        zplanes = np.array([216+c if c < 44 else 84+c-44 for c in range(88)])
        z = self.tensor(label+":z", x.region, x.hw, zplanes)
        hi, lo = np.arange(44, 88), np.arange(44)
        self.emit(label+":z-hi", y.key, 0, 1, surf, 0, [terms(y, z, w2[hi], dst_idx=hi)], [(z, hi, b2[hi])])
        self.emit(label+":z-lo", y.key, 0, 1, surf, 216, [terms(y, z, w2[lo], dst_idx=lo)], [(z, lo, b2[lo])])
        xn = self.split88(out_surface[0], out_surface[2], out_name, out_name)
        one = centre(np.eye(44))
        self.emit(label+":sum-hi", surf, 84, 1, out_surface, 128,
                  [terms(z, xn, one, hi, hi), terms(x, xn, one, hi, hi)], relu=True)
        self.emit(label+":sum-lo", surf, 172, 1, out_surface, 172,
                  [terms(z, xn, one, lo, lo), terms(x, xn, one, lo, lo)], relu=True)
        return xn

    def layer88(self, x, first, name, hw, prefix):
        """A stride-2 88-channel stage: downsample block, then identity blocks."""
        c1 = self.consumer_conv(name, 3, 2)
        w1, b1 = self.conv(c1, name, 3, 2)
        r1 = self.relu_of(c1)
        pool = self.pool_of(name, "AveragePool")
        sc = self.consumer_conv(pool)
        ws, bs = self.conv(sc, pool, 1, 1)
        c2 = self.consumer_conv(r1)
        w2, b2 = self.conv(c2, r1, 3, 1)
        out = self.relu_of(self.add_of(c2, sc))
        ykey = self.scratch(prefix.lower()+"y", hw)
        y = self.tensor(r1, ykey[0], hw, range(88), ref=(r1, "normal"))
        self.emit(c1, x.key, first, 2, ykey, 0, [terms(x, y, w1)], [(y, range(88), b1)], relu=True)
        surf = self.scratch(prefix+"1", hw)
        shortcut = self.split88(surf[0], hw, sc, sc)
        self.emit(sc, x.key, first, 2, surf, 128, [terms(x, shortcut, average_1x1(ws))],
                  [(shortcut, range(88), bs)])
        nxt = self.scratch(prefix+"2", hw)
        x = self.residual88(y, shortcut, w2, b2, nxt, out, c2)
        name, i = out, 2
        while True:
            convs = [n for n in self.consumers.get(name, []) if n.op_type == "Conv"
                     and self.const[n.input[1]].shape[-1] == 3 and n.output[0] in self.nodes
                     and self._stride(n) == 1]
            if not convs:
                break
            c1 = convs[0].output[0]
            w1, b1 = self.conv(c1, name, 3, 1)
            r1 = self.relu_of(c1)
            c2 = self.consumer_conv(r1)
            w2, b2 = self.conv(c2, r1, 3, 1)
            out = self.relu_of(self.add_of(c2, name))
            y = self.tensor(r1, ykey[0], hw, range(88), ref=(r1, "normal"))
            self.emit(c1, x.key, 128, 1, ykey, 0, [terms(x, y, w1)], [(y, range(88), b1)], relu=True)
            i += 1
            x = self.residual88(y, x, w2, b2, self.scratch(f"{prefix}{i}", hw), out, c2)
            name = out
        self.current = name
        return x

    def _stride(self, node):
        from onnx import helper
        for a in node.attribute:
            if a.name == "strides":
                return helper.get_attribute_value(a)[0]
        return 1

    def accumulate(self, label, partials, dst_key, dst_first, dst, dst_idx, relu, hw):
        """Sum <=64-lane partial terms pairwise through joint surfaces.

        ``partials``: list of (src_key, src_first, stride, make) where
        ``make(partial_tensor)`` returns (terms, biases) for the same output
        channels. The last finish writes
        ``dst[dst_idx]`` at ``dst_first``.
        """
        n = len(dst_idx)
        if n > 64 or len(partials) < 2:
            raise ValueError("accumulation needs at least two partials of <=64 lanes")
        acc = None
        for k, (skey, sfirst, stride, make) in enumerate(partials):
            joint = self.scratch(f"{label}:j{max(k-1, 0)}", hw)
            # Real channel windows keep the two partials adjacent, so the sum
            # reads no unwritten planes between them.
            lane0 = 0 if k == 0 else (n if self.real else 64)
            part = self.tensor(f"{label}:p{k}", joint[0], hw, range(lane0, lane0+n))
            parts, biases = make(part)
            self.emit(f"{label}:p{k}", skey, sfirst, stride, joint, lane0, parts, biases)
            if k == 0:
                acc = part
                continue
            last = k+1 == len(partials)
            one = centre(np.eye(n))
            if last:
                tgt, tfirst, tt, ti = dst_key, dst_first, dst, dst_idx
            else:
                nj = self.scratch(f"{label}:j{k}", hw)
                tt = self.tensor(f"{label}:s{k}", nj[0], hw, range(n))
                tgt, tfirst, ti = nj, 0, np.arange(n)
            self.emit(f"{label}:sum{k}", joint, 0, 1, tgt, tfirst,
                      [terms(acc, tt, one, dst_idx=ti), terms(part, tt, one, dst_idx=ti)],
                      relu=relu and last)
            acc = tt

    def dense224(self, label, inputs, out_key, out_name, ref, relu, cout=224):
        """out = act(sum_i conv_i(inputs_i)) in 64-channel groups.

        ``inputs``: list of (tensor, first, stride, weights[cout, len(window channels)], bias or None,
        channel indices of the tensor within that window).
        """
        hw = out_key[2]
        planes = np.arange(cout)
        dst = self.tensor(out_name, out_key[0], hw, planes, ref=(ref, "normal") if ref else None)
        for g0 in range(0, cout, 64):
            idx = np.arange(g0, min(cout, g0+64))
            partials = []
            for t, first, stride, w, bias, chans in inputs:
                def make(part, t=t, w=w, bias=bias, chans=chans, idx=idx):
                    parts = [terms(t, part, w[idx], src_idx=chans)]
                    biases = [(part, range(len(idx)), bias[idx])] if bias is not None else []
                    return parts, biases
                partials.append((t.key, first, stride, make))
            self.accumulate(f"{label}g{g0}", partials, out_key, g0, dst, idx, relu, hw)
        return dst

    def layer224_wide(self, x):
        """Stage 4 at 20x20 with one task per 224-channel convolution.

        Two alternating regions hold [z | x] (x at planes 224..447): conv2
        writes z below the block input and one 1x1 task sums relu(z + x).
        The first block's shortcut takes the place of x.
        """
        name = "355"
        c1 = self.consumer_conv(name, 3, 2)
        w1, b1 = self.conv(c1, name, 3, 2)
        r1 = self.relu_of(c1)
        pool = self.pool_of(name, "AveragePool")
        sc = self.consumer_conv(pool)
        ws, bs = self.conv(sc, pool, 1, 1)
        c2 = self.consumer_conv(r1)
        w2, b2 = self.conv(c2, r1, 3, 1)
        out = self.relu_of(self.add_of(c2, sc))
        hw = (20, 20)
        one = centre(np.eye(224))
        regions = [self.scratch("x20a", hw), self.scratch("x20b", hw)]
        ykey = self.scratch("a20", hw)
        y = self.tensor(r1, ykey[0], hw, range(224), ref=(r1, "normal"))
        self.emit(c1, x.key, 128, 2, ykey, 0, [terms(x, y, w1)], [(y, range(224), b1)], relu=True)
        joint = regions[1]
        z = self.tensor(c2, joint[0], hw, range(224), ref=(c2, "normal"))
        self.emit(c2, ykey, 0, 1, joint, 0, [terms(y, z, w2)], [(z, range(224), b2+bs)])
        s = self.tensor(sc, joint[0], hw, range(224, 448), ref=(sc, "normal"))
        self.emit(sc, x.key, 128, 2, joint, 224, [terms(x, s, average_1x1(ws))])
        xn = self.tensor(out, regions[0][0], hw, range(224, 448), ref=(out, "normal"))
        self.emit(c2+":sum", joint, 0, 1, regions[0], 0, [terms(z, xn, one), terms(s, xn, one)], relu=True)
        name, x, k = out, xn, 0
        while True:
            convs = [n for n in self.consumers.get(name, []) if n.op_type == "Conv"
                     and self.const[n.input[1]].shape[-1] == 3]
            if not convs:
                break
            c1 = convs[0].output[0]
            w1, b1 = self.conv(c1, name, 3, 1)
            r1 = self.relu_of(c1)
            c2 = self.consumer_conv(r1)
            w2, b2 = self.conv(c2, r1, 3, 1)
            out = self.relu_of(self.add_of(c2, name))
            k += 1
            ykey = self.scratch(f"y20{k}", hw)
            y = self.tensor(r1, ykey[0], hw, range(224), ref=(r1, "normal"))
            here, there = regions[(k+1) % 2], regions[k % 2]
            self.emit(c1, x.key, 224, 1, ykey, 0, [terms(x, y, w1)], [(y, range(224), b1)], relu=True)
            z = self.tensor(c2, here[0], hw, range(224), ref=(c2, "normal"))
            self.emit(c2, ykey, 0, 1, here, 0, [terms(y, z, w2)], [(z, range(224), b2)])
            xn = self.tensor(out, there[0], hw, range(224, 448), ref=(out, "normal"))
            self.emit(c2+":sum", here, 0, 1, there, 0, [terms(z, xn, one), terms(x, xn, one)], relu=True)
            x, name = xn, out
        if name != "379":
            raise ValueError("layer 4 structure")
        return x

    def layer224(self, x):
        """Stage 4 at 20x20 (224 channels): joint accumulation."""
        if self.wide:
            return self.layer224_wide(x)
        name = "355"
        c1 = self.consumer_conv(name, 3, 2)
        w1, b1 = self.conv(c1, name, 3, 2)
        r1 = self.relu_of(c1)
        pool = self.pool_of(name, "AveragePool")
        sc = self.consumer_conv(pool)
        ws, bs = self.conv(sc, pool, 1, 1)
        c2 = self.consumer_conv(r1)
        w2, b2 = self.conv(c2, r1, 3, 1)
        out = self.relu_of(self.add_of(c2, sc))
        hw = (20, 20)
        xchans = np.arange(88)  # x tensor's stored channels, located by its planes
        ykey = self.scratch("a20", hw)
        y = self.tensor(r1, ykey[0], hw, range(224), ref=(r1, "normal"))
        for half in range(2):
            idx = np.arange(112*half, 112*half+112)
            self.emit(f"{c1}h{half}", x.key, 128, 2, ykey, 112*half, [terms(x, y, w1[idx], dst_idx=idx)],
                      [(y, idx, b1[idx])], relu=True)
        windows = [(y, 0, np.arange(112)), (y, 112, np.arange(112, 224))]
        inputs = [(t, first, 1, w2[:, chans], b2+bs if first == 0 else None, chans) for t, first, chans in windows]
        inputs.append((x, 128, 2, average_1x1(ws), None, xchans))
        xn = self.dense224(c2, inputs, self.scratch("x20a", hw), out, out, True)
        name, x = out, xn
        k = 0
        while True:
            convs = [n for n in self.consumers.get(name, []) if n.op_type == "Conv"
                     and self.const[n.input[1]].shape[-1] == 3]
            if not convs:
                break
            c1 = convs[0].output[0]
            w1, b1 = self.conv(c1, name, 3, 1)
            r1 = self.relu_of(c1)
            c2 = self.consumer_conv(r1)
            w2, b2 = self.conv(c2, r1, 3, 1)
            out = self.relu_of(self.add_of(c2, name))
            k += 1
            win = [(x, 0, np.arange(128)), (x, 128, np.arange(128, 224))]
            y = self.dense224(c1, [(t, f, 1, w1[:, ch], b1 if f == 0 else None, ch) for t, f, ch in win],
                              self.scratch(f"y20{k}", hw), r1, r1, True)
            ywin = [(y, 0, np.arange(128)), (y, 128, np.arange(128, 224))]
            inputs = [(t, f, 1, w2[:, ch], b2 if f == 0 else None, ch) for t, f, ch in ywin]
            # The residual is an identity partial from the window holding each group.
            xn = self.tensor(out, f"x20{'bc'[k-1]}", hw, range(224), ref=(out, "normal"))
            okey = xn.key
            for g0 in range(0, 224, 64):
                idx = np.arange(g0, min(224, g0+64))
                partials = []
                for t, f, s, w, bias, ch in inputs:
                    def make(part, t=t, w=w, bias=bias, ch=ch, idx=idx):
                        return ([terms(t, part, w[idx], src_idx=ch)],
                                [(part, range(len(idx)), bias[idx])] if bias is not None else [])
                    partials.append((t.key, f, s, make))
                first = 0 if g0+len(idx) <= 128 else 128
                def ident(part, idx=idx, first=first):
                    return [terms(x, part, centre(np.eye(len(idx))), src_idx=idx)], []
                partials.append((x.key, first, 1, ident))
                self.accumulate(f"{c2}g{g0}", partials, okey, g0, xn, idx, True, hw)
            x, name = xn, out
        if name != "379":
            raise ValueError("layer 4 structure")
        return x

    def lateral(self, x, first, name, chans, out_key, out_first, out_name):
        """A lateral 1x1 written to program 1's output, in units of 1/unit."""
        w, b = self.conv(name, None, 1, 1)
        w, b = w*self.unit, b*self.unit
        hw = out_key[2]
        dst = self.tensor(out_name, out_key[0], hw, np.arange(56)+out_first, base=out_key[1],
                          ref=(out_name, "normal"), unit=self.unit)
        if len(chans) <= 128 or self.wide:
            self.emit(name, x.key, first, 1, out_key, out_first,
                      [terms(x, dst, centre(w[:, chans, 0, 0]), src_idx=chans)], [(dst, range(56), b)])
            return dst
        partials = []
        for f, ch in ((0, np.arange(128)), (128, np.arange(128, 224))):
            def make(part, f=f, ch=ch):
                return ([terms(x, part, centre(w[:, ch, 0, 0]), src_idx=ch)],
                        [(part, range(56), b)] if f == 0 else [])
            partials.append((x.key, f, 1, make))
        self.accumulate(name, partials, out_key, out_first, dst, np.arange(56), False, hw)
        return dst

    STEM_LABELS = ("277", "280", "283", "maxpool-l1g0", "maxpool-l1g1", "maxpool-l1g2", "maxpool-l1g3",
                   "maxpool-l2h0", "maxpool-l2h1", "maxpool-l3")

    def band_stem(self, rows):
        """Replace program 1's first ten tasks (the native stem and the max
        pool, ``STEM_LABELS``) by row bands, in place.

        Band k computes rows [a, b) of the pool output S0 (160x160, at most
        ``rows`` rows) and works back through the chain: the pool levels
        need the same rows of taps and pairs; the first level (stride two,
        taps only at kernel rows 1-2) reads sM rows [2a, 2b) with pads (1, 0);
        283 and 280 read one more row each side (pads 1 only at the image
        edges); 277 (stride two) reads input rows [2r0-1, 2r1) of the
        640-row input through a band view. Every intermediate band is its own
        L2 region ("sA@k", ...), read and written whole by full-height tiles;
        only the input band and the S0 band (a band view of the 160-row
        tensor) are in DRAM. The coefficients are d7's, task by task.
        Returns the region names to keep resident."""
        n = len(self.STEM_LABELS)
        if tuple(i.label for i in self.info[:n]) != self.STEM_LABELS:
            raise ValueError("bands: unexpected stem task order")
        old = list(zip(self.tasks[:n], self.info[:n], self.recipes[:n]))
        tasks, info, recipes, names = [], [], [], []
        start = 0
        k = 0
        while start < 160:
            a, b = start, min(160, start+rows)
            m0, m1 = 2*a, 2*b                                   # sM rows (283 output)
            s0, s1 = max(0, m0-1), min(320, m1+1)               # sB rows (280 output)
            r0, r1 = max(0, s0-1), min(320, s1+1)               # sA rows (277 output)
            out_rows = {"sA": (r0, r1), "sB": (s0, s1), "sM": (m0, m1), "sL1": (a, b), "sL2": (a, b)}
            for task, ti, rc in old:
                src, dst = ti.source[0], ti.target[0]
                o0, o1 = out_rows[dst] if dst in out_rows else (a, b)
                oh = o1-o0
                if ti.label == "277":
                    i0, i1, vpad = max(0, 2*o0-1), 2*o1, (int(o0 == 0), 0)
                elif ti.stride == 2:                            # pool level 1: taps rows 1-2 only
                    i0, i1, vpad = 2*o0, 2*o1, (1, 0)
                elif rc["kernel"] == 3:
                    i0, i1 = max(0, o0-1), min(ti.hw[0], o1+1)
                    vpad = (int(o0 == 0), int(o1 == ti.hw[0]))
                else:
                    i0, i1, vpad = o0, o1, None
                h, w = i1-i0, ti.hw[1]
                src_l2, dst_l2 = src in out_rows, dst in out_rows
                kw = dict(kernel=rc["kernel"], cin=ti.cin, cout=ti.cout, shape=2, vpad=vpad)
                if self.band_sparse_ok(ti.label, rc["kernel"], ti.stride, ti.cin, ti.cout):
                    kw["sparse"] = True
                if src == "input":
                    kw["source_rows"] = ti.hw[0]
                    src_region = Region("input", ti.source[1]*plane_bytes(ti.hw)+i0*align(2*w, 64))
                else:
                    src_region = Region(f"{src}@{k}", ti.source[1]*plane_bytes((h, w)))
                ow = ti.out_hw[1]
                if dst_l2:
                    dst_region = Region(f"{dst}@{k}", ti.target[1]*plane_bytes((oh, ow)))
                else:
                    kw["result_rows"] = ti.out_hw[0]
                    dst_region = Region(dst, ti.target[1]*plane_bytes(ti.out_hw)+o0*align(2*ow, 64))
                limit = 1 << 24 if src_l2 and dst_l2 else L2_PROBE_LIMIT
                program = spatial_program(rc["weights"], rc["bias"], (h, w), ti.stride, oh, ti.relu,
                                          staging_limit=limit, **kw)
                tasks.append(Task(program, src_region, dst_region))
                info.append(TaskInfo(f"{ti.label}@{k}", (h, w), ti.stride, (oh, ow), ti.relu,
                                     oh*ow*ti.cin*ti.cout*rc["kernel"]**2, ti.source, ti.target, rc["kernel"],
                                     ti.cin, ti.cout, "sparse" if kw.get("sparse") else ti.coding))
                recipes.append(rc)
                for name in (src_region.name, dst_region.name):
                    if "@" in name and name not in names:
                        names.append(name)
            start, k = b, k+1
        self.tasks[:n], self.info[:n], self.recipes[:n] = tasks, info, recipes
        self.writer = {name: i+len(tasks)-n for name, i in self.writer.items()}
        return names

    @staticmethod
    def _band_input_rows(ti, kernel, weights, o0, o1):
        """Input rows [i0, i1) and vertical pads a band task needs for output
        rows [o0, o1) of ``ti`` (pads None for a 1x1). A 3x3 whose top kernel
        row is all zero reads from row s*o0 with a top pad, as the stem's
        first pool level does."""
        if kernel == 1:
            return o0, o1, None
        s, h = ti.stride, ti.hw[0]
        w = np.frombuffer(weights, "<f2").reshape(ti.cout, ti.cin, 3, 3)
        top = int(o0 == 0 or not w[:, :, 0].any())
        i0 = s*o0-1+top
        bottom = int(s*(o1-1)+1 >= h)
        i1 = h if bottom else s*(o1-1)+2
        if i0 < 0 or (i1-i0+top+bottom-3)//s+1 != o1-o0:
            raise ValueError(f"{ti.label}: band rows {o0}..{o1} do not map to input rows")
        return i0, i1, (top, bottom)

    def band_chain(self, labels, rows, tag):
        """Run the consecutive program-1 tasks ``labels`` (one residual block)
        in bands of ``rows`` output rows, in place; return the L2 region names.

        A scratch region the chain writes and nobody reads after it (y, and z
        beside the block's input x) is kept in L2: one region per band and per
        group of planes that the chain's task windows connect. Planes of such a
        region that the chain reads before writing (x, written by the previous
        block in DRAM) are first copied into the band's region by 1x1 identity
        tasks. Regions read after the chain (the block output) stay in DRAM and
        are written as band views. Working back from each band's output rows,
        every task computes the rows its readers need (a 3x3 needs one more row
        each side, with pads only at the image edges), so the arithmetic of
        each output row is the unbanded task's. Tasks moving rows between DRAM
        and L2 are split into row chunks whose local staging stays within
        ``band_staging``. Uses band views, vertical
        pads 0/1, L2 regions read and written at row offsets by full-height
        tiles."""
        n = len(labels)
        s = next((i for i, t in enumerate(self.info) if t.label == labels[0]), None)
        if s is None or tuple(t.label for t in self.info[s:s+n]) != tuple(labels):
            raise ValueError(f"band_chain: tasks {labels} are not consecutive")
        old = list(zip(self.tasks[s:s+n], self.info[s:s+n], self.recipes[s:s+n]))
        wr = lambda ti: (ti.target[1], ti.target[1]+ti.cout)
        rd = lambda ti: (ti.source[1], ti.source[1]+ti.cin)
        meet = lambda p, q: p[0] < q[1] and q[0] < p[1]
        # Regions whose chain-written planes are read after the chain stay in DRAM.
        written = {}
        for _, ti, _ in old:
            written.setdefault(ti.target[0], []).append(wr(ti))
        keep = set()
        for region, spans in written.items():
            live = list(spans)
            for ti in self.info[s+n:]:
                if ti.source[0] == region and any(meet(rd(ti), p) for p in live):
                    live = None
                    break
                if ti.target[0] == region:
                    live = [p for p in live if not (wr(ti)[0] <= p[0] and p[1] <= wr(ti)[1])]
            if live is not None and region not in ("output",):
                keep.add(region)
        if self.band_copy_in:
            # Scratch the chain only reads (the stride-two blocks' input) is copied into L2 band by band too,
            # so its readers need no source staging and the rows are read from DRAM once.
            keep |= {ti.source[0] for _, ti, _ in old} - set(written) - {"input"}
        if self.band_y_only:
            # Only regions the chain writes before reading anything of them (y) stay in L2; [z | x] stays in
            # DRAM, so nothing is copied in.
            for region in list(keep):
                seen = []
                for _, ti, _ in old:
                    if ti.source[0] == region and not any(a <= rd(ti)[0] and rd(ti)[1] <= b for a, b in seen):
                        keep.discard(region)
                        break
                    if ti.target[0] == region:
                        seen.append(wr(ti))
        outs = {ti.out_hw for _, ti, _ in old if ti.target[0] not in keep}
        # A DRAM region the chain writes and reads again must be read row for row (1x1, stride one): band k
        # holds only its own rows of it.
        if len(outs) != 1 or any(ti.source[0] == ti2.target[0] and ti.source[0] not in keep
                                 and meet(rd(ti), wr(ti2)) and (ti.kernel, ti.stride) != (1, 1)
                                 for _, ti, _ in old for _, ti2, _ in old):
            raise ValueError("band_chain: one DRAM output size, and DRAM regions written in the chain are read "
                             "only by 1x1 tasks")
        out_h = outs.pop()[0]
        # Plane groups per kept region: windows of the chain's tasks that overlap.
        groups = {}
        for region in keep:
            spans = sorted([wr(ti) for _, ti, _ in old if ti.target[0] == region]
                           + [rd(ti) for _, ti, _ in old if ti.source[0] == region])
            merged = []
            for a, b in spans:
                if merged and a < merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            groups[region] = merged

        def group(region, span):
            g = [q for q in groups[region] if q[0] <= span[0] and span[1] <= q[1]]
            return g[0]
        # Copies: planes of a kept region read before the chain writes them.
        copies = {}
        for j, (_, ti, _) in enumerate(old):
            if ti.source[0] not in keep:
                continue
            need = [rd(ti)]
            for _, tp, _ in old[:j]:
                if tp.target[0] == ti.source[0]:
                    a, b = wr(tp)
                    need = [q for p in need for q in ((p[0], min(p[1], a)), (max(p[0], b), p[1])) if q[0] < q[1]]
            for p in need:
                key = (ti.source[0], group(ti.source[0], rd(ti)))
                c = copies.get(key)
                copies[key] = (min(c[0], p[0]), max(c[1], p[1])) if c else p
        for (region, g), (p0, p1) in copies.items():
            lanes = -(-(p1-p0)//16)*16
            if any(tp.target[0] == region and meet(wr(tp), (p0, p0+lanes)) for _, tp, _ in old) or p0+lanes > g[1]:
                # Widen the group if the copy's whole lanes run past it.
                if any(tp.target[0] == region and meet(wr(tp), (p0, p0+lanes)) for _, tp, _ in old):
                    raise ValueError(f"band_chain: the copy of {region} planes {p0}..{p1} overlaps a chain writer")
                groups[region] = [(q[0], max(q[1], p0+lanes)) if q == g else q for q in groups[region]]
        copies = {(region, group(region, (p0, p1))): (p0, p1) for (region, g), (p0, p1) in copies.items()}

        def staging(ti, rows_out, h_in, src_dram, dst_dram):
            w, ow = ti.hw[1], ti.out_hw[1]
            size = 0
            if src_dram:
                size = (ti.cin*2*align(w, 8)+48)*min(h_in, (rows_out-1)*ti.stride+3)
                size = align(2*size, 64) if w > 32 else size
            if dst_dram:
                size = max(size, (ti.cout*2*align(ow, 8)+32)*rows_out)
            return size

        tasks, info, recipes, names = [], [], [], []
        prev, prev_span = {}, {}
        for k, a in enumerate(range(0, out_h, rows)):
            b = min(out_h, a+rows)
            req = [None]*n      # rows a task's output holds in this band (computed or carried)
            comp = [None]*n     # rows it computes (None: all carried)
            inrows = [None]*n
            carry = {}

            def split(key, r):
                """With ``band_carry``, the top rows the previous band already
                holds are carried over (L2 to L2) instead of recomputed."""
                p = prev.get(key) if self.band_carry else None
                if p and p[0] <= r[0] < p[1]:
                    carry[key] = (r[0], min(r[1], p[1]))
                    return (p[1], r[1]) if p[1] < r[1] else None
                return r
            for j in reversed(range(n)):
                ti, rc = old[j][1], old[j][2]
                if ti.target[0] not in keep:
                    req[j] = comp[j] = (a, b)
                else:
                    spans = [inrows[q][:2] for q in range(j+1, n) if inrows[q] is not None
                             and old[q][1].source[0] == ti.target[0] and meet(rd(old[q][1]), wr(ti))]
                    if not spans:
                        raise ValueError(f"band_chain: nobody in the chain reads {ti.label}")
                    req[j] = (min(p[0] for p in spans), max(p[1] for p in spans))
                    comp[j] = split(("t", j), req[j])
                if comp[j] is not None:
                    inrows[j] = self._band_input_rows(ti, rc["kernel"], rc["weights"], *comp[j])
            copy_rows, copy_comp = {}, {}
            for key, (p0, p1) in copies.items():
                spans = [inrows[q][:2] for q in range(n) if inrows[q] is not None
                         and old[q][1].source[0] == key[0] and meet(rd(old[q][1]), (p0, p1))]
                copy_rows[key] = (min(p[0] for p in spans), max(p[1] for p in spans))
                copy_comp[key] = split(("c", key), copy_rows[key])
            # Rows each band region holds: every row a task writes or reads there.
            span = {}
            def grow(key, r0, r1):
                c = span.get(key)
                span[key] = (min(c[0], r0), max(c[1], r1)) if c else (r0, r1)
            for j, (_, ti, _) in enumerate(old):
                if ti.target[0] in keep:
                    grow((ti.target[0], group(ti.target[0], wr(ti))), *req[j])
                if ti.source[0] in keep and inrows[j] is not None:
                    grow((ti.source[0], group(ti.source[0], rd(ti))), *inrows[j][:2])
            for key, r in copy_rows.items():
                grow(key, *r)

            def region(name, plane0, r0, hw, l2):
                """Region and band-view rows for plane0 / row r0 of a chain tensor."""
                if l2:
                    g = group(name, (plane0, plane0+1))
                    lo, hi = span[(name, g)]
                    rname = f"{name}.{g[0]}@{tag}{k}"
                    if rname not in names:
                        names.append(rname)
                    return Region(rname, (plane0-g[0])*plane_bytes((hi-lo, hw[1])) + (r0-lo)*align(2*hw[1], 64)), hi-lo
                return Region(name, plane0*plane_bytes(hw) + r0*align(2*hw[1], 64)), hw[0]

            def put(label, ti, rc, weights, bias, o0, o1, shape, src_l2, dst_l2):
                i0, i1, vpad = self._band_input_rows(ti, rc["kernel"], weights, o0, o1)
                src, src_rows = region(ti.source[0], ti.source[1], i0, ti.hw, src_l2)
                dst, dst_rows = region(ti.target[0], ti.target[1], o0, ti.out_hw, dst_l2)
                h_in = i1-i0
                limit = 1 << 24 if src_l2 and dst_l2 else L2_PROBE_LIMIT
                kw = dict(kernel=rc["kernel"], cin=ti.cin, cout=ti.cout, shape=shape, vpad=vpad,
                          source_rows=src_rows, result_rows=dst_rows)
                if self.band_sparse_ok(label, rc["kernel"], ti.stride, ti.cin, ti.cout):
                    kw["sparse"] = True
                program = spatial_program(weights, bias, (h_in, ti.hw[1]), ti.stride, o1-o0, ti.relu,
                                          staging_limit=limit, **kw)
                tasks.append(Task(program, src, dst))
                info.append(TaskInfo(label, (h_in, ti.hw[1]), ti.stride, (o1-o0, ti.out_hw[1]), ti.relu,
                                     (o1-o0)*ti.out_hw[1]*ti.cin*ti.cout*rc["kernel"]**2, ti.source, ti.target,
                                     rc["kernel"], ti.cin, ti.cout, "sparse" if kw.get("sparse") else ti.coding))
                recipes.append(dict(rc, weights=weights, bias=bias))

            def chunked(label, ti, rc, o0, o1, shape, src_l2, dst_l2):
                c = o1-o0
                if src_l2 != dst_l2:
                    def need(c):
                        i0, i1, _ = self._band_input_rows(ti, rc["kernel"], rc["weights"], o0, o0+c)
                        return staging(ti, c, i1-i0, not src_l2, not dst_l2)
                    while c > 1 and need(c) > self.band_staging:
                        c -= 1
                pieces = -(-(o1-o0)//c)
                cuts = [o0+(o1-o0)*q//pieces for q in range(pieces+1)]
                for q in range(pieces):
                    put(label if pieces == 1 else f"{label}#{q}", ti, rc, rc["weights"], rc["bias"], cuts[q],
                        cuts[q+1], shape, src_l2, dst_l2)

            def identity(lanes, cin):
                eye = np.zeros((lanes, cin), np.float16)
                eye[np.arange(cin), np.arange(cin)] = 1
                return dict(weights=eye.tobytes(), bias=bytes(2*lanes), kernel=1, coding=None)

            def surface(name):
                return next(ti.hw if ti.source[0] == name else ti.out_hw for _, ti, _ in old
                            if name in (ti.source[0], ti.target[0]))
            # Carried rows first: a 1x1 identity from the previous band's region into this one.
            for key in sorted(carry, key=str):
                c0, c1 = carry[key]
                if key[0] == "t":
                    ti = old[key[1]][1]
                    name, p0, lanes, hw = ti.target[0], ti.target[1], ti.cout, ti.out_hw
                    label = ti.label
                else:
                    (name, g), (p0, p1) = key[1], copies[key[1]]
                    lanes, hw, label = -(-(p1-p0)//16)*16, surface(name), f"copy:{name}"
                g = group(name, (p0, p0+1))
                plo, phi = prev_span[(name, g)]
                src = Region(f"{name}.{g[0]}@{tag}{k-1}",
                             (p0-g[0])*plane_bytes((phi-plo, hw[1])) + (c0-plo)*align(2*hw[1], 64))
                dst, dst_rows = region(name, p0, c0, hw, True)
                kw = dict(kernel=1, cin=lanes, cout=lanes, shape=2, source_rows=phi-plo, result_rows=dst_rows)
                clabel = f"carry:{label}@{tag}{k}"
                if self.band_sparse_ok(clabel, 1, 1, lanes, lanes):
                    kw["sparse"] = True
                rc = identity(lanes, lanes)
                tasks.append(Task(spatial_program(rc["weights"], rc["bias"], (c1-c0, hw[1]), 1, c1-c0,
                                                  False, staging_limit=1 << 24, **kw), src, dst))
                info.append(TaskInfo(clabel, (c1-c0, hw[1]), 1, (c1-c0, hw[1]), False, (c1-c0)*hw[1]*lanes*lanes,
                                     (name, p0), (name, p0), 1, lanes, lanes, "sparse" if kw.get("sparse") else "dense"))
                recipes.append(rc)
            for (name, g), (p0, p1) in sorted(copies.items()):
                # The copy reads DRAM ``name`` (written before the chain) into this band's region.
                if copy_comp[(name, g)] is None:
                    continue
                lanes = -(-(p1-p0)//16)*16
                hw = surface(name)
                ti = TaskInfo(f"copy:{name}", hw, 1, hw, False, 0, (name, p0), (name, p0), 1, p1-p0, lanes)
                chunked(f"copy:{name}@{tag}{k}", ti, identity(lanes, p1-p0), *copy_comp[(name, g)], 2, False, True)
            for j, (task, ti, rc) in enumerate(old):
                if comp[j] is None:
                    continue
                shape = struct.unpack_from("<I", task.program, 4096+0x15c)[0] >> 8 & 7
                chunked(f"{ti.label}@{tag}{k}", ti, rc, *comp[j], shape, ti.source[0] in keep,
                        ti.target[0] in keep)
            prev = {("t", j): req[j] for j in range(n) if old[j][1].target[0] in keep}
            prev.update({("c", key): r for key, r in copy_rows.items()})
            prev_span = span
        self.tasks[s:s+n], self.info[s:s+n], self.recipes[s:s+n] = tasks, info, recipes
        self.writer = {name: i if i < s else i+len(tasks)-n if i >= s+n else s+len(tasks)-1
                       for name, i in self.writer.items()}
        return names

    def program1(self):
        self.reset()
        self.in_p1 = True
        x338, x355, x379 = self.backbone()
        band_regions = self.band_stem(self.bands) if self.bands is not None else None
        base = 0
        outputs = {}
        for name, x, first, chans, hw in (("380", x338, 128, np.arange(88), (80, 80)),
                                          ("381", x355, 128, np.arange(88), (40, 40)),
                                          ("382", x379, 0, np.arange(224), (20, 20))):
            key = ("output", base, hw)
            if self.nodes[name].input[0] != {"380": "338", "381": "355", "382": "379"}[name]:
                raise ValueError("lateral structure")
            t = self.lateral(x, first, name, chans, key, 0, name)
            outputs[name] = dict(hw=list(hw), base=base, planes=t.planes.tolist())
            base += 128*plane_bytes(hw)
        for group, rows in sorted(self.block_bands.items()):
            for c, labels in enumerate(BLOCK_CHAINS[group]):
                band_regions += self.band_chain(labels, rows, f"{group}c{c}b")
        if self.stem_mode == "native":
            in_hw, form, in_bytes = (640, 640), 1, 3*plane_bytes((640, 640))
        else:
            in_hw, form, in_bytes = (160, 160), 4, 128*plane_bytes((160, 160))
        options = self.link_options()
        if band_regions is not None:
            # Row bands: later input readers sit between S0's band producers
            # and its first full-height reader, so every input reader gets
            # the dependent-read mode (check_read_order).
            options.update(resident=band_regions, l2_policy=self.band_l2, l2_window=2, l2_stride2=True,
                           l2_footprint=True, bands=True, input_dependency=True)
            if self.band_sparse:
                options["sparse"] = True
        program, stats = link_routed(self.tasks, input_bytes=in_bytes,
                                     output_bytes=base, scratch_limit=64 << 20, cache_hints=True, **options)
        layout = dict(input=dict(hw=list(in_hw), base=0, form=form, channels=3,
                                 planes=self.tensors["x0"].planes.tolist()),
                      input_bytes=in_bytes, outputs=outputs, output_bytes=base)
        return program, stats, layout

    # ------------------------------------------------------------- program 2
    def program2(self):
        self.reset()
        self.in_p1 = False
        if any(self.nodes[k].op_type != "Resize" for k in ("401", "421")):
            raise ValueError("neck structure")
        if (self.nodes["401"].input[0], self.nodes["421"].input[0]) != ("382", "402"):
            raise ValueError("neck structure")
        if self.add_of("381", "401") != "402" or self.add_of("380", "421") != "422":
            raise ValueError("neck structure")
        i80, i40, i20 = (80, 80), (40, 40), (20, 20)
        b80 = 0
        b40 = 240*plane_bytes(i80)
        b20 = b40+128*plane_bytes(i40)
        nbytes = b20+128*plane_bytes(i20)
        k80, k40, k20 = ("input", b80, i80), ("input", b40, i40), ("input", b20, i20)
        ins = {}

        def host(name, key, planes, source, factor):
            t = self.tensor(name, key[0], key[2], planes, base=key[1], host=True, unit=self.unit)
            ins[name] = dict(source=source, upsample=factor, hw=list(key[2]), base=key[1],
                             planes=t.planes.tolist())
            return t
        t380 = host("380", k80, range(56), "380", 1)
        u2 = host("up2(381)", k80, range(56, 112), "381", 2)
        u3 = host("up4(382)", k80, range(112, 168), "382", 4)
        t381 = host("381", k40, range(56), "381", 1)
        u1 = host("up2(382)", k40, range(56, 112), "382", 2)
        t382 = host("382", k20, range(56), "382", 1)
        eye = centre(np.eye(56))
        # 422 = 380 + up2(402) = 380 + up2(381) + up4(382); 423 = conv(422).
        j = self.scratch("n80", i80)
        s1 = self.tensor("380+up2(381)", j[0], i80, range(56))
        self.emit("422a", k80, 0, 1, j, 0, [terms(t380, s1, eye), terms(u2, s1, eye)])
        s2 = self.tensor("up4(382)copy", j[0], i80, range(64, 120))
        self.emit("422b", k80, 112, 1, j, 64, [terms(u3, s2, eye)])
        w, b = self.scaled_conv("423", "422", 3, 1)
        n423 = self.tensor("423", "p80", i80, range(56), ref=("423", "normal"), unit=self.unit)
        self.emit("423", j, 0, 1, n423.key, 0, [terms(s1, n423, w), terms(s2, n423, w)],
                  [(n423, range(56), b)])
        # 424 = conv(381 + up2(382)); 427 = 424 + 426 is only read linearly.
        w, b = self.scaled_conv("424", "402", 3, 1)
        k = self.scratch("k40", i40)
        n424 = self.tensor("424", k[0], i40, range(56), ref=("424", "normal"), unit=self.unit)
        self.emit("424", k40, 0, 1, k, 0, [terms(t381, n424, w), terms(u1, n424, w)], [(n424, range(56), b)])
        w, b = self.scaled_conv("426", "423", 3, 2)
        n426 = self.tensor("426", k[0], i40, range(64, 120), ref=("426", "normal"), unit=self.unit)
        self.emit("426", n423.key, 0, 2, k, 64, [terms(n423, n426, w)], [(n426, range(56), b)])
        if self.add_of("424", "426") != "427" or self.add_of("425", "428") != "429":
            raise ValueError("neck structure")
        w, b = self.scaled_conv("430", "427", 3, 1)
        n430 = self.tensor("430", "p40", i40, range(56), ref=("430", "normal"), unit=self.unit)
        self.emit("430", k, 0, 1, n430.key, 0, [terms(n424, n430, w), terms(n426, n430, w)],
                  [(n430, range(56), b)])
        w, b = self.scaled_conv("425", "382", 3, 1)
        k2 = self.scratch("k20", i20)
        n425 = self.tensor("425", k2[0], i20, range(56), ref=("425", "normal"), unit=self.unit)
        self.emit("425", k20, 0, 1, k2, 0, [terms(t382, n425, w)], [(n425, range(56), b)])
        w, b = self.scaled_conv("428", "427", 3, 2)
        n428 = self.tensor("428", k2[0], i20, range(64, 120), ref=("428", "normal"), unit=self.unit)
        self.emit("428", k, 0, 2, k2, 64, [terms(n424, n428, w), terms(n426, n428, w)],
                  [(n428, range(56), b)])
        w, b = self.scaled_conv("431", "429", 3, 1)
        n431 = self.tensor("431", "p20", i20, range(56), ref=("431", "normal"), unit=self.unit)
        self.emit("431", k2, 0, 1, n431.key, 0, [terms(n425, n431, w), terms(n428, n431, w)],
                  [(n431, range(56), b)])
        outputs = {}
        base = 0
        for level, (src, hw) in enumerate(((n423, i80), (n430, i40), (n431, i20))):
            key = ("output", base, hw)
            outputs.update(self.head(level, src, key))
            base += (32 if self.packed_heads else 130)*plane_bytes(hw)
        # Several P2 tasks read the external input after task 0; give them the
        # scratch readers' dependent-read mode.
        program, stats = link_routed(self.tasks, input_bytes=nbytes, output_bytes=base,
                                     scratch_limit=64 << 20, cache_hints=True, input_dependency=True,
                                     **self.link_options())
        self.p2_input_bytes = nbytes
        layout = dict(inputs=ins, input_bytes=nbytes, outputs=outputs, output_bytes=base, unit=self.unit)
        return program, stats, layout

    def head(self, level, src, out_key):
        hw = src.hw
        stride = (8, 16, 32)[level]
        score, box, kps = (self.outputs[level+3*i] for i in range(3))
        x, name = src, src.name
        for i in range(3):
            c = self.consumer_conv(name) if i else [n.output[0] for n in self.consumers[name]
                                                    if n.op_type == "Conv" and self._stride(n) == 1
                                                    and self.relu_of_safe(n.output[0])][0]
            w, b = self.scaled_conv(c, name, 3, 1)
            r = self.relu_of(c)
            y = self.tensor(r, f"h{stride}{'aba'[i]}", hw, range(80), ref=(r, "normal"), unit=self.unit)
            self.emit(c, x.key, 0, 1, y.key, 0, [terms(x, y, w)], [(y, range(80), b)], relu=True)
            x, name = y, r
        convs = {}
        for n in self.consumers[name]:
            convs[n.output[0]] = n
        cls, reg, lmk = sorted(convs)
        wc, bc = self.conv(cls, name, 3, 1)
        wr, br = self.conv(reg, name, 3, 1)
        wk, bk = self.conv(lmk, name, 3, 1)
        mul = self.consumers[reg]
        if len(mul) != 1 or mul[0].op_type != "Mul":
            raise ValueError("head structure")
        self.path(cls, score, ["Transpose", "Reshape", "Sigmoid"])
        self.path(reg, box, ["Mul", "Transpose", "Reshape"])
        self.path(lmk, kps, ["Transpose", "Reshape"])
        if (len(wc), len(wr), len(wk)) != (2, 8, 20):
            raise ValueError("expected two anchors per cell")
        scale = float(self.const[[i for i in mul[0].input if i != reg][0]])
        if self.packed_heads:
            # One task: class logits in lanes 0-1, boxes 2-9, landmarks 10-29
            # (a 32-lane window); the host applies the sigmoid to lanes 0-1.
            heads = self.tensor(f"{cls}+{reg}+{lmk}", out_key[0], hw, range(30), base=out_key[1])
            w = np.concatenate([wc, wr*scale, wk])/self.unit
            b = np.concatenate([bc, br*scale, bk])
            self.emit(f"{cls}+{reg}+{lmk}", x.key, 0, 1, out_key, 0, [terms(x, heads, w)], [(heads, range(30), b)])
            return {score: dict(hw=list(hw), base=out_key[1], planes=[0, 1], cols=1, activation="sigmoid"),
                    box: dict(hw=list(hw), base=out_key[1], planes=list(range(2, 10)), cols=4),
                    kps: dict(hw=list(hw), base=out_key[1], planes=list(range(10, 30)), cols=10)}
        # Piecewise-linear sigmoid on knots -8..8 every 0.5:
        # f(s) = v0 + sum_k d_k (relu(2s-2t_k) - relu(2s-2t_k-1)).
        knots = np.arange(-8.0, 8.5, 0.5)
        values = 1/(1+np.exp(-knots))
        d = np.diff(values)
        ramp = self.tensor(f"{cls}:ramps", f"c{stride}", hw, range(128))
        wl = np.zeros((128, 80, 3, 3))
        bl = np.zeros(128)
        for kk in range(32):
            for a in range(2):
                for j in range(2):
                    lane = (kk*2+a)*2+j
                    wl[lane] = 2*wc[a]/self.unit
                    bl[lane] = 2*bc[a]-2*knots[kk]-j
        self.emit(cls+":ramps", x.key, 0, 1, ramp.key, 0, [terms(x, ramp, wl)], [(ramp, range(128), bl)],
                  relu=True)
        sig = self.tensor(score, out_key[0], hw, range(2), base=out_key[1], ref=(cls, "sigmoid"))
        ws = np.zeros((2, 128))
        for kk in range(32):
            for a in range(2):
                ws[a, (kk*2+a)*2] = d[kk]
                ws[a, (kk*2+a)*2+1] = -d[kk]
        self.emit(cls+":sigmoid", ramp.key, 0, 1, out_key, 0, [terms(ramp, sig, centre(ws))],
                  [(sig, range(2), np.full(2, values[0]))], relu=True)
        rk = self.tensor(f"{box}+{kps}", out_key[0], hw, range(2, 30), base=out_key[1])
        wrk = np.concatenate([wr*scale, wk])/self.unit
        brk = np.concatenate([br*scale, bk])
        self.emit(reg+"+"+lmk, x.key, 0, 1, out_key, 2, [terms(x, rk, wrk)], [(rk, range(28), brk)])
        return {score: dict(hw=list(hw), base=out_key[1], planes=[0, 1], cols=1),
                box: dict(hw=list(hw), base=out_key[1], planes=list(range(2, 10)), cols=4),
                kps: dict(hw=list(hw), base=out_key[1], planes=list(range(10, 30)), cols=10)}

    def relu_of_safe(self, name):
        users = self.consumers.get(name, [])
        return len(users) == 1 and users[0].op_type == "Relu"

    def compile(self, model):
        self.load(model)
        p1, s1, l1 = self.program1()
        debug1 = (list(self.info), dict(self.tensors), dict(self.writer), s1)
        p2, s2, l2 = self.program2()
        debug2 = (list(self.info), dict(self.tensors), dict(self.writer), s2)
        layout = dict(model="det_10g 640x640", programs=[
            dict(file="p1.anec", sha256=hashlib.sha256(p1).hexdigest(), tasks=s1["descriptors"],
                 stats=s1, **l1),
            dict(file="p2.anec", sha256=hashlib.sha256(p2).hexdigest(), tasks=s2["descriptors"],
                 stats=s2, **l2)])
        if self.options():
            layout["options"] = self.options()
        self.debug = (debug1, debug2)
        return (p1, p2), layout
