"""Lower the buffalo_l recognizer with real channel counts and fused channel ops.

Every task is a planar FP16 convolution whose input and output surfaces hold
exactly the channels it reads and writes (``spatial_program(cin=, cout=)``),
so a 64-channel layer no longer pays for 128 lanes.

Block structure (IResNet): ``x -> BN -> conv1 -> PReLU -> conv2 (+ shortcut)
-> Add``. Placement keeps, per block, one surface ``[front | x | 1]`` where
``x`` is the block input, followed by a constant plane of ones that the
producer writes as an extra output lane (zero weights, bias one):

* BN is folded into conv1: its scale into conv1's weights, its shift into the
  weights of the ones plane, ``sum_c w[o,c,ky,kx]*shift[c]``. The engine pads
  every input plane with zeros, so border outputs see exactly the zero padding
  that ONNX applies after BN.
* PReLU ``prelu="split"``: one 1x1 task writes ``[relu(y), relu(-y)]`` and a
  second mixes ``relu(y) - a*relu(-y)``. ``prelu="relu"``: conv1 writes y, one
  1x1 task writes relu(y) beside it and a second mixes
  ``a*y + (1-a)*relu(y)`` (half the split's outputs; channels that do not fit
  one mix task fall back to the split). ``prelu="fold"``: conv1 writes both
  signs directly and the mix is folded into conv2's weights.
* Add ``add="task"``: conv2 writes ``z`` beside ``x`` (or beside the shortcut
  result) and one 1x1 task sums them. ``add="fold"``: conv2 also reads ``x``
  with identity (or shortcut) weights on its centre tap.

``ones="persist"``: blocks of one resolution alternate between two surfaces,
so each surface's ones plane is written once and later adds write exactly
``cout`` channels (no 17th lane group). ``limits`` raises the per-task caps
(input channels, lanes on surfaces narrower than 14) to what was measured;
``split="greedy"`` cuts an output range into the widest 3x3 task that fits
plus the rest instead of equal parts.

``stream`` (default "all"): every 512-output task with a 7x7 output in one
tile runs as one 32-lane task in stream mode (word 0x15c bit 2) instead of
several 16-lane tasks; ``stream=False`` restores the split tasks.

``resident`` (default "auto") with ``l2`` (default "reuse1"): every scratch
region that qualifies stays in the engine's L2 between tasks, regions with
disjoint lifetimes share ranges and their readers wait on the producer
(SourceCfg Dependent 1). With ``l2_window=2`` and ``l2_stride2=True`` (the
defaults introduced in "v8") a region only has to clear the staging of
tasks near its lifetime, and stride-two tasks may use L2 too.
``l2_window=None, l2_stride2=False`` restores "v7r"; ``resident=()``
restores the stream program that keeps every intermediate in DRAM ("v7").

``palette_ops`` (default: channel operations exactly, plus
k-means palettes for the 7x7 and 14x14 convolutions, "v9cw14"): 8-bit
palettized coefficients. ``palette_ops={"chan", "conv7", "stream"}`` gives
the more accurate "v9cw", ``palette_ops=()`` the dense "v8".

``sparse_ops={"chan"}`` (the "v10s" default): the channel
operations that are stride-one 1x1 tasks in whole 16-lane groups (not
stream mode) get the compressed (presence-mask) coefficient body instead
of a palette; the rest stays as ``palette_ops`` says. ``sparse_ops=()``
gives "v9cw14".

The final projection runs on the host (``fc="cpu"``): the program ends at the
last block output and ``host_projection`` folds the trailing BN, Gemm and BN
into one matrix and bias.
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np

from native_conv import align, spatial_program
from tiling import Tiler
from routed_link import Region, Task, link_routed

SEGMENT_LIMIT = 65536
MAX_CIN = 513
MAX_LANES = 16


def plane_bytes(hw):
    return hw[0] * align(2 * hw[1], 64)


@dataclass(frozen=True)
class Surface:
    name: str
    hw: tuple

    def at(self, plane):
        return Region(self.name, plane * plane_bytes(self.hw))


@dataclass
class TaskInfo:
    label: str
    hw: tuple
    out_hw: tuple
    cin: int
    cout: int
    kernel: int
    stride: int
    relu: bool
    rows: int
    macs: int = field(init=False)

    def __post_init__(self):
        self.macs = self.cin * self.cout * self.kernel ** 2 * self.out_hw[0] * self.out_hw[1]


@dataclass
class Block:
    x: str
    bn: tuple          # scale, shift (FP64)
    w1: np.ndarray
    b1: np.ndarray
    slope: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    stride: int
    shortcut: tuple    # (w, b) of the 1x1 stride-2 conv, or None
    out: str


LIMITS = dict(cin=MAX_CIN, lanes=MAX_LANES, narrow_lanes=8)
# Wider channel limits for greedy task splitting on T6001.
MEASURED_LIMITS = dict(cin=1025, lanes=MAX_LANES, narrow_lanes=MAX_LANES)
# ``RealRecognizer(palette_ops=)``: task classes that may get 8-bit palettes.
CHANNEL_OPS = frozenset(("relu", "split", "mix", "add", "copy"))
PALETTE_OPS = frozenset(("chan", "stream", "conv7", "conv14", "conv28", "conv56", "conv112"))
# The v9cw14 palette classes.
DEFAULT_PALETTE_OPS = frozenset(("chan", "conv7", "conv14", "stream"))
# ``RealRecognizer(sparse_ops=)``: task classes that may get the sparse body.
SPARSE_OPS = frozenset(("chan",))


class RealRecognizer:
    def __init__(self, prelu="split", add="task", point="auto", fc="cpu", rows="auto", tiling="legacy",
                 resident="auto", ones="each", split="even", limits=None, stem="split", stream="all",
                 chan="dense", l2="reuse1", palette=0, l2_window=2, l2_stride2=True, palette_ops=None,
                 sparse_ops=None):
        # The default: sparse
        # channel operations on top of the v9cw14 palettes ("v10s"). An
        # explicit ``palette_ops`` or ``palette`` keeps its old program
        # (no sparse body unless asked), so v9cw, v8 and v7r rebuild as
        # before; ``sparse_ops=()`` gives v9cw14.
        if sparse_ops is None:
            sparse_ops = ("chan",) if palette_ops is None and not palette else ()
        self.tiler = Tiler(tiling)
        # ``chan="grouped"`` (CPU replay only; rejected at link): the ReLU
        # copy, the PReLU mix and the residual add of up to 256 channels run
        # as grouped 1x1 tasks (one group per output channel) instead of
        # dense 1x1 tasks with diagonal weights; tasks that also write a
        # ones plane stay dense.
        if chan not in ("dense", "grouped"):
            raise ValueError("unknown channel-operation lowering")
        self.chan = chan
        # ``resident`` / ``l2``: scratch regions kept in the engine's L2 and
        # the linker's placement policy. The default is "auto" with "reuse1": every region
        # that qualifies shares L2 ranges, Dependent 1 after its producer
        # (the "v7r" program). ``resident=()`` restores the stream
        # program without L2 residency ("v7"); "unique" gives every region
        # its own range.
        if l2 not in ("unique", "reuse1"):
            raise ValueError("unknown L2 policy")
        self.l2 = l2
        # ``l2_window`` places each region above the staging of the tasks
        # within that many positions of its lifetime only; ``l2_stride2``
        # admits stride-two users (routed_link._keep_in_l2). The default
        # is 2 and True:
        # measured "v8" program. ``l2_window=None, l2_stride2=False``
        # restores v7r.
        self.l2_window, self.l2_stride2 = l2_window, l2_stride2
        # ``palette``: 8 or 4 makes the
        # stride-one stream tasks (the weight-bound 7x7 stage) use per-segment
        # palettized coefficients (native_coefficients.pack_palettized).
        # Only the measured 8-bit format is accepted at link time.
        if palette not in (0, 4, 8):
            raise ValueError("palette bits must be 0, 4 or 8")
        self.palette = palette
        # ``palette_ops``: task classes whose stride-one tasks get 8-bit
        # palettized coefficients. The default (None) is
        # DEFAULT_PALETTE_OPS, the measured "v9cw14" palette selection,
        # unless the ``palette=`` option is given.
        # Fallbacks: {"chan", "conv7", "stream"} ("v9cw", more accurate)
        # and () ("v8", dense). "chan": the channel operations (ReLU
        # copy, PReLU split and mix, residual add and copy), whose diagonal
        # weights take few values per segment, so each palette holds them
        # exactly (raises otherwise). "conv7", "conv14", ...: convolutions
        # (stem, conv1, conv2, shortcut) with outputs of that size, k-means
        # palettes (best of nine starts, ``kmeans1d``). Stream (32-lane)
        # tasks stay dense unless "stream" is named too; stride-two tasks always stay
        # dense. Task splits are the dense ones, so the program has the same
        # tasks.
        if palette_ops is None:
            palette_ops = () if palette else DEFAULT_PALETTE_OPS
        palette_ops = frozenset(palette_ops)
        if palette_ops - PALETTE_OPS:
            raise ValueError(f"unknown palette_ops {sorted(palette_ops - PALETTE_OPS)}")
        if palette_ops and (palette or not palette_ops - {"stream"}):
            raise ValueError("palette_ops needs a task class and excludes palette")
        self.palette_ops = palette_ops
        # ``sparse_ops``:
        # "chan" packs the channel operations that are stride-one 1x1
        # non-stream tasks with whole 16-lane groups in the sparse body
        # (presence masks and nonzero halfwords, 0x2c bit 5 and 0x240 bit
        # 8 as at stride two) instead of a palette; the others (ones-plane
        # writers, stream tasks) keep what ``palette_ops`` gives them. The
        # weights are exact, the task split is unchanged, and the linker
        # is asked explicitly for ``sparse``.
        sparse_ops = frozenset(sparse_ops)
        if sparse_ops - SPARSE_OPS:
            raise ValueError(f"unknown sparse_ops {sorted(sparse_ops - SPARSE_OPS)}")
        self.sparse_ops = sparse_ops
        # ``stream``: tasks of exactly 512 outputs (32 lanes per segment) in
        # stream mode, word 0x15c bit 2, only where the output is at most 7x7
        # in one tile (the measured envelope, enforced again by the linker's
        # ``check_task_fields``). "all" (the default) covers stride one and
        # stride two; False turns it off;
        # True only stride one, "k3" / "k1" only 3x3 / 1x1 kernels at stride
        # one, "s2" only stride two. Whenever it is on, the linker is asked
        # explicitly for ``stream_mode``.
        if stream not in (False, True, "all", "k3", "k1", "s2"):
            raise ValueError("unknown stream option")
        self.stream = stream
        self.resident = resident
        if (prelu not in ("split", "fold", "relu") or add not in ("task", "fold") or fc not in ("cpu",)
                or ones not in ("each", "persist") or split not in ("even", "greedy")):
            raise ValueError("unknown lowering option")
        if stem not in ("split", "fold"):
            raise ValueError("unknown stem option")
        self.ones_mode, self.split, self.stem_prelu = ones, split, stem
        self.limits = dict(LIMITS, **(limits or {}))
        if set(self.limits) != set(LIMITS):
            raise ValueError("unknown limit")
        if point not in ("auto", "native", "embed"):
            raise ValueError("unknown point-kernel policy")
        self.prelu, self.add, self.point, self.fc, self.row_policy = prelu, add, point, fc, rows

    # ----------------------------------------------------------- emission
    def kernel_for(self, k, hw, stride):
        if k == 3 or stride != 1:
            return 3
        if self.point == "native":
            return 1
        if self.point == "embed":
            return 3
        return 1 if hw in ((14, 14), (28, 28)) else 3

    def tile_rows(self, hw, out_hw, cin, cout, stride=1, kernel=3):
        if self.tiler.policy != "legacy":
            return self.tiler.choose(hw, stride, kernel, cin, cout)[0]
        oh, ow = out_hw
        estimate = (cin * align(hw[1], 8) * 2 + 48) * hw[0] + (cout * align(ow, 8) * 2 + 32) * oh
        return oh if hw[1] <= 32 and estimate <= 1 << 20 else 1

    def emit(self, label, w, b, src, src_plane, dst, dst_plane, stride=1, relu=False):
        """One convolution, split over output channels when a segment would overflow."""
        w = np.asarray(w, np.float64)
        b = np.asarray(b, np.float64)
        cout, cin, k, _ = w.shape
        if cin > self.limits["cin"]:
            raise ValueError(f"{label}: {cin} input channels in one task")
        kernel = self.kernel_for(k, src.hw, stride)
        if kernel != k:
            full = np.zeros((cout, cin, 3, 3))
            full[:, :, 1, 1] = w[:, :, 0, 0]
            w = full
        w16 = w.astype("<f2")
        b16 = b.astype("<f2")
        if not (np.isfinite(w16).all() and np.isfinite(b16).all()):
            raise ValueError(f"{label}: coefficient outside FP16")
        oh, ow = ((n - 1) // stride + 1 for n in src.hw)
        if dst.hw != (oh, ow):
            raise ValueError(f"{label}: destination {dst.hw} != output {(oh, ow)}")
        pal = self.palette_mode(label, (oh, ow), stride)
        sparse = "chan" in self.sparse_ops and stride == 1 and label.rsplit(":", 1)[-1] in CHANNEL_OPS
        if self.split == "greedy" and kernel == 3:
            bounds, programs = self.greedy(label, w16, b16, src.hw, stride, kernel, relu, pal, sparse)
        else:
            for parts in range(1, cout // 16 + 1):
                size = -(-cout // parts)
                bounds = [(c, min(cout, c + size)) for c in range(0, cout, size)]
                if any(e - c < 16 for c, e in bounds):
                    continue
                try:
                    programs = [self.program(w16[c:e], b16[c:e], src.hw, stride, kernel, relu, pal, sparse)
                                for c, e in bounds]
                except OverflowError:
                    continue
                break
            else:
                raise ValueError(f"{label}: no output split fits the coefficient segments")
        for (c, e), program in zip(bounds, programs):
            self.tasks.append(Task(program, src.at(src_plane), dst.at(dst_plane + c)))
            self.info.append(TaskInfo(label, src.hw, (oh, ow), cin, e - c, kernel, stride, relu,
                                      self.tile_rows(src.hw, (oh, ow), cin, e - c, stride, kernel)))

    def palette_mode(self, label, out_hw, stride):
        """``palette_ops`` for one convolution: None (dense) or the palette fit."""
        if not self.palette_ops or stride != 1:
            return None
        op = label.rsplit(":", 1)[-1]
        if op in CHANNEL_OPS:
            return "exact" if "chan" in self.palette_ops else None
        if out_hw[0] == out_hw[1] and f"conv{out_hw[0]}" in self.palette_ops:
            return "multistart"
        return None

    def grouped_ok(self, c):
        return self.chan == "grouped" and c <= 256

    def emit_grouped(self, label, w, b, src, src_plane, dst, dst_plane, layout, relu=False):
        """One grouped 1x1 task, one group per output: ``w`` is [cout, inputs per group]."""
        w16 = np.asarray(w, np.float64).astype("<f2")
        b16 = np.asarray(b, np.float64).astype("<f2")
        cout, per = w16.shape
        hw = src.hw
        if dst.hw != hw:
            raise ValueError(f"{label}: grouped tasks keep the surface size")
        cin = cout * per
        key = (hashlib.sha256(w16.tobytes() + b16.tobytes()).digest(), hw, relu, cout, per, layout)
        if self.tiler.policy == "legacy":
            rows, shape = self.tile_rows(hw, hw, cin, cout, 1, 1), None
        else:
            rows, shape = self.tiler.choose(hw, 1, 1, cin, cout)
        if key not in self.programs:
            self.programs[key] = spatial_program(w16[:, :, None, None].tobytes(), b16.tobytes(), hw, 1, rows,
                                                 relu, kernel=1, cin=cin, cout=cout, shape=shape, groups=cout,
                                                 group_layout=layout)
        self.tasks.append(Task(self.programs[key], src.at(src_plane), dst.at(dst_plane)))
        self.info.append(TaskInfo(label, hw, hw, per, cout, 1, 1, relu, rows))

    def greedy(self, label, w16, b16, hw, stride, kernel, relu, pal=None, sparse=False):
        """The widest task that fits (whole 16-lane groups), then the rest."""
        cout = len(w16)
        bounds, programs, c = [], [], 0
        while c < cout:
            for size in [cout - c] + list(range((cout - c - 16) // 16 * 16, 15, -16)):
                if cout - c - size and cout - c - size < 16:
                    continue
                try:
                    programs.append(self.program(w16[c:c + size], b16[c:c + size], hw, stride, kernel, relu, pal,
                                                 sparse))
                except OverflowError:
                    continue
                bounds.append((c, c + size))
                c += size
                break
            else:
                raise ValueError(f"{label}: no output split fits the coefficient segments")
        return bounds, programs

    def program(self, w16, b16, hw, stride, kernel, relu, pal=None, sparse=False):
        cout, cin = w16.shape[:2]
        lanes = -(-cout // 16)
        # Only the 7x7 recognition stage uses stream mode.
        stride_ok = stride == 2 if self.stream == "s2" else (stride == 1 or self.stream == "all")
        stream = (bool(self.stream) and cout == 512 and stride_ok
                  and (self.stream not in ("k3", "k1") or kernel == int(self.stream[1]))
                  and all((n - 1) // stride + 1 <= 7 for n in hw))
        if not stream and lanes > (self.limits["lanes"] if hw[1] >= 14 else self.limits["narrow_lanes"]):
            raise OverflowError
        if not stream and stride == 1 and 2 * lanes * (1 + cin * kernel * kernel) > SEGMENT_LIMIT:
            raise OverflowError
        # Budget the expanded stride-two kernel before coefficient compression.
        if not stream and stride == 2 and cin * 16 * lanes * 2 > SEGMENT_LIMIT:
            raise OverflowError
        wb, bb = w16.tobytes(), b16.tobytes()
        palette = self.palette if stream and stride == 1 else 0
        # ``palette_ops``: the split above stays the dense one; only the
        # encoding changes (stride one, stream tasks only with "stream").
        fit = "kmeans"
        if pal and stride == 1 and (not stream or "stream" in self.palette_ops):
            palette, fit = 8, pal
        # ``sparse_ops``: the sparse body replaces the palette (or the dense
        # halfwords) where the validator admits it at stride one.
        sparse = (sparse and stride == 1 and kernel == 1 and not stream and cout % 16 == 0
                  and lanes % 2 == 0 and lanes * cin % 8 == 0)
        if sparse:
            palette, fit = 0, "kmeans"
        key = (hashlib.sha256(wb + bb).digest(), hw, stride, kernel, relu, cin, cout, stream) + (
            (palette,) if palette else ()) + ((fit,) if fit != "kmeans" else ()) + (("sparse",) if sparse else ())
        if key not in self.programs:
            oh, ow = ((n - 1) // stride + 1 for n in hw)
            if self.tiler.policy == "legacy":
                rows, shape = self.tile_rows(hw, (oh, ow), cin, cout), None
            else:
                rows, shape = self.tiler.choose(hw, stride, kernel, cin, cout)
            try:
                self.programs[key] = spatial_program(wb, bb, hw, stride, rows, relu,
                                                     kernel=kernel, cin=cin, cout=cout, shape=shape,
                                                     stream=stream, palette=palette, palette_fit=fit,
                                                     sparse=sparse)
            except ValueError as e:
                if "coefficient DMA span" in str(e):
                    raise OverflowError from e
                raise
        return self.programs[key]

    # ------------------------------------------------------------ parsing
    def load(self, path):
        import onnx
        from onnx import helper, numpy_helper
        model = onnx.load(path)
        g = model.graph
        const = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in g.initializer}
        nodes = {n.output[0]: n for n in g.node}
        users = {}
        for n in g.node:
            for i in n.input:
                users.setdefault(i, []).append(n)

        def attrs(n):
            return {a.name: helper.get_attribute_value(a) for a in n.attribute}

        def only(name, op):
            u = users.get(name, [])
            if len(u) != 1 or u[0].op_type != op:
                raise ValueError(f"{name}: expected one {op} consumer")
            return u[0]

        def conv(n, k, stride):
            a = attrs(n)
            w = const[n.input[1]]
            b = const[n.input[2]] if len(n.input) > 2 else np.zeros(len(w))
            if (a.get("group", 1) != 1 or a.get("strides", [1, 1]) != [stride] * 2 or w.shape[-1] != k
                    or a.get("pads", [0] * 4) != [k // 2] * 4 or a.get("dilations", [1, 1]) != [1, 1]):
                raise ValueError(f"{n.output[0]}: unexpected convolution")
            return w, b

        def bn(n):
            s, b, mean, var = (const[k] for k in n.input[1:])
            factor = s / np.sqrt(var + attrs(n).get("epsilon", 1e-5))
            return factor, b - mean * factor

        inp, = [i for i in g.input if i.name not in const]
        stem = only(inp.name, "Conv")
        self.stem = conv(stem, 3, 1)
        p = only(stem.output[0], "PRelu")
        self.stem_slope = const[p.input[1]].ravel()
        x = p.output[0]
        self.blocks = []
        while True:
            u = users[x]
            norms = [n for n in u if n.op_type == "BatchNormalization"]
            if len(norms) != 1 or [n.op_type for n in users.get(norms[0].output[0], [])] != ["Conv"]:
                break
            c1 = only(norms[0].output[0], "Conv")
            pr = only(c1.output[0], "PRelu")
            c2 = only(pr.output[0], "Conv")
            ad = only(c2.output[0], "Add")
            stride = attrs(c2).get("strides", [1, 1])[0]
            other, = [i for i in ad.input if i != c2.output[0]]
            if other == x:
                short = None
            else:
                sc = nodes[other]
                if sc.op_type != "Conv" or sc.input[0] != x:
                    raise ValueError("unexpected shortcut")
                short = conv(sc, 1, 2)
            w1, b1 = conv(c1, 3, 1)
            w2, b2 = conv(c2, 3, stride)
            self.blocks.append(Block(x, bn(norms[0]), w1, b1, const[pr.input[1]].ravel(), w2, b2,
                                     stride, short, ad.output[0]))
            x = ad.output[0]
        last = only(x, "BatchNormalization")
        flat = only(last.output[0], "Flatten")
        gemm = only(flat.output[0], "Gemm")
        tail = only(gemm.output[0], "BatchNormalization")
        a = attrs(gemm)
        m = const[gemm.input[1]]
        if not a.get("transB", 0):
            m = m.T
        m = m * a.get("alpha", 1.0)
        gb = const[gemm.input[2]] * a.get("beta", 1.0)
        s1, t1 = bn(last)
        s2, t2 = bn(tail)
        c = len(s1)
        # y = s2 * (M (s1 x + t1) + gb) + t2 with x flattened channel-major.
        scale_in = np.repeat(s1, m.shape[1] // c)
        shift_in = np.repeat(t1, m.shape[1] // c)
        self.fc_matrix = s2[:, None] * m * scale_in[None, :]
        self.fc_bias = s2 * (m @ shift_in + gb) + t2
        self.output_name = tail.output[0]

    # ----------------------------------------------------------- lowering
    def front(self, block):
        """Planes in front of x in this block's surface."""
        c = len(block.w1)
        return 2 * c if (self.prelu == "fold" and self.add == "fold") else c

    def compile(self, path):
        self.load(path)
        self.tasks, self.info, self.programs = [], [], {}
        self.ones, self.pool = set(), {}
        blocks = self.blocks
        n = 0

        def surface(tag, hw):
            nonlocal n
            if tag == "J" and self.ones_mode == "persist":
                # Two alternating block surfaces per resolution; their ones
                # planes are written once.
                pool = self.pool.setdefault(tuple(hw), [])
                if len(pool) == 2:
                    pool.reverse()
                    return pool[0]
                n += 1
                pool.insert(0, Surface(f"{tag}{n}", tuple(hw)))
                return pool[0]
            n += 1
            return Surface(f"{tag}{n}", tuple(hw))

        inp = Surface("input", (112, 112))
        # Stem: conv 3->64, PReLU written as [x | 1] into block 0's surface.
        w, b = self.stem
        c = len(w)
        y = surface("stem", (112, 112))
        J = surface("J", (112, 112))
        F = self.front(blocks[0])
        if self.stem_prelu == "fold":
            # The 3-input stem is far from MAC-bound: write [relu(y) | relu(-y)]
            # directly and mix them, instead of a separate split/relu task.
            self.emit("stem", np.concatenate([w, -w]), np.concatenate([b, -b]), inp, 0, y, 0, relu=True)
            mix = np.concatenate([np.eye(c), -np.diag(self.stem_slope)], axis=1)
            mix = np.concatenate([mix, np.zeros((1, 2 * c))])
            self.wrote_ones(J, F + c)
            self.emit("stem-prelu:mix", mix[:, :, None, None], np.append(np.zeros(c), 1.0), y, 0, J, F)
        else:
            self.emit("stem", w, b, inp, 0, y, 0)
            self.prelu_tasks("stem-prelu", y, 0, c, self.stem_slope, J, F, ones=True)
        for i, blk in enumerate(blocks):
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            J = self.block(f"b{i}", blk, J, F, nxt, surface)
            F = self.front(nxt) if nxt else 0
        anec, stats = link_routed(self.tasks, input_bytes=align(3 * plane_bytes((112, 112)), 64),
                                  output_bytes=512 * plane_bytes((7, 7)), cache_hints=True,
                                  resident=self.resident, stream_mode=bool(self.stream),
                                  groups=self.chan == "grouped", l2_policy=self.l2,
                                  palette=bool(self.palette or self.palette_ops),
                                  l2_window=self.l2_window if self.l2 != "unique" else None,
                                  l2_stride2=self.l2_stride2, sparse=bool(self.sparse_ops))
        options = dict(prelu=self.prelu, add=self.add, point=self.point, fc=self.fc)
        if (self.ones_mode, self.split, self.limits, self.stem_prelu) != ("each", "even", LIMITS, "split"):
            options.update(ones=self.ones_mode, split=self.split, limits=self.limits, stem=self.stem_prelu)
        if self.stream:
            options.update(stream=self.stream)
        if self.chan != "dense":
            options.update(chan=self.chan)
        if self.resident and self.l2 != "unique":
            options.update(l2=self.l2)
        if self.resident and self.l2 != "unique" and self.l2_window is not None:
            options.update(l2_window=self.l2_window)
        if self.resident and self.l2_stride2:
            options.update(l2_stride2=True)
        if self.palette:
            options.update(palette=self.palette)
        if self.palette_ops:
            options.update(palette_ops=sorted(self.palette_ops))
        if self.sparse_ops:
            options.update(sparse_ops=sorted(self.sparse_ops))
        layout = dict(input=dict(planes=3, hw=[112, 112], row_halfwords=align(224, 64) // 2),
                      output=dict(planes=512, hw=[7, 7], row_halfwords=align(14, 64) // 2),
                      options=options,
                      tasks=len(self.tasks), macs=sum(t.macs for t in self.info))
        return anec, stats, layout

    def need_ones(self, surface, plane):
        """Whether a writer of ``surface`` must (re)write its ones plane at ``plane``."""
        return self.ones_mode == "each" or (surface.name, plane) not in self.ones

    def wrote_ones(self, surface, plane):
        self.ones.add((surface.name, plane))

    def prelu_tasks(self, label, src, plane, c, slope, dst, dst_plane, ones):
        """PReLU of ``c`` planes of ``src`` at ``plane`` into ``dst``; ``ones``
        also writes the constant plane after them (when still needed).

        ``relu`` form: relu(y) beside y in ``src`` (which must have room), then
        one mix task ``a*y + (1-a)*relu(y)``. ``split`` form: chunks of at most
        256 channels, S holding [relu(y_k) | relu(-y_k)] per chunk.
        """
        ones = ones and self.need_ones(dst, dst_plane + c)
        if ones:
            self.wrote_ones(dst, dst_plane + c)
        if self.prelu == "relu" and plane == 0 and 2 * c <= self.limits["cin"]:
            eye = np.eye(c)
            a = np.asarray(slope, np.float64)
            if self.grouped_ok(c):
                self.emit_grouped(label + ":relu", np.ones((c, 1)), np.zeros(c), src, 0, src, c, "contiguous",
                                  relu=True)
                if not ones:
                    self.emit_grouped(label + ":mix", np.stack([a, 1 - a], 1), np.zeros(c), src, 0, dst,
                                      dst_plane, "halves")
                    return
            else:
                self.emit(label + ":relu", eye[:, :, None, None], np.zeros(c), src, 0, src, c, relu=True)
            mix = np.concatenate([np.diag(a), np.diag(1 - a)], axis=1)
            bias = np.zeros(c)
            if ones:
                mix = np.concatenate([mix, np.zeros((1, 2 * c))])
                bias = np.append(bias, 1.0)
            self.emit(label + ":mix", mix[:, :, None, None], bias, src, 0, dst, dst_plane)
            return
        S = Surface(src.name + ":s", src.hw)
        m = min(c, 256)
        for k0 in range(0, c, m):
            n = min(m, c - k0)
            eye = np.eye(n)
            split = np.concatenate([eye, -eye])[:, :, None, None]
            self.emit(label + ":split", split, np.zeros(2 * n), src, plane + k0, S, 2 * k0, relu=True)
            mix = np.concatenate([eye, -np.diag(slope[k0:k0 + n])], axis=1)
            bias = np.zeros(n)
            if ones and k0 + n == c:
                mix = np.concatenate([mix, np.zeros((1, 2 * n))])
                bias = np.append(bias, 1.0)
            self.emit(label + ":mix", mix[:, :, None, None], bias, S, 2 * k0, dst, dst_plane + k0)

    def block(self, label, blk, J, F, nxt, surface):
        """Lower one block whose input x (plus ones) is in J at plane F; return the next J."""
        s, t = blk.bn
        cout, cin = blk.w1.shape[:2]
        hw = J.hw
        ohw = tuple((n - 1) // blk.stride + 1 for n in hw)
        # conv1 with BN folded; the ones plane carries the shift.
        w1 = np.zeros((cout, cin + 1, 3, 3))
        w1[:, :cin] = blk.w1 * s[None, :, None, None]
        w1[:, cin] = np.einsum("oikl,i->okl", blk.w1, t)
        w2 = blk.w2
        if self.prelu == "fold":
            w1 = np.concatenate([w1, -w1])
            b1 = np.concatenate([blk.b1, -blk.b1])
            w2 = np.concatenate([blk.w2, -blk.w2 * blk.slope[None, :, None, None]], axis=1)
        else:
            b1 = blk.b1
        Fn = self.front(nxt) if nxt else 0
        Jn = surface("J", ohw) if nxt else Surface("output", ohw)
        ones_next = nxt is not None and self.need_ones(Jn, Fn + cout)
        if ones_next:
            self.wrote_ones(Jn, Fn + cout)
        if self.add == "fold" and (blk.stride == 1 or self.ones_mode == "each"):
            # conv1 (and PReLU) produce the planes in front of x in J itself.
            # (With persistent ones, stride-two blocks keep the add task: a
            # stride-two task must write whole 16-lane groups.)
            if self.prelu == "fold":
                self.emit(label + ":conv1", w1, b1, J, F, J, 0, relu=True)
            else:
                y = surface("y", hw)
                self.emit(label + ":conv1", w1, b1, J, F, y, 0)
                self.prelu_tasks(label + ":prelu", y, 0, cout, blk.slope, J, 0, ones=False)
            front = w2.shape[1]
            w = np.zeros((cout + ones_next, front + cin, 3, 3))
            w[:cout, :front] = w2
            bias = blk.b2.copy()
            if blk.shortcut is None:
                w[np.arange(cout), front + np.arange(cin), 1, 1] = 1
            else:
                ws, bs = blk.shortcut
                w[:cout, front:, 1, 1] = ws[:, :, 0, 0]
                bias = bias + bs
            if ones_next:
                bias = np.append(bias, 1.0)
            self.emit(label + ":conv2+add", w, bias, J, 0, Jn, Fn, stride=blk.stride)
            return Jn
        # add == "task"
        if self.prelu == "fold":
            Y = surface("y", hw)
            self.emit(label + ":conv1", w1, b1, J, F, Y, 0, relu=True)
            P, Pp = Y, 0
        else:
            y = surface("y", hw)
            self.emit(label + ":conv1", w1, b1, J, F, y, 0)
            P = surface("p", hw)
            self.prelu_tasks(label + ":prelu", y, 0, cout, blk.slope, P, 0, ones=False)
            Pp = 0
        if 2 * cout > self.limits["cin"] - 1:
            return self.chunked_add(label, blk, J, F, P, Pp, w2, ohw, ones_next, Jn, Fn, surface)
        if blk.shortcut is None:
            Z = J            # z goes in front of x: [z | x | 1]
            if F < cout:
                raise ValueError("front region too small for z")
            zp = F - cout
        else:
            Z = surface("Z", ohw)
            zp = 0
            ws, bs = blk.shortcut
            self.emit(label + ":shortcut", ws, bs, J, F, Z, cout, stride=blk.stride)
        self.emit(label + ":conv2", w2, blk.b2, P, Pp, Z, zp, stride=blk.stride)
        if self.grouped_ok(cout) and not ones_next:
            self.emit_grouped(label + ":add", np.ones((cout, 2)), np.zeros(cout), Z, zp, Jn, Fn, "halves")
            return Jn
        eye = np.eye(cout)
        add = np.concatenate([eye, eye], axis=1)
        bias = np.zeros(cout)
        if ones_next:
            add = np.concatenate([add, np.zeros((1, 2 * cout))])
            bias = np.append(bias, 1.0)
        self.emit(label + ":add", add[:, :, None, None], bias, Z, zp, Jn, Fn)
        return Jn

    def chunked_add(self, label, blk, J, F, P, Pp, w2, ohw, ones_next, Jn, Fn, surface):
        """Residual sum in 256-channel chunks: each chunk gets a joint surface
        [z_k | x_k], so no task reads more than 512 planes."""
        cout = len(blk.w2)
        m = 256
        for k0 in range(0, cout, m):
            n = min(m, cout - k0)
            G = surface("G", ohw)
            self.emit(label + ":conv2", w2[k0:k0 + n], blk.b2[k0:k0 + n], P, Pp, G, 0, stride=blk.stride)
            if blk.shortcut is None:
                if self.grouped_ok(n):
                    self.emit_grouped(label + ":copy", np.ones((n, 1)), np.zeros(n), J, F + k0, G, n, "contiguous")
                else:
                    self.emit(label + ":copy", np.eye(n)[:, :, None, None], np.zeros(n), J, F + k0, G, n)
            else:
                ws, bs = blk.shortcut
                self.emit(label + ":shortcut", ws[k0:k0 + n], bs[k0:k0 + n], J, F, G, n, stride=blk.stride)
            if self.grouped_ok(n) and not (ones_next and k0 + n == cout):
                self.emit_grouped(label + ":add", np.ones((n, 2)), np.zeros(n), G, 0, Jn, Fn + k0, "halves")
                continue
            add = np.concatenate([np.eye(n), np.eye(n)], axis=1)
            bias = np.zeros(n)
            if ones_next and k0 + n == cout:
                add = np.concatenate([add, np.zeros((1, 2 * n))])
                bias = np.append(bias, 1.0)
            self.emit(label + ":add", add[:, :, None, None], bias, G, 0, Jn, Fn + k0)
        return Jn

    def host_projection(self, out_planes):
        """Embedding from the device's last block output [512,7,7] (FP32 host math)."""
        x = np.asarray(out_planes, np.float32).reshape(-1)
        return (self.fc_matrix.astype(np.float32) @ x + self.fc_bias.astype(np.float32))[None, :]
