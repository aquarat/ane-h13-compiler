"""CPU dataflow oracle for linked routed H13 programs.

Interprets the serialized descriptors only: BAR selectors, DMA base offsets
and strides, geometry, stride, fused ReLU and the coefficient banks the links
point at. Each task accumulates in FP32 and rounds its result to FP16, then
writes every plane of its output surface. It is a dataflow check, not a bit-exact H13 model.
"""
from functools import lru_cache
import struct

import numpy as np

_POPCOUNT = bytes(bin(v).count("1") for v in range(256))


def _decode_bank(data, stride, kernel, cin=128, lanes=8, sparse=False):
    """Weights [lanes, cin, kernel, kernel] and biases of one coefficient segment.

    The sparse body (presence masks) is always used at stride two; at stride
    one only with ``sparse`` (0x240 bit 8), where its single
    stride phase is the dense order."""
    bias = np.frombuffer(data, "<f2", lanes).copy()
    if stride == 1 and not sparse:
        w = np.frombuffer(data, "<f2", cin*kernel*kernel*lanes, 2*lanes)
        return w.reshape(cin, kernel, kernel, lanes).transpose(3, 0, 1, 2).astype(np.float32), bias
    side = (kernel+stride-1)//stride
    total = cin*stride*stride*side*side*lanes
    length = int.from_bytes(bytes(data[2*lanes:2*lanes+3]), "little")
    body = bytes(data[2*lanes+3:2*lanes+3+length])
    # Walk the mask bytes, then gather every present halfword at once.
    starts = np.empty(total // 8, np.int64)
    pos = 0
    for group in range(total // 8):
        starts[group] = pos
        pos += 1 + 2 * _POPCOUNT[body[pos]]
    if pos != length:
        raise ValueError("strided coefficient length mismatch")
    raw = np.frombuffer(body, np.uint8)
    present = np.unpackbits(raw[starts], bitorder="little").reshape(-1, 8).astype(bool)
    slots = (starts[:, None] + 2 * present.cumsum(axis=1) - 1)[present]
    flat = np.zeros(total, np.float32)
    flat[present.ravel()] = (raw[slots].astype(np.uint16) | raw[slots + 1].astype(np.uint16) << 8).view(
        "<f2").astype(np.float32)
    stream = flat.reshape(cin, stride, stride, side, side, lanes)
    w = np.zeros((lanes, cin, kernel, kernel), np.float32)
    for py in range(stride):
        for px in range(stride):
            for by in range(side):
                for bx in range(side):
                    y, x = py+stride*by, px+stride*bx
                    if y < kernel and x < kernel:
                        w[:, :, y, x] = stream[:, py, px, by, bx].T
                    elif stream[:, py, px, by, bx].any():
                        raise ValueError("coefficient at a missing strided tap")
    return w, bias


def _decode_palettized(data, kernel, cin, lanes, bits):
    """Decode [palette | biases | indices] from ``native_coefficients.pack_palettized``."""
    pal = np.frombuffer(data, "<f2", 1 << bits).astype(np.float32)
    bias = np.frombuffer(data, "<f2", lanes, 2*(1 << bits)).copy()
    count = cin*kernel*kernel*lanes
    raw = np.frombuffer(data, np.uint8, -(-count*bits//8), 2*lanes+2*(1 << bits))
    idx = raw if bits == 8 else np.stack([raw & 15, raw >> 4], 1).ravel()[:count]
    w = pal[idx[:count]].reshape(cin, kernel, kernel, lanes).transpose(3, 0, 1, 2)
    return w, bias


def conv(x, w, b, stride, relu, top=1, bottom=1):
    """x [ci,H,W] fp16, w [co,ci,3,3] fp32 -> [co,oh,ow] fp16; horizontal pad
    one, vertical pads ``top`` / ``bottom`` (row bands)."""
    c, h, wd = x.shape
    oh, ow = (h+top+bottom-3)//stride+1, (wd-1)//stride+1
    rows = np.flatnonzero(np.abs(w).sum(axis=(1, 2, 3)))
    cols = np.flatnonzero(np.abs(w).sum(axis=(0, 2, 3)))
    acc = np.zeros((len(rows), oh*ow), np.float32)
    if len(rows) and len(cols):
        xp = np.pad(x[cols].astype(np.float32), ((0, 0), (top, bottom), (1, 1)))
        sub = w[np.ix_(rows, cols)]
        for ky in range(3):
            for kx in range(3):
                k = sub[:, :, ky, kx]
                if not k.any():
                    continue
                patch = xp[:, ky:ky+stride*(oh-1)+1:stride, kx:kx+stride*(ow-1)+1:stride]
                acc += k @ patch.reshape(len(cols), -1)
    out = np.zeros((len(w), oh*ow), np.float32)
    out += b.astype(np.float32)[:, None]
    out[rows] += acc
    if relu:
        np.maximum(out, 0, out=out)
    return out.astype(np.float16).reshape(len(w), oh, ow)


class Program:
    def __init__(self, data):
        self.data = data
        self.count = struct.unpack_from("<I", data, 12)[0]
        stream = struct.unpack_from("<Q", data, 16)[0]
        self.payload = 4096+((stream+15)//16)*16
        self.pages = struct.unpack_from("<6I", data, 40)

    def reg(self, ptr, off):
        return struct.unpack_from("<I", self.data, 4096+ptr+off)[0]

    @lru_cache(maxsize=None)
    def weights(self, ptr, stride, kernel):
        from native_coefficients import lane_split
        cin, cout = self.reg(ptr, 0x134), self.reg(ptr, 0x138)
        groups = self.reg(ptr, 0x14c) & 0x1fff
        cin_g = cin // groups
        kcfg = self.reg(ptr, 0x240)
        ws, bs = [], []
        for j, (_, lanes) in enumerate(lane_split(cout)):
            start, size = self.reg(ptr, 0x74+4*j), self.reg(ptr, 0xb4+4*j)
            bank = memoryview(self.data)[self.payload+start:self.payload+start+size]
            if kcfg & 4:
                w, b = _decode_palettized(bank, kernel, cin_g, lanes, kcfg >> 4 & 15)
            else:
                w, b = _decode_bank(bank, stride, kernel, cin_g, lanes, sparse=bool(kcfg & 1 << 8))
            if kernel == 1:
                full = np.zeros((lanes, cin_g, 3, 3), np.float32)
                full[:, :, 1, 1] = w[:, :, 0, 0]
                w = full
            ws.append(w)
            bs.append(b)
        w, b = np.concatenate(ws), np.concatenate(bs)
        if groups > 1:
            # Grouped 1x1 task: output c of group g reads its local inputs at
            # the planes the source strides select (contiguous or "halves").
            plane = self.reg(ptr, 0x178) * (self.reg(ptr, 0x128) >> 16)
            halves = self.reg(ptr, 0x17c) == groups * plane and groups > 1 and self.reg(ptr, 0x184) == plane
            dense = np.zeros((cout, cin, 3, 3), np.float32)
            per_out = cout // groups
            for c in range(cout):
                g = c // per_out
                chans = [g + k * groups for k in range(cin_g)] if halves else range(g * cin_g, (g + 1) * cin_g)
                dense[c, list(chans)] = w[c]
            w = dense
        return w, b

    def bank_key(self, ptr):
        return tuple(self.reg(ptr, 0x74+4*j) for j in range(16))

    def tasks(self):
        ptr = 0
        for i in range(self.count):
            if self.reg(ptr, 0) & 65535 != i:
                raise ValueError("task index mismatch")
            yield i, ptr
            ptr = self.reg(ptr, 28)

    def run(self, input_bytes, scratch=None, observe=None, order=None, partial=None, l2=False):
        """Replay all tasks. ``order`` permutes execution (hazard studies);
        ``partial`` maps a task index to the number of output rows it has
        written when the next task in ``order`` runs; its remaining rows
        land just before the task listed after it in ``partial``.
        ``l2``: L2-resident sources and results (source / destination DMA
        off) use the L2 fields (base, channel stride, row pitch) on a model of
        the engine's local memory instead of their DRAM addresses; buffer
        key "l2" holds it."""
        buffers = {3: bytearray(self.pages[3]*16384) if scratch is None else scratch,
                   4: bytearray(self.pages[4]*16384), 5: bytearray(self.pages[5]*16384)}
        if l2:
            buffers["l2"] = bytearray(2 << 20)
        raw = bytes(input_bytes)
        if len(raw) > len(buffers[5]):
            raise ValueError("input larger than its channel")
        buffers[5][:len(raw)] = raw
        cache = {}
        listed = list(self.tasks())
        if order is not None:
            if sorted(order) != list(range(len(listed))):
                raise ValueError("order must permute the tasks")
            listed = [listed[i] for i in order]
        pending = {}
        for i, ptr in listed:
            for k, (rows, view, y) in list(pending.items()):
                if partial[k][1] == i:
                    view[:, rows:] = y[:, rows:]
                    del pending[k]
            ctl = self.reg(ptr, 32)
            if (any(self.reg(ptr, o) for o in (0x22c, 0x230, 0x234, 0x238)) or ctl >> 6 & 63
                    or (self.reg(ptr, 0x1e4) | self.reg(ptr, 0x210)) & (1 << 4 | 1 << 5 | 1 << 20 | 1 << 22)):
                # PE arithmetic is outside the convolution replay model.
                raise ValueError(f"task {i}: planar-engine and second-source fields are not modelled")

            def surface(io, dma, geometry, channels):
                w, h = self.reg(ptr, geometry) & 65535, self.reg(ptr, geometry) >> 16
                row, plane, span = (self.reg(ptr, dma+4*k) for k in (1, 2, 3))
                if self.reg(ptr, 0x14c) & 0x1fff > 1:
                    plane = row * h  # grouped: strides select planes inside a contiguous block
                base = self.reg(ptr, dma)
                buf = buffers[io]
                # A band view has the plane stride of the full tensor.
                extent = (channels-1)*plane + h*row
                if (plane < row*h or plane % row or span != plane*channels or base+extent > len(buf)
                        or base % 64):
                    raise ValueError(f"task {i}: surface outside channel {io}")
                flat = np.frombuffer(buf, "<f2", extent//2, base)
                view = np.lib.stride_tricks.as_strided(flat, (channels, h, row//2), (plane, row, 2))
                return view[:, :, :w], (io, base, extent)

            def resident(base, channel, pitch, geometry, channels):
                w, h = self.reg(ptr, geometry) & 65535, self.reg(ptr, geometry) >> 16
                extent = (h-1)*pitch + channels*channel
                if base+extent > len(buffers["l2"]) or channel < 2*w:
                    raise ValueError(f"task {i}: L2 surface outside the local memory model")
                flat = np.frombuffer(buffers["l2"], "<f2", extent//2, base)
                view = np.lib.stride_tricks.as_strided(flat, (channels, h, w), (channel, pitch, 2))
                return view, ("l2", base, extent)
            cin, cout = self.reg(ptr, 0x134), self.reg(ptr, 0x138)
            if l2 and not self.reg(ptr, 0x16c) & 1:
                src, sreg = resident(self.reg(ptr, 0x1e8), self.reg(ptr, 0x1ec), self.reg(ptr, 0x1f0), 0x128, cin)
            else:
                src, sreg = surface(ctl & 31, 0x174, 0x128, cin)
            if l2 and not self.reg(ptr, 0x258) & 1:
                dst, dreg = resident(self.reg(ptr, 0x214), self.reg(ptr, 0x218), self.reg(ptr, 0x21c), 0x13c, cout)
            else:
                dst, dreg = surface((ctl >> 12) & 31, 0x25c, 0x13c, cout)
            if sreg[0] == dreg[0] and sreg[1] < dreg[1]+dreg[2] and dreg[1] < sreg[1]+sreg[2]:
                raise ValueError(f"task {i}: overlapping source and destination")
            geom = self.reg(ptr, 0x144)
            stride = 1+((geom >> 13 & 3) == 2)
            kernel = geom & 3
            key = self.bank_key(ptr)
            if key not in cache:
                cache[key] = self.weights(ptr, stride, kernel)
            w, b = cache[key]
            relu = bool(self.reg(ptr, 0x244) & 1 << 16)
            top = bottom = 1
            if kernel == 3:
                # Origin bit 22 is the top pad; the output height implies the bottom one.
                top = geom >> 22 & 1
                bottom = (dst.shape[1]-1)*stride + 3 - src.shape[1] - top
                if bottom not in (0, 1):
                    raise ValueError(f"task {i}: output height implies a bottom pad of {bottom}")
            y = conv(np.ascontiguousarray(src), w, b, stride, relu, top, bottom)
            if partial and i in partial:
                rows = partial[i][0]
                dst[:, :rows] = y[:, :rows]
                pending[i] = (rows, dst, y)
            else:
                dst[...] = y
            if observe:
                observe(i, buffers)
        return buffers
