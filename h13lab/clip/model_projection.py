"""Fixed-shape dense CLIP projections, lowered to independent planar 1x1 tasks."""
import math
import struct
import sys
from pathlib import Path

import numpy as np

# The face compiler modules import one another as top-level modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_conv import align, spatial_program
from routed_link import (Region, Task, check_l2_fields, check_l2_window, check_read_order,
                         check_task_chain, check_task_fields, link_routed)


GALLERY = "gallery-all-l2-v4"
Q = 1 << 24  # All finite FP16 numbers, including subnormals, are integers / Q.


def row_squares_q48(values):
    """Integer upper bound on max row sum of squares, in units of 2^-48.

    Each FP16 square is exact in binary64. NumPy's nonnegative row reduction
    uses no more than K-1 rounded additions per row. For K<=5120, their
    worst-case relative underestimate is below 2^-40 (K*2^-53 < 2^-40).
    Inflate by 2^-38 and round up a float64 ULP, then round up to Q48.
    Binary64 cannot underflow/overflow on nonzero finite FP16 products here.
    """
    if values.ndim != 2 or not 1 <= values.shape[1] <= 5120:
        raise ValueError("unexpected dot-product width")
    # Preserve row traversal and arithmetic order, but do not materialize a
    # full 50 MiB FP64 coefficient matrix just to reduce independent rows.
    maximum = max(np.square(values[start:start+64], dtype=np.float64).sum(axis=1).max()
                  for start in range(0, len(values), 64))
    upper = np.nextafter(float(maximum)*(1+2**-38), np.inf)
    return math.ceil(float(upper)*Q*Q)


def bounds(weight, bias):
    # Decode returns FP32 holding exact FP16. Each row has <=5120 entries;
    # (65504 * 2^24) * 5120 < 2^53. The sum and conversion to Q24 are exact.
    row = np.sum(np.abs(weight), axis=1, dtype=np.float64)
    return {"row_l1_q24": int(row.max()*Q), "bias_max_q24": int(float(np.abs(bias).max())*Q)}


class AdmissionRefused(ValueError):
    """A finite FP16 input could not be certified below the unchanged stage cap."""


def admit(name, spec, packed_fp16, *, tight=True):
    """Bound exact dot outputs and partial sums, without relying on cancellation.

    This does not model undocumented accumulator saturation or rounding.
    """
    if packed_fp16.dtype != np.float16 or not np.isfinite(packed_fp16).all():
        raise ValueError(f"{name}: expected finite FP16 input")
    peak = float(np.max(np.abs(packed_fp16)))
    b = spec["bounds"]
    total = int(peak*Q) * b["row_l1_q24"] + Q * b["bias_max_q24"]
    # Below the face/stem 1128 envelope for the new unit; 2x FP16 headroom
    # on the unchanged stages. Reject before submit, never select another unit.
    limit = 1024 if name == "0.out" else 32752
    if "weight_l2_sq_q48" in b and (tight or total > limit*Q*Q):
        # For each token and output: sum_i |x_i w_i| <= ||x||2 ||w||2.
        # The resident layout is [cin,h,row/2]; include padded cells too.
        x = (packed_fp16.reshape(spec["cin"], -1).T if packed_fp16.ndim == 3 else packed_fp16)
        if x.ndim != 2 or x.shape[1] != spec["cin"]:
            raise ValueError(f"{name}: unexpected FP16 input layout")
        product = row_squares_q48(x)*b["weight_l2_sq_q48"]
        root = math.isqrt(product)
        total = min(total, root + int(root*root != product) + Q*b["bias_max_q24"])
    if total > limit * Q * Q:
        raise AdmissionRefused(f"{name}: partial-sum magnitude bound {total/(Q*Q):g} > {limit}")
    return {"input_peak": peak, "sum_abs_bound": total/(Q*Q), "limit": limit}


def geometry(tokens):
    # Transformer row padding is outside the live sequence. Never feed it to attention.
    return {729: (27, 27), 730: (23, 32), 1: (1, 1)}[tokens]


def compile_projection(weight, bias, tokens):
    cout, cin = weight.shape
    if cin not in (588, 1280, 5120) or cout % 64:
        raise ValueError("unexpected CLIP projection dimensions")
    h, w = geometry(tokens)
    plane = h * align(2*w, 64)
    # Ordinary dense banks only. Four lanes at 5120 inputs and 16 lanes
    # otherwise leave room for bias and alignment under the 64 KiB bank cap.
    chunk = 64 if cin == 5120 else 256
    # At 5120 inputs only one output row fits the 1 MiB staging budget.
    tile = min(h, {588: 8, 1280: 4, 5120: 1}[cin])
    bias = np.zeros(cout, "<f2") if bias is None else np.asarray(bias, "<f2")
    if bias.shape != (cout,) or not np.isfinite(bias).all():
        raise ValueError("invalid projection bias")
    tasks = []
    for start in range(0, cout, chunk):
        rows = np.asarray(weight[start:start+chunk], "<f2")
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite FP16 projection weights")
        program = spatial_program(rows.tobytes(), bias[start:start+chunk].tobytes(),
                                  (h, w), 1, tile, kernel=1, cin=cin, cout=len(rows),
                                  shape=tile.bit_length()-1)
        tasks.append(Task(program, Region("input"), Region("output", start*plane)))
    return bytes(link_routed(tasks, output_channels=cout, cache_hints=True,
                             input_dependency=True)[0])


def validate(data, cin, cout, tokens):
    """Recheck the immutable load bytes and the external surface/weight contract."""
    h, w = geometry(tokens)
    row = align(w*2, 64)
    plane = h*row
    size, desc, count, stream, payload, nsrc, ndst = struct.unpack_from("<QIIQQII", data)
    if (size != len(data)-4096 or desc != 628 or not 1 <= count <= 80
            or stream != (count-1)*768+desc or align(stream, 16)+payload != size
            or (nsrc, ndst) != (1, 1)):
        raise ValueError("invalid CLIP program envelope")
    pages = struct.unpack_from("<32I", data, 40)
    expected_pages = [0]*32
    expected_pages[0] = align(size, 16384)//16384
    for slot, channels in [(5, cin), (4, cout)]:
        expected_pages[slot] = align(channels*plane, 16384)//16384
        if struct.unpack_from("<6Q", data, 168+48*slot) != (1, channels, h, w, plane, row):
            raise ValueError("unexpected CLIP buffer shape")
    if tuple(expected_pages) != pages:
        raise ValueError("unexpected CLIP buffer allocation")
    first = 0
    for i in range(count):
        def reg(off):
            return struct.unpack_from("<I", data, 4096+768*i+off)[0]
        channels = reg(0x138)
        if (reg(28) != (768*(i+1) if i+1 < count else 0)
                or reg(0x134) != cin or not 16 <= channels <= 256 or channels % 16
                or reg(0x128) != (h << 16 | w) or reg(0x13c) != reg(0x128)
                or reg(0x20) & 63 != 37 or reg(0x20) >> 12 & 63 != 36
                or reg(0x144) & 1023 != 33 or reg(0x240) != 2
                or reg(0x174) != 0 or reg(0x25c) != first*plane):
            raise ValueError(f"unexpected projection task {i}")
        for base, span in [(0x178, cin*plane), (0x260, channels*plane)]:
            if tuple(reg(base+4*j) for j in range(4)) != (row, plane, span, span):
                raise ValueError("projection DMA stride/span mismatch")
        for j in range(16):
            start, length = reg(0x74+4*j), reg(0xb4+4*j)
            if (start % 64 or length != align(2*(cin+1)*(channels//16), 64)
                    or start+length > payload):
                raise ValueError("projection coefficient range mismatch")
        first += channels
    if first != cout:
        raise ValueError("partial projection output")
    for check in (check_task_chain, check_task_fields, check_l2_fields,
                  check_l2_window, check_read_order):
        if check(data) != count:
            raise ValueError(f"incomplete {check.__name__}")
    return count


def pack_input(x, tokens, cin):
    if np.shape(x) != (tokens, cin):
        raise ValueError("input is not [tokens, input channels]")
    h, w = geometry(tokens)
    padded = np.zeros((cin, h, align(2*w, 64)//2), "<f2")
    active = np.zeros((h*w, cin), "<f2")
    active[:tokens] = x
    if not np.isfinite(active).all():
        raise ValueError("nonfinite FP16 projection input")
    padded[:, :, :w] = active.T.reshape(cin, h, w)
    return padded


def decode_matrix(data, cin, cout, dtype=np.float32):
    """Decode only dense pointwise banks; avoid a 9x spatial replay expansion."""
    stream = struct.unpack_from("<Q", data, 16)[0]
    payload = 4096+align(stream, 16)
    weight = np.empty((cout, cin), dtype)
    bias = np.empty(cout, dtype)
    first = 0
    for i in range(struct.unpack_from("<I", data, 12)[0]):
        base = 4096+768*i
        channels = struct.unpack_from("<I", data, base+0x138)[0]
        lanes = channels//16
        for offset in struct.unpack_from("<16I", data, base+0x74):
            bank = np.frombuffer(data, "<f2", lanes*(cin+1), payload+offset).reshape(-1, lanes)
            bias[first:first+lanes] = bank[0]
            weight[first:first+lanes] = bank[1:].T
            first += lanes
    return weight, bias
