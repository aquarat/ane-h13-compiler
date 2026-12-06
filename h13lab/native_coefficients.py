"""Encode H13 convolution coefficients for the measured planar FP16 layout.

The coefficients are split into sixteen DMA segments. Segment ``j`` holds a
contiguous run of output channels (``lane_split``): every segment gets
``cout // 16`` channels and the first ``cout % 16`` get one more. A segment
starts with its biases, one halfword per channel, immediately followed by the
weights. At stride one the weights are dense halfwords in input-channel,
kernel-y, kernel-x, output-lane order. At stride two the taps are organized
by stride phase with missing positions zero-filled; the resulting stream (same
order, lanes innermost) is cut into groups of eight values, each written as a
presence mask byte and its nonzero halfwords, after a three-byte body length.

``sparse=True`` writes a stride-one
task's weights in that sparse body too: with one stride phase the stream is
the dense order itself. ``spatial_program(sparse=True)`` sets the two
descriptor bits that stride two sets (0x2c bit 5, 0x240 bit 8).
"""
import itertools
import struct

SEGMENTS = 16


def lane_split(cout):
    """(first channel, channel count) of each of the sixteen segments."""
    if not SEGMENTS <= cout:
        raise ValueError("fewer output channels than coefficient segments")
    base, extra = divmod(cout, SEGMENTS)
    first = 0
    split = []
    for j in range(SEGMENTS):
        n = base + (j < extra)
        split.append((first, n))
        first += n
    return tuple(split)


def pack_coefficients(weights, bias, kernel_hw, stride_hw, cin=128, cout=128, sparse=False):
    """Pack dense OIHW little-endian halfwords; return sixteen DMA chunks.

    ``sparse``: use the stride-two sparse body at stride
    one as well (at stride two it is always used)."""
    kh, kw = kernel_hw
    sy, sx = stride_hw
    if kh not in (1, 3) or kw not in (1, 3) or sy not in (1, 2) or sx not in (1, 2):
        raise ValueError("unsupported convolution profile")
    if not 1 <= cin or len(weights) != 2 * cout * cin * kh * kw or len(bias) != 2 * cout:
        raise ValueError("weights and bias do not match the channel counts")
    lane_split(cout)
    # The model compiler already requires NumPy. Keep the standard-library
    # implementation for standalone coefficient packing on minimal Linux.
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        return _pack_arrays(np, weights, bias, kh, kw, sy, sx, cin, cout, sparse)
    if (cin, cout) != (128, 128):
        raise ValueError("the standard-library encoder covers only 128 channels")

    # Partition taps by input coordinate modulo stride. A partial phase
    # has empty positions, even when all actual model weights are nonzero.
    taps = []
    for py, px in itertools.product(range(sy), range(sx)):
        for by, bx in itertools.product(range((kh+sy-1)//sy), range((kw+sx-1)//sx)):
            y, x = py + by * sy, px + bx * sx
            taps.append(y * kw + x if y < kh and x < kw else None)

    chunks = []
    strided = (sy, sx) != (1, 1) or sparse
    for first in range(0, 128, 8):
        chunk = bytearray(bias[2*first:2*(first+8)])
        body = bytearray()
        for ci in range(128):
            for tap in taps:
                mask = 0
                values = bytearray()
                for co in range(first, first+8):
                    word = 0
                    if tap is not None:
                        pos = ((co * 128 + ci) * kh * kw + tap) * 2
                        word = struct.unpack_from("<H", weights, pos)[0]
                    if not strided or word & 0x7fff:
                        mask |= 1 << (co-first)
                        values.extend(struct.pack("<H", word))
                if strided:
                    body.append(mask)
                body.extend(values)
        if strided:
            chunk.extend(len(body).to_bytes(3, "little"))
        chunk.extend(body)
        chunk.extend(bytes(-len(chunk) % 64))
        chunks.append(bytes(chunk))
    return tuple(chunks)


def kmeans1d(values, k, iters=300, starts=1):
    """Palette of ``k`` values for ``values`` (1-D Lloyd on sorted data).

    ``starts=1``: one uniform-grid start. More starts blend that grid with a
    companded start (quantiles of density**(1/3), the high-resolution
    optimum) in equal steps and keep the palette with the least squared
    error after FP16 rounding: on the recognizer's heavy-tailed 3x3 weights
    Lloyd stops in quite different local optima, and nine starts roughly
    halved the end-to-end error of 14x14 palettes (2026-12-06)."""
    import numpy as np
    s = np.sort(np.asarray(values, np.float64).ravel())
    cs = np.concatenate([[0.0], np.cumsum(s)])

    def lloyd(q):
        for _ in range(iters):
            edges = np.searchsorted(s, (q[1:] + q[:-1]) / 2)
            lo = np.concatenate([[0], edges])
            hi = np.concatenate([edges, [s.size]])
            n = hi - lo
            nq = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), q)
            if np.allclose(nq, q, rtol=0, atol=1e-9):
                break
            q = nq
        return np.sort(q)

    grid = np.linspace(s[0], s[-1], k)
    if starts == 1:
        return lloyd(grid)
    counts, edges = np.histogram(s, bins=4096)
    density = np.concatenate([[0.0], np.cumsum(counts ** (1 / 3))])
    companded = np.interp((np.arange(k) + 0.5) / k, density / density[-1], edges)

    def error(q):
        q = np.sort(q.astype(np.float16).astype(np.float64))
        return ((q[np.clip(np.searchsorted((q[1:] + q[:-1]) / 2, s), 0, k - 1)] - s) ** 2).sum()

    fits = [lloyd(np.sort((1 - a) * grid + a * companded)) for a in np.linspace(0, 1, starts)]
    return min(fits, key=error)


PALETTE_STARTS = 9


def pack_palettized(weights, bias, kernel_hw, cin, cout, bits, fit="kmeans"):
    """Stride-one coefficients as a per-segment palette: 2**bits
    FP16 palette entries, then the lane biases, then one index per weight in
    the dense order (input channel, ky, kx, lane), LSB-first, padded to 64
    bytes. ``routed_link.check_task_fields`` requires each 8-bit segment
    to occupy exactly this padded block.

    ``fit="kmeans"``: the palette is a 1-D k-means of the segment's weights
    from one start; "multistart": the best of ``PALETTE_STARTS`` starts
    (``kmeans1d``); "exact": the segment's distinct FP16 values themselves
    (by bit pattern, unused entries zero), raising ValueError when a segment
    has more than 2**bits of them, so the decoded weights equal the dense
    ones bit for bit; "multistart-zero" reserves an exact zero entry and
    fills the remaining entries with the best-of-starts palette of the
    segment's nonzero weights, so zero weights (unused
    lanes, gaps inside a task's channel window) decode to exactly zero.
    Returns (chunks, decoded FP16 weights [cout, cin, kh, kw])."""
    import numpy as np
    if bits not in (4, 8):
        raise ValueError("palette bits must be 4 or 8")
    if fit not in ("kmeans", "multistart", "exact", "multistart-zero"):
        raise ValueError("unknown palette fit")
    kh, kw = kernel_hw
    w = np.frombuffer(weights, "<f2").reshape(cout, cin, kh, kw).astype(np.float64)
    raw = np.frombuffer(weights, "<u2").reshape(cout, cin, kh, kw)
    b = np.frombuffer(bias, "<u2")
    chunks, decoded = [], np.zeros_like(w)
    for first, n in lane_split(cout):
        bank = w[first:first+n]
        if fit == "exact":
            values, idx = np.unique(raw[first:first+n], return_inverse=True)
            if len(values) > 1 << bits:
                raise ValueError(f"segment of lanes {first}-{first+n-1} has {len(values)} distinct "
                                 f"weights; an exact {bits}-bit palette holds {1 << bits}")
            pal = np.zeros(1 << bits, "<u2")
            pal[:len(values)] = values
            pal = pal.view("<f2")
            idx = idx.reshape(bank.shape)
            palf = pal.astype(np.float64)
        elif fit == "multistart-zero":
            nonzero = bank[bank != 0]
            rest = (kmeans1d(nonzero, (1 << bits) - 1, starts=PALETTE_STARTS) if nonzero.size
                    else np.zeros((1 << bits) - 1))
            pal = np.sort(np.append(rest.astype(np.float16), np.float16(0)))
            palf = pal.astype(np.float64)
            idx = np.clip(np.searchsorted((palf[1:] + palf[:-1]) / 2, bank), 0, (1 << bits) - 1)
            # Every zero weight takes the zero entry itself (equal entries
            # would otherwise leave it to whichever comes first).
            idx[bank == 0] = int(np.flatnonzero(palf == 0)[0])
        else:
            pal = kmeans1d(bank, 1 << bits, starts=PALETTE_STARTS if fit == "multistart" else 1).astype(np.float16)
            palf = pal.astype(np.float64)
            idx = np.clip(np.searchsorted((palf[1:] + palf[:-1]) / 2, bank), 0, (1 << bits) - 1)
        decoded[first:first+n] = palf[idx]
        flat = np.ascontiguousarray(idx.transpose(1, 2, 3, 0)).ravel().astype(np.uint8)
        part = bytearray(pal.tobytes())
        part.extend(b[first:first+n].tobytes())
        part.extend(flat.tobytes() if bits == 8 else (flat[0::2] | flat[1::2] << 4).astype(np.uint8).tobytes())
        part.extend(bytes(-len(part) % 64))
        chunks.append(bytes(part))
    return tuple(chunks), decoded.astype(np.float16)


def sparse_body_length(body, groups):
    """Bytes that ``groups`` groups of a sparse body occupy (mask byte plus two
    per set bit each), or None when the body is shorter than that."""
    pos = 0
    for _ in range(groups):
        if pos >= len(body):
            return None
        pos += 1 + 2 * _POPCOUNT[body[pos]]
    return pos if pos <= len(body) else None


_POPCOUNT = bytes(bin(v).count("1") for v in range(256))


def _pack_arrays(np, weights, bias, kh, kw, sy, sx, cin, cout, sparse=False):
    """Same format as the scalar encoder, amortized over a bank of filters."""
    w = np.frombuffer(weights, "<u2").reshape(cout, cin, kh, kw)
    b = np.frombuffer(bias, "<u2")
    chunks = []
    for first, n in lane_split(cout):
        bank = w[first:first+n]
        part = bytearray(b[first:first+n].tobytes())
        if sy == sx == 1 and not sparse:
            part.extend(bank.transpose(1, 2, 3, 0).tobytes())
        else:
            plane = np.zeros((cin, sy, sx, (kh+sy-1)//sy, (kw+sx-1)//sx, n), "<u2")
            for y in range(kh):
                for x in range(kw):
                    plane[:, y % sy, x % sx, y // sy, x // sx] = bank[:, :, y, x].T
            if plane.size % 8:
                raise ValueError("strided coefficient stream is not a whole number of groups")
            rows = plane.reshape(-1, 8)
            present = (rows & 0x7fff) != 0
            masks = np.packbits(present, axis=1, bitorder="little").ravel()
            lengths = 1 + 2 * present.sum(axis=1)
            stops = lengths.cumsum()
            starts = stops - lengths
            body = np.empty(stops[-1], np.uint8)
            body[starts] = masks
            slots = starts[:, None] + 2*present.cumsum(axis=1) - 1
            pos = slots[present]
            words = rows[present]
            body[pos] = words & 255
            body[pos+1] = words >> 8
            part.extend(len(body).to_bytes(3, "little"))
            part.extend(body.tobytes())
        part.extend(bytes(-len(part) % 64))
        chunks.append(bytes(part))
    return tuple(chunks)
