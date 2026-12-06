"""Host glue for the two-program linked SCRFD detector. NumPy only.

The host performs no arithmetic on activations except the packed-head sigmoid. It:

1. rounds the FP32 640x640 NCHW input to FP16 (round to nearest even) and
   stores it on a planar surface (native 640x640 for the shipping presets,
   or 4x4 space-to-depth if requested by the layout);
2. between the programs copies the lateral outputs 380/381/382 and their
   nearest-neighbour upsamplings (asymmetric/floor, factors 2 and 4) into the
   second program's input, i.e. ONNX Resize nodes 401 and 421 as gathers;
3. gathers the nine FP16 heads from the packed output, applies the ONNX
   Transpose(2,3,0,1)/Reshape layout and widens them to FP32; for packed
   heads (layout ``activation: sigmoid``) it applies the class sigmoid in FP32,
   the only host arithmetic on activations.

Every placement comes from the package's ``layout.json``.
"""
import numpy as np


def row_halfwords(hw):
    return (2*hw[1]+63)//64*32


def _index(planes):
    """A slice for an ascending run of planes (indexing gives a view), else the array."""
    if planes.size and (np.diff(planes) == 1).all():
        return slice(int(planes[0]), int(planes[-1])+1)
    return planes


def planes_view(buf, spec):
    """[planes, H, W] strided view of one placed tensor in a flat FP16 buffer
    (a copy when the planes are not one ascending run)."""
    h, w = spec["hw"]
    r = row_halfwords(spec["hw"])
    if spec["base"] < 0 or spec["base"] % 2:
        raise ValueError("invalid tensor byte offset")
    region = buf[spec["base"]//2:]
    planes = np.asarray(spec["planes"])
    if planes.size == 0:
        return np.zeros((0, h, w), buf.dtype)
    stop = (planes.max()+1)*h*r
    if stop > region.size or min(h, w) <= 0 or planes.min() < 0:
        raise ValueError("tensor outside buffer")
    return region[:stop].reshape(-1, h, r)[_index(planes), :, :w]


def scatter(buf, spec, values, upsample=1):
    """Store values [planes, H/k, W/k] at a placed tensor, nearest-upsampled by k."""
    h, w = spec["hw"]
    r = row_halfwords(spec["hw"])
    if spec["base"] < 0 or spec["base"] % 2 or min(h, w, upsample) <= 0:
        raise ValueError("invalid destination geometry")
    region = buf[spec["base"]//2:]
    planes = np.asarray(spec["planes"])
    stop = (planes.max()+1)*h*r
    if stop > region.size or planes.min() < 0:
        raise ValueError("tensor outside buffer")
    view = region[:stop].reshape(-1, h, r)
    k = upsample
    if h % k or w % k or values.shape != (len(planes), h//k, w//k):
        raise ValueError(f"expected {(len(planes), h//k, w//k)}, got {values.shape}")
    index = _index(planes)
    if k == 1:
        view[index, :, :w] = values
    elif isinstance(index, slice):
        # Widen each source row once, then write it to its k output rows
        # through a strided view (whole rows per inner loop).
        rows = view[index].reshape(len(planes), h//k, k, r)[:, :, :, :w]
        rows[...] = values.repeat(k, axis=2)[:, :, None, :]
    else:
        view[index, :, :w] = values.repeat(k, axis=1).repeat(k, axis=2)


class DetectorGlue:
    def __init__(self, layout):
        self.layout = layout
        self.p1, self.p2 = layout["programs"]

    def pack_input(self, x, out=None):
        """Pack the FP32 [1,3,640,640] tensor in the program's FP16 surface format."""
        x = np.asarray(x)
        if x.shape != (1, 3, 640, 640) or x.dtype != np.float32:
            raise ValueError("expected FP32 [1,3,640,640]")
        spec = self.p1["input"]
        if out is None:
            out = np.zeros(self.p1["input_bytes"]//2, np.float16)
        f, c = spec["form"], spec["channels"]
        h, w = spec["hw"]
        if (f*h, f*w) != (640, 640):
            raise ValueError("input form does not cover 640x640")
        if f == 1:
            # Planar input: the assignment rounds FP32 to FP16 as astype does.
            scatter(out, spec, x[0])
            return out
        half = x[0].astype(np.float16)
        # stored channel (py*f+px)*c + ch holds x[ch, f*Y+py, f*X+px]
        phases = half.reshape(c, h, f, w, f).transpose(2, 4, 0, 1, 3).reshape(f*f*c, h, w)
        scatter(out, spec, phases)
        return out

    def bridge(self, out1, out=None):
        """Program-1 output -> program-2 input: copies and nearest upsampling."""
        if out is None:
            out = np.zeros(self.p2["input_bytes"]//2, np.float16)
        cache = {}
        for name, spec in self.p2["inputs"].items():
            src = spec["source"]
            if src not in cache:
                cache[src] = planes_view(out1, self.p1["outputs"][src])
            scatter(out, spec, cache[src], upsample=spec["upsample"])
        return out

    def heads(self, out2):
        """Program-2 output -> nine FP32 heads in ONNX order and shapes."""
        result = {}
        for name, spec in self.p2["outputs"].items():
            v = planes_view(out2, spec)
            h, w = spec["hw"]
            r = np.ascontiguousarray(v.transpose(1, 2, 0).reshape(h*w*2, spec["cols"]), dtype=np.float32)
            if spec.get("activation") == "sigmoid":
                # Packed heads leave the class logits to the host (ONNX Sigmoid, FP32).
                np.negative(r, out=r)
                np.exp(r, out=r)
                r += 1
                np.reciprocal(r, out=r)
            elif "activation" in spec:
                raise ValueError(f"unknown activation {spec['activation']}")
            result[name] = r
        return result

    def names(self):
        return list(self.p2["outputs"])
