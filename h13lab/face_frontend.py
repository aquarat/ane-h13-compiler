"""Prepare fixed batch-one FP32 ONNX spatial subgraphs; no device code is emitted.

prepare_face_graph takes a loaded ModelProto, a concrete NCHW input shape, and
optionally a list of ONNX *value* names to return instead of the graph outputs.
Only their dependency closure is imported. The resulting ONNX graph includes
concrete shapes; its Conv parameters and channel affines remain FP32.
"""
from collections import Counter
from numbers import Integral

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _float32(array, what):
    with np.errstate(over="ignore"):
        result = np.asarray(array, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite FP32 {what}")
    return result


def _check_declared(value, shape):
    tensor = value.type.tensor_type
    if tensor.elem_type != TensorProto.FLOAT:
        raise ValueError(f"{value.name}: expected FP32")
    if tensor.HasField("shape"):
        dims = tensor.shape.dim
        if len(dims) != len(shape) or any(
            d.HasField("dim_value") and d.dim_value != size for d, size in zip(dims, shape)
        ):
            raise ValueError(f"{value.name}: declared shape conflicts with {shape}")


def _conv_geometry(shape, weight, bias, attrs):
    if weight.ndim != 4 or min(weight.shape) <= 0:
        raise ValueError("Conv requires nonempty OIHW weights")
    co, cg, kh, kw = weight.shape
    group = attrs.pop("group", 1)
    if group <= 0 or cg * group != shape[1] or co % group or bias.shape != (co,):
        raise ValueError("inconsistent Conv groups, channels or bias")
    if (kh, kw) not in ((1, 1), (3, 3)) or attrs.pop("kernel_shape", [kh, kw]) != [kh, kw]:
        raise ValueError("expected matching 1x1 or 3x3 kernel")
    strides = attrs.pop("strides", [1, 1])
    pads = attrs.pop("pads", [0] * 4)
    if strides not in ([1, 1], [2, 2]) or pads not in ([0] * 4, [1] * 4):
        raise ValueError("unsupported Conv strides or padding")
    if attrs.pop("auto_pad", b"NOTSET") != b"NOTSET" or attrs.pop("dilations", [1, 1]) != [1, 1]:
        raise ValueError("expected explicit padding and unit dilation")
    h, w = shape[2:]
    oh = (h + 2 * pads[0] - kh) // strides[0] + 1
    ow = (w + 2 * pads[1] - kw) // strides[1] + 1
    if min(oh, ow) <= 0:
        raise ValueError("empty Conv output")
    return (1, co, oh, ow), dict(group=group, strides=strides, pads=pads)


def _channel_slope(slope, channels):
    # ONNX right-aligns slope against N,C,H,W. A bare [C] denotes width,
    # even when C happens to equal W. Accept only scalar or channel slopes.
    dims = (1,) * (4 - slope.ndim) + slope.shape
    if dims not in ((1, 1, 1, 1), (1, channels, 1, 1)):
        raise ValueError("PRelu slope must broadcast as scalar or NCHW channel")
    return slope.reshape(dims)


def prepare_face_graph(model, input_shape, outputs=None):
    """Return a new, checked ONNX model. Refuse unsupported selected nodes.

    Supports standard opsets 11–18: biased or biasless Conv, inference
    BatchNormalization, scalar/channel PRelu, Relu and equal-shape Add.
    Standalone BN becomes a depthwise 1x1 Conv. Only a single-use Conv→BN
    edge may fold; requested intermediate values remain observable.
    PRelu becomes Where(x < 0, slope * x, x). All rounding is to FP32.
    """
    versions = [(v.domain, v.version) for v in model.opset_import]
    if len(versions) != 1 or versions[0][0] or not 11 <= versions[0][1] <= 18:
        raise ValueError("expected standard ONNX opset 11 through 18")
    if model.functions or model.training_info:
        raise ValueError("expected frozen graph without local functions or training graphs")
    graph = model.graph
    if len(graph.input) != 1 or graph.sparse_initializer:
        raise ValueError("expected one runtime input and dense frozen initializers")
    onnx.checker.check_model(model)
    x, = graph.input
    shape = tuple(input_shape)
    if (len(shape) != 4 or any(isinstance(d, bool) or not isinstance(d, Integral) or d <= 0
                               for d in shape) or shape[0] != 1):
        raise ValueError("expected concrete positive batch-one NCHW shape")
    shape = tuple(map(int, shape))
    _check_declared(x, shape)
    params = {t.name: t for t in graph.initializer}
    if x.name in params:
        raise ValueError("runtime input is also an overridable initializer")

    if isinstance(outputs, str):
        raise ValueError("outputs must be a sequence of value names")
    outputs = list(outputs) if outputs is not None else [v.name for v in graph.output]
    if not outputs or len(set(outputs)) != len(outputs):
        raise ValueError("expected distinct output values")
    needed = set(outputs)
    selected = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            selected.append(node)
            needed.update(node.input)
    nodes = list(reversed(selected))
    uses = Counter(value for node in nodes for value in node.input)
    uses.update(outputs)
    all_names = set(params) | needed | {v for node in graph.node for v in node.output}
    prefix = "face_"
    while any(n.startswith(prefix) for n in all_names):
        prefix += "_"

    shapes = {x.name: shape}
    declared = {v.name: v for v in [*graph.value_info, *graph.output]}
    emitted = {}
    initializers = {}
    bool_values = set()
    seq = 0

    def fresh():
        nonlocal seq
        seq += 1
        return f"{prefix}{seq}"

    def param(key):
        t = params.get(key)
        if t is None or t.data_type != TensorProto.FLOAT:
            raise ValueError(f"{key}: expected frozen FP32 initializer")
        if t.data_location == TensorProto.EXTERNAL:
            raise ValueError(f"{key}: load external initializer data before preparing the model")
        return _float32(numpy_helper.to_array(t), key)

    def constant(array):
        key = fresh()
        initializers[key] = numpy_helper.from_array(_float32(array, key), key)
        return key

    def emit(op, inputs, output, shape, **attrs):
        emitted[output] = helper.make_node(op, inputs, [output], **attrs)
        shapes[output] = shape

    for node in nodes:
        op = node.op_type
        if (node.domain or op not in ("Conv", "BatchNormalization", "PRelu", "Relu", "Add")
                or len(node.output) != 1):
            raise ValueError(f"{node.name}: unsupported {op} or output arity")
        out, = node.output
        src = node.input[0]
        if src not in shapes:
            raise ValueError(f"{op}: expected a spatial activation at {src}")
        shape = shapes[src]
        channels = shape[1]
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}

        if op == "Conv":
            key = node.input[1]
            weight = param(key)
            if weight.ndim != 4:
                raise ValueError("Conv requires OIHW weights")
            if len(node.input) == 3 and node.input[2]:
                bias_key = node.input[2]
                bias = param(bias_key)
                initializers[bias_key] = params[bias_key]
            else:
                bias = np.zeros(weight.shape[0], np.float32)
                bias_key = constant(bias)
            result, geometry = _conv_geometry(shape, weight, bias, attrs)
            initializers[key] = params[key]
            emit("Conv", [src, key, bias_key], out, result, **geometry)
        elif op == "BatchNormalization":
            if attrs.pop("training_mode", 0):
                raise ValueError("training BatchNormalization is unsupported")
            attrs.pop("momentum", None)  # Only updates running stats in training.
            epsilon = attrs.pop("epsilon", 1e-5)
            gamma, beta, mean, var = [param(k).astype(np.float64) for k in node.input[1:]]
            if any(v.shape != (channels,) for v in (gamma, beta, mean, var)):
                raise ValueError("BatchNormalization requires one parameter per channel")
            if not np.isfinite(epsilon) or epsilon < 0 or np.any(var < 0) or np.any(var + epsilon <= 0):
                raise ValueError("invalid BatchNormalization variance or epsilon")
            gain = gamma / np.sqrt(var + epsilon)
            prev = emitted.get(src)
            if prev is not None and prev.op_type == "Conv" and uses[src] == 1:
                activation, wk, bk = prev.input
                weight = numpy_helper.to_array(initializers[wk]) * gain[:, None, None, None]
                bias = (numpy_helper.to_array(initializers[bk]) - mean) * gain + beta
                geometry = {a.name: helper.get_attribute_value(a) for a in prev.attribute}
                del emitted[src], shapes[src]
            else:
                activation = src
                weight = gain[:, None, None, None]
                bias = beta - mean * gain
                geometry = dict(group=channels)
            emit("Conv", [activation, constant(weight), constant(bias)], out, shape, **geometry)
        elif op == "PRelu":
            slope = constant(_channel_slope(param(node.input[1]), channels))
            negative, scaled = fresh(), fresh()
            emit("Less", [src, constant(0)], negative, shape)
            bool_values.add(negative)
            emit("Mul", [src, slope], scaled, shape)
            emit("Where", [negative, scaled, src], out, shape)
        elif op == "Add":
            if shapes.get(node.input[1]) != shape:
                raise ValueError("expected equal-shape residual Add")
            emit(op, node.input, out, shape)
        else:
            emit("Relu", [src], out, shape)

        if attrs:
            raise ValueError(f"{op}: unsupported attributes {list(attrs)}")
        if out in declared:
            _check_declared(declared[out], shapes[out])

    def value_info(key):
        if key not in shapes:
            raise ValueError(f"unknown or non-spatial output {key!r}")
        dtype = TensorProto.BOOL if key in bool_values else TensorProto.FLOAT
        return helper.make_tensor_value_info(key, dtype, shapes[key])

    used_params = {key for node in emitted.values() for key in node.input}
    result = helper.make_graph(
        list(emitted.values()), "face-spatial-fp32", [value_info(x.name)],
        [value_info(k) for k in outputs],
        [t for k, t in initializers.items() if k in used_params],
        value_info=[value_info(k) for k in emitted if k not in outputs],
    )
    prepared = helper.make_model(result, ir_version=model.ir_version, opset_imports=model.opset_import)
    onnx.checker.check_model(prepared)
    return prepared
