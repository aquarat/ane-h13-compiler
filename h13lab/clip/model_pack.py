"""Offline: python -m h13lab.clip.model_pack MODEL.ONNX NEW_DIRECTORY.

Supply the FP32 external initializer files alongside the pinned ONNX graph.
The package manifest is published last; a partially built directory is not loadable.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .model import GRAPH, QUALIFIED
from .model_projection import GALLERY, bounds, compile_projection, decode_matrix, row_squares_q48, validate


class Weights:
    def __init__(self, filename):
        import onnx
        if hashlib.sha256(filename.read_bytes()).hexdigest() != GRAPH:
            raise ValueError("expected Immich's pinned ViT-H-14-378-quickgelu__dfn5b visual graph")
        graph = onnx.load(filename, load_external_data=False).graph
        self.tensors = {t.name: t for t in graph.initializer}
        self.nodes = {n.name: n for n in graph.node}
        self.root = filename.parent

    def get(self, name, shape):
        tensor = self.tensors[name]
        external = {e.key: e.value for e in tensor.external_data}
        location = self.root / external["location"]
        if (tensor.data_type != 1 or tuple(tensor.dims) != shape
                or location.stat().st_size != 4*np.prod(shape)):
            raise ValueError(f"unexpected dimensions, type or length: {name}")
        return np.memmap(location, mode="r", dtype="<f4", shape=shape)

    def operand(self, node, shape):
        return self.get(self.nodes[node].input[1], shape).T


def build(filename, root):
    weights = Weights(Path(filename))
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    manifest = {"graph_sha256": GRAPH, "variant": GALLERY, "projections": {}}

    def projection(name, matrix, bias, tokens):
        cout, cin = matrix.shape
        unit = QUALIFIED["projections"][name]["output_unit"]
        matrix = matrix.astype("<f2").astype("<f4") * unit
        if bias is not None:
            bias = bias.astype("<f2").astype("<f4") * unit
        program = compile_projection(matrix, bias, tokens)
        count = validate(program, cin, cout, tokens)
        # Check every bank of each program, including the FP16 conversion and
        # bias, against the original initializer before publishing the model.
        decoded, offset = decode_matrix(program, cin, cout)
        if (not np.array_equal(decoded, matrix.astype("<f2"))
                or not np.all(offset == (0 if bias is None else bias.astype("<f2")))):
            raise ValueError(f"weight round trip failed for {name}")
        digest = hashlib.sha256(program).hexdigest()
        if digest != QUALIFIED["projections"][name]["sha256"]:
            raise ValueError(f"{name}: compiled program differs from qualified bytes")
        certificate = bounds(decoded, offset)
        certificate["weight_l2_sq_q48"] = row_squares_q48(decoded)
        (root / f"{name}.anec").write_bytes(program)
        manifest["projections"][name] = dict(cin=cin, cout=cout, tokens=tokens, tasks=count,
                                            sha256=digest, output_unit=unit, bounds=certificate)

    patch = weights.get("visual.conv1.weight", (1280, 3, 14, 14)).reshape(1280, 588)
    projection("patch", patch, None, 729)

    def build_transformer():
        host = {
            "class": weights.get("onnx::Expand_5643", (1, 1, 1280)).reshape(1, 1280),
            "position": weights.get("onnx::Add_5650", (730, 1280)),
        }

        def norm(name):
            for kind in ("weight", "bias"):
                key = f"{name}.{kind}"
                host[key] = weights.get("visual."+key, (1280,))

        norm("ln_pre")
        norm("ln_post")
        for i in range(32):
            block = f"transformer.resblocks.{i}"
            src = f"visual.{block}."
            node = f"/visual/transformer/resblocks.{i}/"
            norm(block+".ln_1")
            norm(block+".ln_2")
            for op, matmul, biasname, cin, cout in [
                    ("qkv", "attn/MatMul", "attn.in_proj_bias", 1280, 3840),
                    ("out", None, "attn.out_proj.bias", 1280, 1280),
                    ("fc", "mlp/c_fc/MatMul", "mlp.c_fc.bias", 1280, 5120),
                    ("proj", "mlp/c_proj/MatMul", "mlp.c_proj.bias", 5120, 1280)]:
                matrix = (weights.operand(node+matmul, (cin, cout)) if matmul else
                          weights.get(src+"attn.out_proj.weight", (cout, cin)))
                projection(f"{i}.{op}", matrix, weights.get(src+biasname, (cout,)), 730)
        projection("pooled", weights.operand("/visual/MatMul", (1280, 1024)), None, 1)
        np.savez(root/"host.npz", **host)
    build_transformer()
    digest = hashlib.sha256((root/"host.npz").read_bytes()).hexdigest()
    if digest != QUALIFIED["host_sha256"]:
        raise ValueError("host coefficients differ from the qualified model")
    manifest["assets"] = {"host.npz": digest}
    tmp = root/"manifest.json.partial"
    tmp.write_text(json.dumps(manifest, indent=2)+"\n")
    tmp.rename(root/"manifest.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    info = build(args.graph, args.package)
    print("validated programs:", len(info["projections"]),
          "tasks:", sum(p["tasks"] for p in info["projections"].values()))
