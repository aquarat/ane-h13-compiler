"""Batch-one hybrid ViT-H/14-378. Input: production-preprocessed float pixels."""
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from .model_projection import GALLERY, admit, bounds, decode_matrix, row_squares_q48, validate


GRAPH = "b291734c23e5f5ed70fef7bf564ff7069e65d066b0b070f04f9fbccc7daa2400"
QUALIFIED = json.loads(Path(__file__).with_name("qualified.json").read_text())


def dimensions(name):
    if name == "patch":
        return 588, 1280, 729
    if name == "pooled":
        return 1280, 1024, 1
    block, kind = name.split(".")
    if block not in {str(i) for i in range(32)}:
        raise ValueError(f"unexpected CLIP block: {block}")
    cin, cout = {"qkv": (1280, 3840), "out": (1280, 1280),
                 "fc": (1280, 5120), "proj": (5120, 1280)}[kind]
    return cin, cout, 730


class Package:
    def __init__(self, root, *, release_file_cache=False):
        self.root = Path(root)
        self.release_file_cache = release_file_cache
        self.manifest = json.loads((self.root/"manifest.json").read_text())
        if self.manifest["graph_sha256"] != GRAPH:
            raise ValueError("unexpected source graph")
        self.variant = self.manifest.get("variant")
        if (self.variant != GALLERY or set(self.manifest["projections"]) != set(QUALIFIED["projections"])
                or self.manifest["assets"].get("host.npz") != QUALIFIED["host_sha256"]):
            raise ValueError("expected the qualified mixed visual model")
        for name, expected in QUALIFIED["projections"].items():
            if any(self.manifest["projections"][name].get(k) != v for k, v in expected.items()):
                raise ValueError(f"{name}: unqualified projection")

    def unit(self, name):
        return QUALIFIED["projections"][name]["output_unit"]

    def checked(self, name, digest):
        with (self.root/name).open("rb") as source:
            data = source.read()
            if self.release_file_cache:
                # The program is copied into validated hardware buffers;
                # its clean filesystem pages need not remain a second copy.
                os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"package checksum mismatch: {name}")
        return data

    def asset(self, name):
        data = self.checked(name, self.manifest["assets"][name])
        return np.load(io.BytesIO(data), allow_pickle=False)

    def program(self, name):
        dims = dimensions(name)
        spec = self.manifest["projections"][name]
        if tuple(spec[k] for k in ("cin", "cout", "tokens")) != dims:
            raise ValueError(f"unexpected manifest layout: {name}")
        data = self.checked(f"{name}.anec", QUALIFIED["projections"][name]["sha256"])
        if validate(data, *dims) != spec["tasks"]:
            raise ValueError(f"unexpected task count: {name}")
        w, b = decode_matrix(data, *dims[:2], dtype=np.float16)
        expected = bounds(w, b)
        expected["weight_l2_sq_q48"] = row_squares_q48(w)
        if spec["bounds"] != expected:
            raise ValueError(f"{name}: coefficient bounds do not match load bytes")
        return data


class Replay:
    """FP32 accumulation with FP16 boundaries, using the actual ANEC banks.

    Stream one matrix at a time by default. Cache decoded FP32 weights only
    when explicitly requested (~2.53 GB for repeated full-model CPU replay).
    """
    def __init__(self, package, cache=False):
        self.package = Package(package)
        self.cache = {} if cache else None
        self.headroom = {}

    def project(self, name, x):
        cin, cout, tokens = dimensions(name)
        if x.shape != (tokens, cin):
            raise ValueError(f"{name}: wrong activation shape {x.shape}")
        if self.cache is not None and name in self.cache:
            weight, bias = self.cache[name]
        else:
            data = self.package.program(name)
            weight, bias = decode_matrix(data, cin, cout)
            if self.cache is not None:
                self.cache[name] = weight, bias
        x16 = x.astype("<f2")
        self.headroom[name] = admit(name, self.package.manifest["projections"][name], x16)
        unit = self.package.unit(name)
        y = (x16.astype(np.float32) @ weight.T + bias).astype("<f2").astype(np.float32)
        if not np.isfinite(y).all():
            raise ValueError(f"{name}: nonfinite FP16 projection")
        return y if unit == 1 else y / np.float32(unit)


def patches(pixel_values):
    x = np.asarray(pixel_values)
    if x.shape == (1, 3, 378, 378):
        x = x[0]
    if x.shape != (3, 378, 378) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("expected finite, preprocessed float32 RGB [3,378,378]")
    return x.reshape(3, 27, 14, 27, 14).transpose(1, 3, 0, 2, 4).reshape(729, 588)


def attention(qkv):
    q, k, v = qkv.reshape(730, 3, 16, 80).transpose(1, 2, 0, 3)
    scale = np.float32(80**-0.25)  # ONNX scales both operands before MatMul
    scores = (q*scale) @ (k*scale).transpose(0, 2, 1)
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    return (scores @ v).transpose(1, 0, 2).reshape(730, 1280)


def compare(y, ref, tolerance, label):
    if y.shape != ref.shape or not np.isfinite(y).all() or not np.isfinite(ref).all():
        raise ValueError(f"{label}: nonfinite or mismatched output shape")
    diff = y-ref
    rel = float(np.linalg.norm(diff) / max(float(np.linalg.norm(ref)), 1e-12))
    if not rel <= tolerance:
        raise ValueError(f"{label}: relative L2 {rel:g} > {tolerance:g}")
    return {"relative_l2": rel, "max_abs": float(np.abs(diff).max())}


def checked_projection(backend, name, x, ref, tolerance):
    try:
        y = backend.project(name, x)
        summary = compare(y, ref, tolerance, name)
        if getattr(backend, "report_gate", None):
            backend.report_gate(name, summary)
        return y, summary
    except BaseException:
        if hasattr(backend, "close"):
            backend.close()
        raise


class VisualModel:
    def __init__(self, package, projections, *, check_against=None, tolerance=0.005,
                 attention_fn=attention):
        """With check_against=Replay(package), stop at the first wrong projection."""
        with Package(package).asset("host.npz") as arrays:
            self.host = {name: arrays[name] for name in arrays.files}
        self.backend = projections
        self.check_against = check_against
        self.tolerance = tolerance
        self.attention = attention_fn

    def project(self, name, x):
        if self.check_against is None:
            return self.backend.project(name, x)
        ref = self.check_against.project(name, x)
        return checked_projection(self.backend, name, x, ref, self.tolerance)[0]

    def norm(self, x, name):
        centered = x-x.mean(axis=-1, keepdims=True)
        var = np.square(centered).mean(axis=-1, keepdims=True)
        return centered / np.sqrt(var+np.float32(1e-5)) * self.host[name+".weight"] + self.host[name+".bias"]

    def encode(self, pixel_values):
        patch = self.project("patch", patches(pixel_values))
        x = np.concatenate((self.host["class"], patch)) + self.host["position"]
        x = self.norm(x, "ln_pre")
        for i in range(32):
            block = f"transformer.resblocks.{i}"
            qkv = self.project(f"{i}.qkv", self.norm(x, block+".ln_1"))
            x += self.project(f"{i}.out", self.attention(qkv))
            hidden = self.project(f"{i}.fc", self.norm(x, block+".ln_2"))
            with np.errstate(over="ignore"):  # exp(+large) -> +inf, sigmoid -> 0
                hidden /= 1 + np.exp(-np.float32(1.702)*hidden)
            x += self.project(f"{i}.proj", hidden)
        y = self.project("pooled", self.norm(x[:1], "ln_post"))[0]
        length = np.linalg.norm(y)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("nonfinite or zero CLIP embedding")
        return y / length
