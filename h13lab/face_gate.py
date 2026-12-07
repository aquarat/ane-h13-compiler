"""Gate resident H13 face programs against CPU ONNX Runtime on alternating inputs."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from face_runtime import input_tensor, open_model
from antelope import GLINTR100_ONNX


MODEL_HASH = {
    "glintr100": GLINTR100_ONNX,
    "recognition": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    "detection": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
}
STAGES = {
    "glintr100": {"embedding": ("1333",)},
    "recognition": {"embedding": ("683",)},
    "detection": {"laterals": ("380", "381", "382"),
                  "heads": ("448", "471", "494", "451", "474", "497", "454", "477", "500")},
}
SCORES = {"448", "471", "494"}


def references(model, path, inputs):
    import onnx
    import onnxruntime as ort

    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_HASH[model]:
            raise ValueError("reference model differs from the qualified face ONNX")
    graph = onnx.load(path)
    if model == "detection":
        for name in STAGES[model]["laterals"]:
            graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    names = [name for stage in STAGES[model].values() for name in stage]
    input_name, = [v.name for v in session.get_inputs()]
    return [dict(zip(names, session.run(names, {input_name: x}), strict=True)) for x in inputs]


def matches(name, actual, reference):
    if actual.shape != reference.shape or actual.dtype != np.float32 or not np.isfinite(actual).all():
        return False
    a, b = actual.astype("f8").ravel(), reference.astype("f8").ravel()
    if name in SCORES:
        return a.min() >= 0 and a.max() <= 1 and np.abs(a - b).max() <= .03
    norm = np.linalg.norm(b)
    if np.linalg.norm(a - b) > .05 * norm:
        return False
    if name in ("683", "1333"):
        return norm > 0 and a @ b >= .995 * np.linalg.norm(a) * norm
    return True


class CallCheck:
    def __init__(self, stages, refs, other, previous_inputs):
        self.stages = stages
        self.pending = list(stages)
        self.refs = refs
        self.other = other
        self.previous = previous_inputs
        self.in_flight = None

    def before(self, stage, packed):
        if not self.pending or self.pending[0] != stage or self.in_flight is not None:
            raise RuntimeError(f"unexpected submission: {stage}")
        digest = hashlib.sha256(memoryview(packed).cast("B")).digest()
        if digest == self.previous.get(stage):
            raise ValueError(f"{stage}: packed input repeats the preceding submission for this program")
        self.previous[stage] = digest
        self.in_flight = stage

    def after(self, stage, outputs):
        if self.in_flight != stage or set(outputs) != set(self.stages[stage]):
            raise RuntimeError(f"{stage}: unexpected result")
        for name, output in outputs.items():
            if not matches(name, output, self.refs[name]):
                raise ValueError(f"{stage}/{name}: output differs from this input's CPU reference")
        if all(matches(name, output, self.other[name]) for name, output in outputs.items()):
            raise ValueError(f"{stage}: output also matches the other input's reference")
        self.pending.pop(0)
        self.in_flight = None


def validate_pair(model, inputs):
    if len(inputs) != 2:
        raise ValueError("exactly two inputs are required")
    a, b = (input_tensor(x, 640 if model == "detection" else 112) for x in inputs)
    if np.array_equal(a.astype("<f2"), b.astype("<f2")):
        raise ValueError("the two inputs must differ after FP16 conversion")


def gate(model, infer, inputs, refs, calls):
    validate_pair(model, inputs)
    if calls < 2 or calls % 2:
        raise ValueError("use an even call count of at least two")
    stages = STAGES[model]
    if len(refs) != 2:
        raise ValueError("expected two CPU references")
    for ref in refs:
        for names in stages.values():
            for name in names:
                if not np.isfinite(ref[name]).all() or ref[name].dtype != np.float32:
                    raise ValueError(f"{name}: invalid CPU reference")
    previous = {}
    for index in range(calls):
        case = index % 2
        check = CallCheck(stages, refs[case], refs[1 - case], previous)
        infer(inputs[case], check)
        if check.pending:
            raise RuntimeError(f"missing validated submission: {check.pending[0]}")


def counters():
    stats = dict(line.split() for line in Path("/sys/class/accel/accel0/device/ane_stats").read_text().splitlines())
    lines = Path("/proc/interrupts").read_text().splitlines()
    irq, = [line for line in lines if "66307 Level" in line and "apple-dart" in line]
    faults = sum(map(int, irq.split("AIC2")[0].split()[1:]))
    return int(stats["jobs"]), faults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_HASH)
    parser.add_argument("package", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("input", type=Path, nargs=2, help="two different preprocessed FP32 NCHW .npy files")
    parser.add_argument("--calls", type=int, default=4)
    parser.add_argument("--lib-dir", type=Path, help="build.sh output directory (default: beside this script)")
    args = parser.parse_args()
    if args.calls < 2 or args.calls % 2:
        parser.error("--calls must be an even number of at least two")
    inputs = [np.load(path, allow_pickle=False) for path in args.input]
    validate_pair(args.model, inputs)
    refs = references(args.model, args.onnx, inputs)
    with open_model(args.model, args.package, lib_dir=args.lib_dir) as infer:
        jobs, faults = counters()
        if faults:
            raise RuntimeError(f"DART already has {faults} fault interrupts")
        gate(args.model, infer, inputs, refs, args.calls)
        after = counters()
        submissions = args.calls * len(STAGES[args.model])
        if after != (jobs + submissions, 0):
            raise RuntimeError(f"unexpected (jobs, DART fault interrupts): before={(jobs, faults)}, after={after}")
    print(f"Passed {args.calls} alternating calls ({len(STAGES[args.model])} checked submissions per call)")


if __name__ == "__main__":
    main()
