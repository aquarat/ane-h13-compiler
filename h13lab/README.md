# Face compiler and runtime entry points

[`scripts/build-face.py`](../scripts/build-face.py) builds a model package
from a local `buffalo_l` or `antelopev2` ONNX file. `real_recognition.RealRecognizer.compile`
emits the recognition trunk and prepares the host projection;
`linked_detection.DetectorLowering.compile` emits the detector backbone,
neck/heads and tensor placements. See [setup](../docs/setup.md) for the
presets, model revision and patched libane build.

Run `python -m unittest discover -s h13lab` from the repository root for the
device-free tests. Set `BUFFALO_L_DIR` to a local model checkout to include
the ONNX frontend tests, and `DETECTOR_ONNX` to its `detection/model.onnx` to
include exact detector rebuilds. `GLINTR100_ONNX` enables the 321-task
antelopev2 recognizer check. The separate [visual compiler and runtime](../docs/visual.md)
share the same AArch64 build environment.

## Inference

Build the native libraries on AArch64 Linux:

```sh
sh h13lab/build.sh /path/to/patched/libane out/native
```

On a supported J314c or J314s with the deadline-guarded driver, use the resident
runtime with `h13lab` on `PYTHONPATH`. `open_model` keeps the program(s)
loaded across calls; use one inference call at a time.

```python
from face_runtime import open_model

with open_model("recognition", "out/v10s", lib_dir="out/native") as infer:
    embedding = infer(x)["683"]  # FP32 [1, 512]
```

`x` is the original ONNX model's preprocessed FP32 NCHW tensor:
`[1,3,112,112]` for recognition or `[1,3,640,640]` for detection. With
`open_model("detection", "out/d10b7p", ...)`, inference returns a dictionary
of nine FP32 heads keyed by the ONNX output names.
For antelopev2 use `open_model("glintr100", "out/glintr100", ...)` and
read `infer(x)["1333"]`; use `open_model("detection", "out/scrfd", ...)`
for its shared SCRFD detector.

## Hardware gate

Provide two distinguishable, preprocessed input tensors as `.npy` files:

```sh
python h13lab/face_gate.py recognition out/v10s models/recognition/model.onnx \
    face-a.npy face-b.npy --lib-dir out/native --calls 4
python h13lab/face_gate.py detection out/d10b7p models/detection/model.onnx \
    image-a.npy image-b.npy --lib-dir out/native --calls 4
```

The gate computes independent CPU ONNX Runtime references for both inputs
before opening the device. It runs A, B, A, B on the same resident programs.
On every submission it checks that the packed FP16 input differs from the
previous input to that program, including the bridged input to detector
program 2. Every output must match its own reference; the stage must not
also match the other input. This catches stale L2 contents that can make a
same-input rerun look correct. The gate also checks that the driver's job
count rose by the expected number and DART fault interrupts stayed at zero.

The recognizer must meet relative L2 ≤ 0.05 and cosine similarity ≥ 0.995.
The detector checks all three backbone laterals before the bridge, then all
nine heads. Laterals, box and landmark tensors must meet relative L2 ≤ 0.05;
score tensors must lie in [0, 1] with maximum absolute error ≤ 0.03.
These checks cover the network outputs, before detection postprocessing.
`--calls` accepts any positive even count. Gate timing includes validation
and should not be used to benchmark inference.
