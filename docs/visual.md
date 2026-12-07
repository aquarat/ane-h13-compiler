# Mixed CLIP visual inference

Input is one preprocessed FP32 RGB tensor `[1,3,378,378]`; output is
one normalized FP32 `[1,1024]` image embedding. This package does not
compile the text encoder. Download the pinned [Immich DFN5B export](https://huggingface.co/immich-app/ViT-H-14-378-quickgelu__dfn5b/tree/a5925c6e44f6381544a7263296662135ff4df0ff):
you need `visual/model.onnx` **and all its adjacent FP32 external tensor
files** in their original locations. The graph alone contains no usable
projection weights. See the [upstream research-only model terms](../DISCLAIMER.md).

From the repository root, in the [build environment](setup.md):

```sh
python -m h13lab.clip.model_pack /models/visual/model.onnx /out/visual
sh h13lab/build.sh /libane-src/libane /out/native
python -m h13lab.clip.gate /out/visual /out/native \
  image-a.npy image-b.npy cpu-a.npy cpu-b.npy --calls 4 --replay
```

Supply two different preprocessed inputs and their independent FP32 ONNX
reference embeddings. Replay executes from the emitted coefficient banks on
CPU. Omit `--replay` to run the same alternating check on admitted hardware.
For matching preprocessing, decode to RGB; resize the short side to 378
with bicubic interpolation, floor the long-side dimension, center crop to
378 square and normalize per the export's RGB mean and standard deviation.
Pass contiguous NCHW FP32; decode and resize are outside the reported times.

```python
from h13lab.clip.runtime import open_visual

with open_visual("/out/visual", "/out/native") as visual:
    embedding, = visual.run(["embedding"], {"image": image})
```

The compiler selects the measured power-of-two output unit per projection.
It verifies all 130 program digests and the host archive before publishing
the manifest. The runtime checks each loaded program and recomputes its
coefficient bounds. Before **each submission**, it certifies the packed
FP16 input against the fixed cap, using a tighter sum-of-squares bound if
needed. A refusal or device error retires the session. Mixed attention
keeps all 730 tokens and 16 heads, accumulates FP16 partials in FP32 and
uses a stable FP32 softmax. No substitute reference vector is returned.

**Memory and fallback:** on M1 Max, keeping the accelerated and Vulkan
visual workers resident together reached a 7 GiB memory limit. Serializing
ownership, releasing clean file pages and exiting the GPU worker before
resuming ANE brought the cold combined peak (API, faces and visual) to
6.014 GiB. Faces stayed resident. Forced fallback returned byte-identical
Vulkan responses in 1.76–2.17 s; this is a cold-path test, not steady-state
throughput. An application must implement that handoff and its fallback
policy; the standalone encoder returns a vector or raises an error.

## M1 Pro production qualification

An always-on photo server runs faces and CLIP visual on the J314s ANE.
For background indexing it accepts slower requests in exchange for about
40% lower incremental whole-system energy than its resident Vulkan backend.

| Warm HTTP predictions | Calls | Median | p95 | Incremental system J/image |
|---|---:|---:|---:|---:|
| Vulkan | 24 | 0.881 s | 0.897 s | 14.63 |
| ANE + mixed NEON | 24 | 2.949 s | 3.058 s | 8.75 |
| ANE release recheck | 24 | 2.852 s | 2.974 s | 9.28 |

The comparison alternated two public images, twelve requests per image
per backend. It measured the whole system at 10 Hz, included a four-second
tail and subtracted the mean of the pre- and post-run idle power. These are
estimates: the Vulkan idle readings differed by 4.22 W, versus 0.23 W for
the ANE run. The recheck is a separate ANE run. At cutover the two
embeddings had FP32 CPU cosines of 0.99999042 and 0.99999232, with 130
confirmed ANE jobs each. Both face responses remained byte-exact.

In a separate 20-call block on the same M1 Pro, FP32 ONNX Runtime CPU
took **3.038 s median** (3.076 s p95) and used **78.455 J/image above
idle**. This measured the model call rather than HTTP. The two public
inputs passed cosine ≥0.995 against their FP32 references.

The **serving application** serializes visual backend ownership and checks
available memory and pressure before admitting or reloading the ANE visual
worker. With faces already loaded it requires 5.75 GiB available before
visual admission and retains a 3 GiB reserve. The API and workers share a
7 GiB limit with no swap. A pressure trip routes visual work to Vulkan;
re-entry requires five continuous healthy minutes. Forced transport and
worker failures returned byte-identical fallback responses. These policies
belong to the application, not the standalone encoder's device guard.

During a 15-minute observation there were no normal eligible requests;
this was an idle check, not a throughput test. One idle pressure trip
interrupted no request. The next public visual request resumed ANE,
completed 130 jobs and matched its CPU reference. The retained combined
memory peak was 4.507 GiB, with no memory-limit or OOM events.
