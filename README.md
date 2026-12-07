# H13 Neural Engine compiler for Linux

This compiler emits native H13 Neural Engine programs for the `buffalo_l`
and `antelopev2` face networks and the learned projections in a mixed
CLIP ViT-H/14 visual encoder. It builds
from ONNX on Linux, without Core ML or Apple's compiler. On a 14-inch
M1 Max MacBook Pro, the recognizer ran in **3.55 ms on the engine** at
level 5; the full call, including the host projection, took **4.89 ms**
(warm median).

**[Build and test on Linux](docs/setup.md)** ·
**[Run inference and validate outputs](h13lab/README.md)** ·
**[Model terms and provenance](DISCLAIMER.md)** ·
**[Attribution](NOTICE)**

## Performance at a glance

Each cell gives **warm median latency / whole-system energy above idle**.
Face rows use **ms / mJ** per aligned face or input photo; CLIP rows use
**s / J** per image. ANE entries use the boot performance level unless labeled L5.

| Model · board | Per | ANE | CPU (ORT) | Vulkan | Core ML |
|---|---|---|---|---|---|
| [`buffalo_l` recognizer · M1 Max J314c](docs/performance-and-energy.md#warm-inference-on-t6001) | face | 10.72 / 27.2<br>L5: 4.89 / 32.9 | 31.85 / 1,143 | 25.10 / 542 | 2.79 / ≈41 |
| [`buffalo_l` detector · M1 Max J314c](docs/performance-and-energy.md#warm-inference-on-t6001) | photo | 23.13 / 63.2<br>L5: 9.77–9.79 / 70.0–70.6 | 51.74 / 2,154 | 53.99 / 1,082 | 5.5–7.8 / ≈45–47 |
| [`antelopev2` SCRFD · M1 Max J314c](#additional-boards-and-networks) | photo | 27.06 / 45.0 | 92.63 / 2,280.3 | 53.94 / 1,066.5 | not measured |
| [`antelopev2` glintr100 · M1 Max J314c](#additional-boards-and-networks) | face | 17.64 / 42.6 | 94.96 / 2,254.9 | 42.90 / 910.4 | not measured |
| [`antelopev2` SCRFD · M1 Pro J314s](docs/performance-and-energy.md#paired-antelopev2-inference-on-m1-pro) | photo | 38.34 / 85.9 | 92.13 / 2,232.1 | 102.99 / 1,153.2 | not measured |
| [`antelopev2` glintr100 · M1 Pro J314s](docs/performance-and-energy.md#paired-antelopev2-inference-on-m1-pro) | face | 17.65 / 178.5 | 93.19 / 2,299.1 | 66.33 / 1,022.1 | not measured |
| [CLIP visual · M1 J274](docs/related-models-and-hardware.md#clip-visual-encoder-hardware-timing-and-gallery-accuracy-are-separate) | image | 0.871 / 8.28 | 3.242 / 77.47 | 1.854 / 20.33 | not measured |
| [CLIP visual · M1 Pro J314s](docs/visual.md#m1-pro-production-qualification) | image | 2.949 / 8.75 | 3.038 / 78.455 (model only) | 0.881 / 14.63 | not measured |

Face calls include host work; the paired M1 Pro ANE calls also include local
socket transfer. The detectors share an ONNX graph; `buffalo_l`
uses `d10b7p`, `antelopev2` uses `fullsci`, and Core ML was timed only in
the `buffalo_l` comparison on macOS. M1 CLIP measures a tensor to an embedding;
on M1 Pro, ANE and Vulkan include HTTP, while ORT CPU measures the model call.

## What runs where

| Model | Device work | Host work |
|---|---|---|
| `w600k_r50` recognizer, 112 × 112 | One linked program. The `v10s` preset uses sparse channel operations and 8-bit palettes for selected convolutions. | Pack rows, read the final 512 × 7 × 7 activation, and project to a 512-value embedding. The measured fast path used a two-thread NEON projection. |
| `det_10g` detector, 640 × 640 | Two programs. `d10b7p` runs the backbone and laterals using seven-row stem bands, then runs the neck and heads. | Pack the input, bridge the laterals with nearest-neighbour upsampling, and unpack nine output heads including the class sigmoid. |

`antelopev2` uses the identical `fullsci` SCRFD detector and a deeper,
49-block recognizer. The `glintr100` preset runs 321 tasks and finishes
with a separate learned host projection to raw `[1,512]` output `1333`.
The [DFN5B visual encoder](docs/visual.md) uses 130 programs (1,929
tasks) and mixed NEON host attention to return a 1,024-value embedding.

The code generates spatial descriptors, packs coefficients, links tasks,
places intermediates in L2 and validates the result. A CPU replay models
the data flow independently of the driver. This is a fixed-shape
compiler: support for an operator in one of these networks does not imply
support for arbitrary ONNX graphs, dynamic batching or broadcasting.

## Measured results

The following `buffalo_l` results are from the same J314c M1 Max, batch one. **Device time** comes from task-manager
timestamps. **Call latency** includes the host work. The detector's first
program accounts for most of its device time, but is only part of a call.

| Preset | Device ms, boot / level 5 | Energy above idle, mJ/call, boot / level 5 |
|---|---:|---:|
| Recognizer `v10s` | 8.99 / 3.55 | 27.2 / 32.9 |
| Detector `d10b7p` | 16.07 / 6.10 (first program) | 63.2 / 70.0–70.6 |
| Detector `fullsci` | 17.49 / 5.46 (first program) | 46.4–50.7 / 78.7 |

Core ML is a measured comparison on macOS on the same machine. Its
recognizer prediction took 2.79 ms and about 41 mJ above idle; the
detector used about 45–47 mJ. Comparing the recognizer's Linux **call**
at level 5 with Core ML gives about 1.75× latency. Comparing only Linux
**device** time gives 1.27× and omits the host projection.

**Choosing a detector:** keep `d10b7p` for general use. For an always-on
boot-level server such as Immich, select `fullsci` explicitly. Idle power
is already being spent; the measured marginal energy per detection fell
by 21–25% against the earlier default (`d10b6`). Gross energy stayed near
187 mJ because the longer call includes more idle time. At level 5
`fullsci` finishes sooner but uses more energy above idle. Selection is
explicit; a change of performance level does not change the program.

### From the first lowering to the current presets

**Warm latency.** Both Linux series include host work. The line or shaded
band is the Core ML prediction time on the same laptop under macOS.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/recognizer-latency-dark.svg">
  <img width="710" src="charts/recognizer-latency.svg" alt="Recognizer call times through v10s; level-5 v10s reaches 4.89 ms versus Core ML at 2.79 ms.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/detector-latency-dark.svg">
  <img width="710" src="charts/detector-latency.svg" alt="Detector latency through d10b7p and fullsci; the latter is faster at level 5 but slower at boot.">
</picture>

**Whole-system energy.** The recognizer uses less energy above idle than
Core ML at both levels. Gross energy gives a different ranking because
it includes the system's idle draw for the duration of the call.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/recognizer-energy-dark.svg">
  <img width="710" src="charts/recognizer-energy.svg" alt="Recognizer gross and above-idle energy for Linux ANE, CPU, Vulkan, and macOS Core ML.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/detector-energy-dark.svg">
  <img width="710" src="charts/detector-energy.svg" alt="Detector fullsci approaches Core ML's 45–47 mJ per call above idle at boot level.">
</picture>

**Where the time goes.** The recognizer gained the most at 14 × 14 from
streaming and keeping activations on chip. In the detector, banding the
160 × 160 residual blocks paid off at level 5 but cost time at boot.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/recognizer-stages-dark.svg">
  <img width="710" src="charts/recognizer-stages.svg" alt="Device time by recognizer input resolution, wider tasks versus streaming and L2 reuse.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/detector-stages-dark.svg">
  <img width="710" src="charts/detector-stages.svg" alt="Detector first-program stage times for d10b6 and fullsci at boot and level 5.">
</picture>

**Work per inference.** Counts are for the emitted device programs, which
are identical at both clock levels. Sparse MACs are dense-equivalent;
they include products the engine can skip.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/recognizer-work-dark.svg">
  <img width="710" src="charts/recognizer-work.svg" alt="Recognizer work falls from 2,339 tasks to 164 as padding and splitting change.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/detector-work-dark.svg">
  <img width="710" src="charts/detector-work.svg" alt="Detector banding increases work: 293 tasks with d10b7p versus 898 with fullsci.">
</picture>

[Data, captions, coefficient comparison and reproducible chart build](charts/README.md)

### Additional boards and networks

| Model and board | Whole-call median | Energy above idle | Measurement boundary |
|---|---:|---:|---|
| `glintr100`, M1 Max J314c | 17.64 ms/face | 42.6 mJ/face | Aligned tensor to raw embedding, host projection included |
| SCRFD `fullsci`, M1 Max J314c | 27.06 ms/photo | 45.0 mJ/photo | Input tensor to nine heads; excludes decode, NMS and alignment |
| `v10s` / `d10b7p` / `fullsci`, M1 Pro J314s | 10.40 / 22.17 / 23.74 ms | 21.8 / 67.3 / 47.5 mJ/call | Earlier boot-level qualification; separate from the paired worker benchmark above |
| Mixed CLIP visual, M1 J274 | 0.871 s/image | 8.28 J/image | Preprocessed tensor to normalized embedding, same boot as Vulkan (1.854 s, 20.33 J) |
| Mixed CLIP visual, M1 Pro J314s | 2.949 s/image | 8.75 J/image | Warm HTTP prediction; resident Vulkan took 0.881 s and used 14.63 J/image |

For an M1 Max photo with one recognized face, adding the two `antelopev2`
calls gives **87.6 mJ above idle**, compared with 1,977 mJ on Vulkan and
4,535 mJ on CPU under the same protocol. This is an inference estimate,
not the power consumption of a photo service.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/antelopev2-comparison-dark.svg">
  <img width="710" src="charts/antelopev2-comparison.svg" alt="SCRFD and glintr100 matched against CPU and Vulkan on M1 Max.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/j314s-comparison-dark.svg">
  <img width="710" src="charts/j314s-comparison.svg" alt="M1 Pro boot-level face call times and energy.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/clip-comparison-dark.svg">
  <img width="710" src="charts/clip-comparison.svg" alt="Mixed CLIP, Vulkan and CPU visual embedding time and energy on M1.">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/j314s-clip-comparison-dark.svg">
  <img width="710" src="charts/j314s-clip-comparison.svg" alt="M1 Pro CLIP: the ANE used about 40% less incremental system energy than Vulkan, but took 3.35 times as long per warm request.">
</picture>

## Qualification

| Failure seen during development | Rule enforced before execution |
|---|---|
| Task never starts, or completion events overrun the driver | Match predecessor and terminal state to chain position; emit terminal events only. |
| Coefficient stream loses alignment across jobs | Require an exact padded segment size for an 8-bit palette. |
| A later input returns a previous input's data | Order L2 reads after their writers, enforce lifetimes, and alternate distinguishable inputs in the hardware gate. |
| Stride-two convolution returns wrong columns | Check the strip against the tile and require measured staging on narrow surfaces. |

The [full validator table](docs/h13-validation.md) distinguishes stalls
from silent wrong results. The [hardware history](docs/h13-hardware-lessons.md)
explains how each lowering changed; the [measurement notes](docs/performance-and-energy.md)
give the energy estimator, comparison boundaries and soak evidence.

The original face-preset results apply to **T6001, board J314c**, under the Linux
test driver at the initial performance level and level 5. The detector
default passed 69,263 alternating calls at the boot level and 163,335 at
level 5; the `fullsci` boot-level soak passed 64,661. Those comparisons
were byte-exact against each input's gated hardware output; agreement
with FP32 ONNX is evaluated separately with numerical tolerances.
The standalone packages reproduce those device programs byte for byte.
The packaged runtime has also been exercised with device-free replay;
it has not undergone a separate hardware soak.

**M1 Pro (T6000, J314s)** passed board-specific admission, six exact
arithmetic jobs and alternating face gates. `fullsci` and `glintr100`
serve an always-on photo server with CPU fallback. In the [paired inference
benchmark](docs/performance-and-energy.md#paired-antelopev2-inference-on-m1-pro),
one detection plus one recognition cost about 0.264 J above idle on ANE,
2.175 J on Vulkan and 4.531 J on CPU. The same server uses
mixed CLIP on the ANE for background indexing, prioritizing energy over
latency, with [pressure-aware Vulkan fallback](docs/visual.md#m1-pro-production-qualification).
See the [J314s
setup and qualification](docs/setup.md#m1-pro-j314s) for driver status,
tested presets and soak lengths.

An earlier recognizer also passed a narrower M1 Mac mini gate. This
release does not qualify the current pair of presets on every H13 chip.
M2/H14 uses a different firmware interface. macOS is a comparison
platform, not a supported runtime for these programs.
See [other models and hardware](docs/related-models-and-hardware.md) for
the Parakeet CPU result, CLIP's measured scope and experimental H14 findings.

The build needs the separately licensed [InsightFace models](docs/setup.md#model-and-offline-tests).
Code is [MIT licensed](LICENSE). This independent project is not affiliated
with Apple.
