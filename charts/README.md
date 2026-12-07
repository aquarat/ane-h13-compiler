# H13 compiler measurements

Two face models on one Apple M1 Max (T6001): the `w600k_r50` recognizer
(112 × 112 input) and the `det_10g` detector (640 × 640 input). Boot is the
ANE's initial performance level; level 5 is a higher setting. The Core ML
measurements used macOS on the same machine, with its own power management.
All values are from our measurements or our counts of the programs measured.

## Whole-call latency

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="recognizer-latency-dark.svg">
  <img src="recognizer-latency.svg" alt="Recognizer warm-call latency at two ANE levels; Core ML reference at 2.79 ms.">
</picture>

**Recognizer.** Linux v10s takes 10.72 ms at boot and 4.89 ms at level 5,
including the final CPU projection. Core ML takes 2.79 ms. The ANE portion of
v10s alone takes 8.99 and 3.55 ms, respectively. ORT CPU took 31.85 ms
per face and Vulkan took 25.10 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="detector-latency-dark.svg">
  <img src="detector-latency.svg" alt="Detector warm-call latency at two ANE levels; Core ML range from 5.5 to 7.8 ms.">
</picture>

**Detector.** The default seven-row stem (d10b7p) takes 23.13 ms at boot and
9.77–9.79 ms at level 5. Banded residual blocks (fullsci, optional) take
25.60–27.11 and 8.45 ms. Each Linux point includes both ANE programs and the
intervening CPU work. The Core ML band spans its measured 5.5–7.8 ms.
ORT CPU took 51.74 ms per photo and Vulkan took 53.99 ms. The CPU and
Vulkan points in both latency charts come from the same three rotated
rounds as their above-idle energy measurements.

Source: [latency.csv](latency.csv). Linux values are median elapsed times
across warm benchmark calls. A range spans reported run values, rather
than individual calls or a confidence interval. Load time and application
steps outside the model call are excluded. Selected compiler versions were
benchmarked in different runs; small differences can include run variation.

## Energy per model call

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="recognizer-energy-dark.svg">
  <img src="recognizer-energy.svg" alt="Recognizer gross and above-idle energy for the ANE, Core ML, Vulkan and CPU.">
</picture>

**Recognizer.** V10s uses 27.2 mJ above idle at boot and 32.9 mJ at level 5.
Both are below Core ML's approximately 41 mJ; **gross** energy is higher at
both Linux levels. Vulkan and ONNX Runtime CPU use 542 and 1,143 mJ above idle.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="detector-energy-dark.svg">
  <img src="detector-energy.svg" alt="Detector gross and above-idle energy; fullsci saves marginal energy at boot but costs more at level 5.">
</picture>

**Detector.** At boot, fullsci uses 46.4–50.7 mJ above idle versus 63.2 mJ
for d10b7p, while their gross values are within 2 mJ. At level 5 the order
reverses: 78.7 mJ above idle for fullsci versus 70.0–70.6 mJ for d10b7p.
Core ML uses about 45–47 mJ above idle.

Source: [energy.csv](energy.csv). Gross includes the machine's idle draw;
above-idle energy subtracts the measured baseline. Linux values use the
lag-corrected v2 whole-system measurement over blocks of repeated model
calls; Core ML uses a separate lag-corrected macOS measurement. These include
CPU work and memory traffic. Idle draw varies across runs and operating
systems, which particularly affects gross energy. CPU and Vulkan references
were measured separately; ANE levels do not apply to them. Repeated Linux
runs are separate CSV rows; the figure spans their values without averaging.

## Where device time goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="recognizer-stages-dark.svg">
  <img src="recognizer-stages.svg" alt="Five recognizer stages before and after L2 reuse; the 14 by 14 stage saves the most time at both levels.">
</picture>

**Recognizer stages.** Tasks are grouped by input resolution. From v3
(wider tasks) to v8 (streaming and L2 reuse), the 14 × 14 stage drops from
5.85 to 4.85 ms at boot and from 3.55 to 1.72 ms at level 5. The CPU
projection is outside the device profile.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="recognizer-coefficients-dark.svg">
  <img src="recognizer-coefficients.svg" alt="Whole-trunk device time as channel, convolution and sparse coefficient encodings are added.">
</picture>

**Recognizer coefficients.** At level 5, adding palettes for the 14 × 14
convolutions cuts trunk time from 4.20 to 3.71 ms; boot-level time stays at
9.80 ms. These are whole-trunk measurements after successive changes, not
isolated layer timings. Convolution palettes trade accuracy for time: relative
L2 error against the CPU reference rises from approximately 0.017 (v8) to
0.034 (v9cw14). V10s uses sparse encoding for eligible channel operations;
its measured embeddings match v9cw14's byte for byte on the two test inputs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="detector-stages-dark.svg">
  <img src="detector-stages.svg" alt="Detector program 1 stage times for stem-only bands and fullsci; the 160 by 160 blocks are slower at boot and faster at level 5.">
</picture>

**Detector stages.** Compared with the six-row stem (d10b6), fullsci keeps
more of the backbone in L2 and uses sparse channel operations in the bands.
Its 160 × 160 blocks take 5.73 versus 4.99 ms at boot, but 1.84 versus
2.22 ms at level 5. These are program 1 sections; program 2 and CPU glue
are outside the profile.

Sources: [stages.csv](stages.csv), [coefficients.csv](coefficients.csv).
Stage bars sum median per-task device intervals grouped by stage; they can
differ slightly from a median measured over whole jobs. The v3 and v8
profiles use 2 and 15 samples per task, respectively; the detector profiles
use 12 complete jobs per configuration and level. The coefficient figure
instead uses whole-program device timings.

## Work emitted by the compiler

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="recognizer-work-dark.svg">
  <img src="recognizer-work.svg" alt="Recognizer ANE work falls from 2,339 tasks and 40.52 GMAC to 164 tasks and 8.71 dense-equivalent GMAC.">
</picture>

**Recognizer.** The padded baseline ran the projection on the ANE; the
subsequent versions run it on the CPU. Strip tiling and real channel counts
reduce work, and streaming reduces the task count to 164. Later L2 and
coefficient changes improve timing with unchanged task dimensions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="detector-work-dark.svg">
  <img src="detector-work.svg" alt="Detector work summed over both ANE programs: fullsci uses more tasks and nominal MACs than d10b7p.">
</picture>

**Detector.** Packing the output heads cuts program 2 from 27 tasks to 21.
Splitting the stem into seven-row bands raises the combined count to 293;
banding more blocks in fullsci raises it to 898. Smaller intermediate memory
transfers can make more tasks worthwhile, as the level-5 timings show.

Source: [work.csv](work.csv). Counts are per inference across emitted ANE
tasks (both programs for the detector), excluding CPU operations. Both
performance levels use the same program, so one count covers both. GMAC
means billions of multiply-accumulates, one multiply plus one add per MAC.
The physical task geometry includes padded channels, lowered operations,
and repeated band work. For sparse encodings it is a dense-equivalent count:
the measurements did not count individual multiply-accumulates skipped by
the hardware. It should not be used to infer sparse hardware throughput.

## Rebuild and check

For the extended presets [comparison.csv](comparison.csv) contains separate
same-board series: [antelopev2](antelopev2-comparison.svg) on J314c,
[face presets on J314s](j314s-comparison.svg) at boot level, and [mixed
CLIP](clip-comparison.svg) on J274. A separate [M1 Pro visual comparison](j314s-clip-comparison.svg)
shows warm HTTP predictions for ANE and Vulkan. Those two runs
each alternated the same two public images for 24 calls. A later ANE-only
recheck measured 2.852 s median and 9.28 J/image. CLIP energy is expressed in millijoules
here (8,280 mJ = 8.28 J). None of these series supplies a level-5 comparison.

The [paired antelopev2 comparison on J314s](j314s-antelopev2-comparison.svg)
shows three rotated rounds with the same fixtures for CPU, ANE and Vulkan.
The J314s CLIP CPU point is labeled **model only**: a separate block of
20 FP32 model calls without HTTP.

The renderer reads only the six CSVs above. It emits light and dark SVGs
with a fixed SVG ID salt and no timestamp. From this directory, first fetch
the pinned [dependencies](requirements.txt) if you don't already have the
Linux/arm64 Python 3.12 wheels:

```sh
WHEELS="$(mktemp -d)"
podman run --rm --platform linux/arm64 --userns=keep-id \
  -v "$PWD:/charts:ro,z" -v "$WHEELS:/wheels:z" -w /charts \
  docker.io/library/python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b \
  python -m pip download --only-binary=:all: -r requirements.txt -d /wheels
```

With the image cached and `WHEELS` set to the wheel directory, the chart
build runs offline:

```sh
podman run --rm --pull=never --platform linux/arm64 --network=none \
  --memory=768m --memory-swap=768m --userns=keep-id \
  -v "$PWD:/charts:z" -v "$WHEELS:/wheels:ro,z" -w /charts \
  -e MPLCONFIGDIR=/tmp/mpl -e OPENBLAS_NUM_THREADS=1 \
  docker.io/library/python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b \
  sh -ec 'python -m pip install --disable-pip-version-check --no-cache-dir \
            --no-index --find-links=/wheels --only-binary=:all: \
            --target=/tmp/deps -r requirements.txt
          export PYTHONPATH=/tmp/deps
          python -B render.py
          python -B render.py --check'
```

`python -B render.py --check` renders each figure in memory and compares it
byte for byte with its SVG. Run it alone in the same environment to verify
existing figures without overwriting them.
