# Face inference: latency, energy and measurement boundaries

On the M1 Max, choose `d10b7p` for the detector by default. For
background inference on an already-powered server at its boot performance
level, `fullsci` trades about 3 ms of host latency for lower energy above
idle. The choice is explicit; the compiler does not inspect the clock
level and switch programs. The recognizer default is `v10s` at both levels.

## Warm inference on T6001

Device time covers execution reported by the driver. For the detector
the device column covers **program 1 only**; program 2 adds about 2.6 ms
at boot or 1 ms at level 5. The host median includes both programs,
input packing, feature-pyramid gathers and head unpacking. For the
recognizer it includes the host projection. Neither is an image-file
or application-request latency. Energy covers the system for the whole
inference, including CPU work. Boot and level 5 are distinct measured
settings, not portable clock frequencies.

| Model and setting | Device ms (detector: P1) | Host p50 ms | Gross mJ/call | Above-idle mJ/call |
|---|---:|---:|---:|---:|
| Recognizer `v10s`, boot | 8.99 | 10.72 | 122.2 | 27.2 |
| Recognizer `v10s`, level 5 | 3.55 | 4.89 | 73.5 | 32.9 |
| Detector `d10b7p`, boot | 16.07 | 23.13 | 186.0 | 63.2 |
| Detector `d10b7p`, level 5 | 6.10 | 9.78 | 132.0–132.8 | 70.0–70.6 |
| Detector `fullsci`, boot | 17.49 | 25.6–27.1 | 186.8–187.7 | 46.4–50.7 |
| Detector `fullsci`, level 5 | 5.46 | 8.45 | 132.3 | 78.7 |

For a server that would otherwise idle, above-idle energy is the marginal
cost of a call. The block-banded `fullsci` preset saved about **21–25%**
on this measure in paired boot-level comparisons. Gross energy barely
changed because the longer call includes more of the power the machine
draws anyway. An always-on application such as Immich can explicitly
select `KIT_ALWAYS_ON_BOOT` on qualified hardware. At level 5 `fullsci`
finishes sooner but uses *more* energy above idle than `d10b7p`, and it
has no level-5 soak.

### What was compared

| Reference on the same M1 Max | Recognizer host ms / above-idle mJ | Detector host ms / above-idle mJ |
|---|---:|---:|
| ONNX Runtime CPU, Linux | 31.85 / 1,143 | 51.74 / 2,154 |
| Vulkan, Linux | 25.10 / 542 | 53.99 / 1,082 |
| Core ML, macOS | 2.79 / ~41 | 5.5–7.8 / ~45–47 |

The Linux CPU and Vulkan baselines use the same public model inputs and
lag-corrected system-power method. The macOS results are a separate
same-laptop comparison with a different system idle level; its energy
figures are approximate. Compare **host to host**: the level-5 default
detector takes about 1.3–1.8× the Core ML time. Comparing the recognizer's
3.55 ms device interval directly to Core ML's 2.79 ms host interval
would omit the Linux host projection.

Both H13 defaults passed reference checks on two distinct public inputs
at both levels. The recognizer embeddings had relative L2 error
0.0333–0.0339 and cosine similarity above 0.9994 against ONNX Runtime;
the default detector's worst relative L2 was 0.0053 with unchanged
detection geometry. The counts below are repeatability checks, not counts
of independent test images:

| Preset | 30-minute soak at boot | 30-minute soak at level 5 |
|---|---:|---:|
| `v10s` recognizer | 154,956 | — |
| `d10b7p` detector | 69,263 | 163,335 |
| `fullsci` detector | 64,661 | — |

Each reported soak matched the gated outputs byte for byte. The largest
recognizer soak, 310,750 calls at level 5, was on the palettized
`v9cw14` predecessor. It is not a `v10s` soak.

## Paired antelopev2 inference on M1 Pro

Three rounds on J314s rotated ORT CPU, ANE and FP32 Vulkan through the
same two public inputs per model. All paths returned host FP32 outputs.
ANE latency included the resident worker's local socket, tensor transfer
and validation. The CPU baseline used four intra-op threads and one
inter-op thread with the arena disabled. Its installed glintr100 ONNX
export differs bytewise from the M1 Max export but passed the same FP32
reference checks. Timings exclude decode, alignment, NMS, HTTP and startup.

For one photo with one face, the measured calls sum to approximately
**0.264 J on ANE, 2.175 J on Vulkan and 4.531 J on CPU** above idle.
Count detection once per photo and recognition once per face. These are
inference costs, not whole-indexing measurements. The earlier J314s
`fullsci` qualification (23.74 ms, 47.5 mJ) was a separate run;
the [comparison table](../README.md#performance-at-a-glance) uses the
matched three-backend run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/j314s-antelopev2-comparison-dark.svg">
  <img width="710" src="../charts/j314s-antelopev2-comparison.svg" alt="On M1 Pro the ANE had lower median latency and above-idle energy than both CPU and Vulkan for SCRFD and glintr100.">
</picture>

## Measuring joules per inference

The SMC reports **whole-system power**, not the ANE rail. On the test
machine the value refreshed about once a second. A load step appeared
late and its response was spread out: the effective lag was about two
seconds. Reading the sensor at 10 Hz helps locate edges but does not
give ten independent power readings per second. An older estimator cut
off the response at the workload boundary *and* counted part of it as
post-run idle. On eight-second blocks it often measured only about half
the excess energy.

The lag-robust estimator (v2) works on blocks of completed calls:

1. Keep the backend resident. Alternate distinct, reference-checked
   inputs. Record monotonic start and end times for complete fixture
   cycles. A typical block has 8 s of idle before it, at least 16 s of
   active calls and 12 s of idle after it. Rotate backend order over
   three rounds to reduce thermal and background-load bias.
2. Let `a` and `b` be the active boundaries and `T = b − a`. Estimate
   idle power `P₀` as the mean of the pre- and late post-block means.
   The pre window runs from the later of sampling start + 3.5 s and
   `a − 4.5 s` through `a + 0.5 s` (before the sensor sees the load).
   The post window starts at `b + 4 s` and lasts up to 6 s; at least
   1.5 s is needed. Exclude model loading and correctness warm-ups.
3. Integrate power by the trapezoid rule from `a` to `b + 4 s`. **Excess
   joules** are that integral minus `P₀ × (T + 4 s)`. **Gross active
   joules** are excess joules plus `P₀ × T`. The tail recovers delayed
   work; its idle energy is not charged to the call.
4. Sum block joules and divide by the total number of completed calls.
   Report per-round variation, gross and above-idle results, clock
   setting and both idle means. A useful drift estimate is half the
   idle-mean difference in absolute value times `T + 4 s`. Inspect tail
   length sensitivity; an unsettled baseline or missing power sample
   cannot be repaired by reporting more decimals.

On a controlled CPU load, v2 energy per second was within about 1% of
the long-block slope for blocks of at least eight seconds. Four seconds
of tail was sufficient on this sensor, not a constant of the ANE. At
the detector's much lower excess power, differences of a few mJ per call
can be comparable to round-to-round variation.

## Profiling without changing the inference being timed

The profiling method is documented here; the release does not require
an event-logging driver or a profiling toolchain. Map emitted tasks back
to their originating model operations and verify that the inventory
describes the same generated program as the timing run. Count dense
executed MACs, nonzero MACs, requested coefficient bytes and activation
spans separately. A shared coefficient block reduces file size; every
task that requests it still counts toward requested bytes. Neither
requested bytes nor declared spans are cache-miss or DRAM counters.

Historical per-task profiles used task-manager timestamps on a 24 MHz
counter. Adjacent tasks overlap: adding individual start-to-finish
intervals double-counts time. Use successive completion differences for
attribution and reconcile their total with the job interval. For a
layer comparison, hold shape, coefficients, activation, bias, stride
and rounding boundary constant across backends; label a sliced or
modified layer as such. Isolated layer timings do not include the
prefetch overlap available within a linked program.

At boot the detector's large convolutions ran at about 1.2 trillion
MACs/s with either DRAM or L2 input. At level 5, L2-resident convolutions
reached about 6 trillion MACs/s versus 3.2–3.6 from DRAM. This explains
why a band schedule can improve latency at one level and only save
energy at another. CPU time overlaps the device too: in a separate
500-call boot-level detector measurement, 23.5 ms wall time included
10.8 ms CPU time, about 5.3 ms of it spent polling for completion.

Finally, a fixed performance level and a policy that raises it while
the queue is busy are different experiments. On earlier face programs
the busy policy matched fixed level 5 for continuous work, but used
about 24% more above idle than boot. Raising or releasing the level
cost about 6 ms, and holding level 5 across an idle gap added about
0.6 W. Isolated calls could get slower. Report the duty cycle as well
as the level; none of these measurements imply automatic preset selection.
