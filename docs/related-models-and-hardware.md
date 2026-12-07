# Which results transfer to other models and chips?

The fixed-shape `buffalo_l` and `antelopev2` face models
use batch-one planar tensors, FP16 weights and activations, and a
restricted set of ONNX graph patterns. Native spatial kernels include
1×1 and 3×3 convolutions at stride one and two. The recognizer finishes
its projection on the CPU; the detector uses host gathers between two
programs and computes the packed classification heads' sigmoid on the
CPU. A matching operator name in another graph is not a model gate.

| Target | Evidence | Release status |
|---|---|---|
| M1 Max, `buffalo_l` | Both models checked against references and repeated on device; preset-specific soaks are listed in [performance and energy](performance-and-energy.md). | Qualified for the listed board, driver and presets. |
| Base M1 (T8103, J274) | An earlier 195-task face recognizer passed both public inputs (four checks, cosine 0.99986, relative L2 0.017); 869 calls matched in a five-minute soak. | Limited recognizer result; neither current default nor the detector was qualified by this test. |
| M1 Pro (T6000, J314s), faces | Six exact arithmetic jobs, alternating `v10s`, `d10b7p`, `fullsci` calls and five glintr100 embeddings on device. | Boot-level transfer with the original tiling and coefficients. The `antelopev2` pair serves an always-on photo server with CPU fallback. |
| M1 Pro (T6000, J314s), mixed CLIP visual | Two alternating public images, 130 jobs/image, minimum FP32 CPU cosine 0.99999042. ANE used 8.75 versus 14.63 incremental system J/image; warm HTTP medians were 2.949 versus 0.881 s. | Qualified and deployed alongside faces for background indexing, with memory admission and Vulkan fallback. The [release recheck](visual.md#m1-pro-production-qualification) measured 9.28 J/image. |
| M1 Max, `antelopev2` | The SCRFD ONNX is identical to `buffalo_l`. glintr100 passed a five-input silicon gate (minimum cosine 0.999487, maximum relative L2 0.03245) and 99,561 calls in a 30-minute alternating soak. | `fullsci` and `glintr100` at boot level. One detector plus one recognizer call costs an estimated 87.6 mJ above idle. |
| M1 Ultra, other boards and macOS | Board, driver, power and host execution boundaries differ. Core ML on macOS supplies reference timings. | No qualification for these compiler presets. |

## Parakeet and the wake verifier

A native Parakeet stem, a fixed 39-frame Conformer block and a small
trained wake verifier each supplied useful numerical tests. They answer
different questions. The standalone block used host scheduling and
was a correctness result. The verifier eventually ran as a single
linked program, yet CPU latency was 0.150 ms versus 0.934 ms on H13 at
the same tensor boundary. Passing a graph check did not justify moving
the verifier off CPU.

The fuller Parakeet TDT v3 experiment used a 401-frame, 24-block hybrid
encoder. The stem and learned projections ran on H13; normalization,
attention arithmetic, other nonlinear operations and decoding still
needed the host. With weights and programs resident, warm median time
from input through decoding was **278 ms hybrid versus 78 ms** for the
Q8 CPU implementation. Above-idle system energy was **4.206 versus
3.687 J per clip**; gross was 6.540 versus 4.362 J. The small set of
three alternating clips produced agreeing token sequences. That is not
a word-error-rate study. CPU remains the better backend on this evidence.

Weight traffic imposes a substantial floor: each clip requested about
1.17 GB of coefficients over 194 jobs. Even at 25–30 GB/s that alone
represents 39–47 ms of transfers, before allowing for overlap. The
descriptor spans also accounted for about 0.68 GB of activations, with
some inputs counted repeatedly. Feed-forward contractions took longer
than expansions with the same coefficient bytes and MAC count but
larger activation spans. Calling the encoder **solely** weight-bandwidth
bound would go beyond the measurements. The roughly 94 ms of device
time alone exceeded the entire CPU call; faster host packing did not
reverse the result. A proposed palette reduced replay token agreement
from 12/12 to 11/12 on a small comparison, so byte savings alone did
not justify it.

There is no qualified level-5 full encoder or long-duration voice
soak. In particular, earlier component passes that relied on repeated
identical inputs are provisional because of [stale L2](h13-validation.md).

## CLIP visual encoder: hardware timing and gallery accuracy are separate

The visual encoder is `ViT-H-14-378-quickgelu__dfn5b`, batch one.
It offloads the learned linear maps, with 130 submissions per image;
attention, normalization and other operations are host work. These
results are for the visual embedding only, not the text encoder, a
search service or whole-server power.

| M1 (J274), boot level | Host p50, s/image | Gross J/image | Above-idle J/image |
|---|---:|---:|---:|
| H13 projections + mixed NEON | 0.871 | 12.73 | 8.28 |
| Vulkan | 1.854 | 29.53 | 20.33 |
| ONNX Runtime CPU | 3.242 | 95.20 | 77.47 |

These were three rotated rounds, 60 timed embeddings per backend, **two
distinct public images**, four performance cores, same boot and output
boundary. The measured 59.3% saving relative to Vulkan is the difference
in whole-system energy **above idle**. Relative to an earlier ONNX Runtime
attention implementation, the driver interval stayed near 0.212 s/image;
mixed NEON attention and fused QuickGELU reduced the host work. The long
soak of the earlier implementation does not transfer to this worker.

Separately, **200 distinct public images ran on silicon**: 26,000 jobs,
385,800 tasks, no range refusals. Fourteen images needed the tighter
sum-of-squares bound. All 200 raw image vectors passed cosine 0.995
against FP32 CPU (minimum 0.999915). Against the pinned Vulkan baseline,
198/200 passed: images 064 and 113 reached 0.992127 and 0.994890.
Against CPU all 15 text queries kept their first result and all 150 top-ten
members; against Vulkan those counts were 13/15 and 141/150. These
rankings use the actual device vectors, including the two Vulkan misses.
An online range check cannot detect disagreement between two otherwise
valid vectors. The two-image timing trial and the 200-image gallery answer
different questions; neither measures M1 Pro energy.

## H14 (M2): experimental findings only

H14 has a different program format. An independently generated two-task
256×256 matrix-vector product was bit-exact on alternating inputs.
Elementwise add, subtract, multiply, minimum and maximum also worked
at two channel counts. Dense-row and planar output arrangements differ;
a dense input with planar output passed a two-input check.

The planar **load** stage of a separate load/compute pair could time
out. A single streaming task avoided that stage for two planar 1×1
convolution shapes; both were bit-exact on two inputs. That narrow
success does not establish a general planar load operation, a complete
compiler, or a runnable face model.

A distinct timeout occurred during **program loading**, before any task
in the new program executed. Even a known-good program could fail to
load after a previous job returned correct values. The evidence points
to event state left by the preceding job; the exact cause is unproven.
Counting this as a failed convolution, or attributing it to a field
in the program that never ran, would give a misleading hardware rule.

The often-quoted **31-word run limit** was a conservative writer
convention. An unsplit 37-word run passed on alternating inputs; the
format check is 64 words. Likewise, earlier claims about reorderings or
unnecessary fields were withdrawn or remain provisional when the test
had followed an identical input. Stale L2 could preserve exactly the
answer expected from the previous job. These H14 observations neither
expand the H13 validator nor constitute a supported H14 backend.
