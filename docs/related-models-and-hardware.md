# Which results transfer to other models and chips?

Only the two fixed-shape `buffalo_l` face programs are qualified here,
on Linux on the M1 Max (T6001, J314c), at boot and at level 5. They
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
| M1 Pro, M1 Ultra, other boards and macOS | Board, driver, power and host execution boundaries differ. Core ML on macOS supplies reference timings. | No qualification for these compiler presets. |
| `antelopev2` | Its face pair is SCRFD-10G and the deeper `glintr100` recognizer. Similarities to `buffalo_l` do not establish output range, numerical agreement or energy. | Neither model is qualified in this release. |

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

The visual experiment is `ViT-H-14-378-quickgelu__dfn5b`, batch one.
It offloads the learned linear maps, with 130 submissions per image;
attention, normalization and other operations are host work. These
results are for the visual embedding only, not the text encoder, a
search service or a deployed M1 Pro backend.

| M1 (J274), boot level | Host p50, s/image | Gross J/image | Above-idle J/image |
|---|---:|---:|---:|
| Optimized H13 hybrid | 1.169 | 17.744 | 11.812 |
| Vulkan | 1.855 | 29.365 | 20.287 |
| ONNX Runtime CPU | 3.240 | 94.732 | 77.228 |

These were three rotated rounds, 60 timed embeddings per backend, **two
distinct public images**, four performance cores, same boot and output
boundary. All 260 stage comparisons passed for those inputs. Shorter
packing, bounds checking and per-submit checks helped the host side;
the driver interval remained about 0.212 s/image. The earlier hybrid
took 4.573 s and 23.294 J above idle, losing to Vulkan. Its 30-minute,
398-embedding soak applies to that earlier implementation. The optimized
timed path still used ONNX Runtime attention and has no equivalent soak.

The newer candidate uses mixed-precision NEON attention and fuses the
QuickGELU layout conversion. In a projection-free CPU comparison on two
inputs, attention fell from about 401 to 202 ms and QuickGELU from 124
to 63 ms. These are **operator measurements**, not new end-to-end
device timings. A tighter conservative magnitude bound admitted
previously rejected activations without changing the learned programs
or raising the numerical cap.

For the **200-image gallery**, CPU replay of the actual packed weights
produced 200 embeddings and passed all 26,000 stage magnitude checks.
198/200 met the final cosine threshold of 0.995 against *both* CPU and
Vulkan. Images 064 and 113 missed Vulkan (0.99221 and 0.99497) but
agreed with CPU above 0.9999; on 064 the reference backends themselves
disagreed. Against Vulkan, 13 of 15 queries had the same first result
and 140 of 150 top-ten entries overlapped. All 200 vectors, including
the misses, were retained for those rankings. A stage bound certifies
numerical range, not agreement with an independent embedding. Neither a
stored fallback vector nor a replay vector counts as hardware output.
There is no 200-image device gallery, level-5 result or M1 Pro energy
qualification for this candidate.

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
