# What the H13 validator refuses

These rules describe the generated H13 face programs on the M1 Max.
They catch both jobs that stop making progress and jobs that *finish
with wrong values*. They are not a verifier for arbitrary device code.
The hardware results used a driver with a one-second completion deadline.
A deadline bounds the wait; a stalled engine can still require a system
restart. An error invalidates the run, including its timing.

| What can go wrong | Admission rule for generated programs | Where it is checked |
|---|---|---|
| A lone task does not start; completion is never observed | Task indices must match their chain positions. The first task has no predecessor; only the last is terminal. A lone task satisfies both rules. | `check_task_chain` |
| An event backlog is mistaken for an I/O failure, or the driver cannot see the end of the job | Emit only a terminal completion on both lines. In particular, reject nonterminal events in normal chains longer than 64 tasks. | Linker and `check_task_chain` |
| Stream mode stalls outside its spatial envelope | Require 512 outputs, 32 lanes in every segment, output at most 7×7, one tile and one strip for a production stream task. Ordinary mode cannot represent a 32-lane segment simply by widening its geometry. | `check_task_fields` |
| Lane count overflows its field or disagrees with the coefficient packing | Check the encoded lane exponent against the ceiling of the base-two logarithm of the widest segment. The stream selector and the wide lane count must agree. | `check_task_fields` |
| Some output channels at stride two are wrong; odd lane counts can stall | Require complete groups of 16 outputs and an even number of lanes per segment at stride two. | `check_task_fields` |
| Coefficient staging exceeds the measured range | Ordinary segments are at most 64 KiB; at stride two also bound the **expanded** kernel per non-stream segment. Compressed file length alone does not establish that it fits. Require the coefficient DMA stage and a nonzero kernel depth. | `check_task_fields` |
| A later job reads the wrong coefficients | Accept the supported 8-bit palette format only. Its segment length must equal the aligned table, biases and indices, with no trailing slack. Comparing just the first result misses persistent stream desynchronization. | `check_task_fields` |
| A grouped convolution, a four-bit palette, or an unsupported nonlinearity fails to complete or gives an unverified result | Keep one dense group and the measured palette width. Reject neural-engine nonlinear modes 2 and 3; use only the admitted activation path. A refusal does not establish semantics for an untested mode. | `check_task_fields` |
| A sparse channel task stalls (three lanes per segment observed) | At stride one admit only the measured 1×1 sparse form, complete output groups, even lane counts and an exactly padded mask/value body. Do not combine it with stream or palette mode. | `check_task_fields` |
| Stride-two strips cross a tile boundary incorrectly | Keep strip settings within the measured range; on multi-tile stride-two outputs a strip must fit within a tile. | `stride_two_strip_ok`, `check_task_fields` |
| Narrow stride-two outputs contain incorrect columns | For inputs at most 32 columns wide, use one tile or the measured doubled source staging. Strip height and read ordering alone are insufficient. | `narrow_stride_two_ok`, `check_task_fields` |
| An adjacent L2 consumer can overtake its writer | Require the immediate producer dependency (`Dependent 1`) for **every** such read, even when no other tensor reuses that range. L2 users must have admitted strides and a tile covering their output height. | `check_l2_fields` |
| Two tensors reuse bytes too early, or transfer staging overlaps a live tensor | Keep at least two task positions between the old last read and new first write (one intervening task). Exclude overlapping staging for the lifetime plus two tasks on each side. Keep region ends within the measured limit, about 1.81 MiB. | L2 allocator, `check_l2_fields`, `check_l2_window` |
| An external or scratch read sees unwritten rows; a scratch write overtakes a read | Check interval coverage per plane, reject overlapping reads/writes in the same task, and require an ordered path for scratch read-after-write and write-after-read hazards. The latter ordering is conservative. | Linker interval checks, `check_read_order` |
| A planar-only task's second source or external write has no admitted route | Require the measured second-source staging and result-buffer mode for those cases. The face lowering does not emit planar-only tasks or fused planar convolutions. | Planar checks in `check_task_fields` |

## Why a bit-exact repeat is not enough

L2 can retain data from the preceding job. Suppose input A produces the
right result once. A broken program can then skip a write or read before
its writer completes. If the next input is A again, the old bytes can
give exactly the expected answer. Comparing the last of ten such calls
does not even prove that the last call used its own input. This trap
invalidated apparent passes on H14 and the apparent need for a dependency
only on *reused* H13 ranges.

**Every hardware gate and probe needs at least two genuinely different
inputs with distinguishable reference outputs.** Alternate them across
jobs (for example A, B, A, B) and check *each* job against the reference
for its own input. If adjacent runs use the same input, a verified L2
scrub must separate them; scrubbing does not replace the two-input gate.
A fresh userspace process is not evidence that device memory was cleared.

For a model, check both inputs against an independent numerical reference
before keeping their respective hardware outputs as repeatability
references. A soak then checks every call against the matching gated
output. Record successful completions, numerical failures, timeouts and
memory faults separately. A byte-identical soak on two inputs measures
repeatability on those inputs, not accuracy on a larger population.
