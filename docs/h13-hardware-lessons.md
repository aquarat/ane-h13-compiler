# How the H13 face programs got smaller and faster

The two qualified models are the fixed-shape, batch-one `buffalo_l` detector
(`det_10g`) and recognizer (`w600k_r50`) on Linux on the M1 Max (T6001,
J314c). The compiler emits native task programs; neither compilation nor
inference requires Core ML. Some format semantics were verified against
Apple's compiler output. The conclusions below come from timings and
numerical checks of independently generated programs. They describe a
tested subset, not an instruction-set specification.

## A completion error that wasn't a convolution error

An early recognizer had 2,339 tasks. It posted 2,339 notifications on each
of the task manager's two event lines, although the driver needed only the
last completion. The lines have different depths on T6001: 64 and 2,048.
The driver treated a count greater than 64 on *either* line as an I/O
error (`EIO`). Faster execution made the error more frequent because more
notifications arrived between polls. It did not change the convolution.

The driver fix accounts for each line separately. The compiler fix is to
ask for one terminal notification on each line for the whole job. The
embeddings and device time stayed the same; the revised recognizer ran
42,430 times in an hour. Another apparent device failure was a linker error:
the only task in a one-task chain had been marked as following another
task. It must be marked last without claiming a predecessor. A test later
in a sequence had missed this; the chain check now applies even to the
smallest program.

## Count the work in the emitted program

The early fixed-width recognizer issued about 40.5 billion dense
multiply-accumulates (MACs) for about 5.8 billion nonzero-weight MACs.
Padding with zeros cost time on the dense path. More than a thousand
tasks went into a final projection that has just 12.8 million useful
MACs. Batch-normalization folding, native 1×1 kernels, actual channel
counts instead of uniform 128-channel blocks, and a host NEON final
projection brought the recognizer from 2,339 to 186 tasks. Its device
time fell from roughly 85 to 17 ms at the boot performance level.

Data movement mattered even then. With identical arithmetic, the
real-channel recognizer took about 630 ms without the coefficient and
input DMA cache hints, and 17 ms with them. That comparison explains why
the hints belong in the linked program. It does not measure a cache hit
rate. Where channels must still be split, the widest coefficient segment
can determine the time: removing a few output lanes may save no time at all.

## Strips and stream mode

A tile is the part of the output staged at once; a strip is the group of
rows the engine computes together inside it. A one-row tile can pay for a
whole strip. Matching strip height to the tile and spatial width improved
the early large convolutions without changing the weights. A native wide
detector stem could then replace the rearrangement into smaller spatial
phases.

At the opposite end of the network, stream mode lets a small spatial
surface use wide coefficient segments. The recognizer uses it only for
512 outputs, 32 lanes per segment, on surfaces no larger than 7×7 that
fit one tile and one strip. Its benefit was modest in the linked model:
ordinary tasks can overlap the next coefficient fetch with current
computation. Isolated layer speedups did not add up to the model speedup.

## Keep an activation on chip only for as long as it is needed

L2 is the engine's local memory. A producer can leave an intermediate
there and a consumer can read it without a round trip through main
memory. Saving space safely takes more than assigning a different
address to each tensor. The linker tracks the rows and channels actually
written, their last reader, ordering between neighboring tasks, and the
local staging still used by nearby transfers. Only then can it reuse the
same bytes. A consumer immediately following its writer needs the
dependency even when its tensor has a unique allocation.

Reuse first helped the recognizer's 14×14 and 7×7 stages. Accounting for
the staging window and admitting stride-two L2 users increased the number
of resident regions from 38 to 42. In a paired comparison the benefit
was larger at level 5 (5.40 to 4.80 ms) than at the boot level (10.58 to
10.38 ms). See the [validator table](h13-validation.md) for the distinct
reuse and staging distances.

## Compress the coefficients that actually cost time

An 8-bit palette stores a table of FP16 values, the lane biases, then one
index per weight in dense order. A segment has to be **exactly** the
aligned size of that block. Alignment padding belongs to the block;
unused capacity after the padded block does not. A first result could
look correct despite excess capacity; later tasks, even in another job,
could consume the wrong coefficients. Exact sizing is a correctness rule,
independent of the quality of the quantization.

Some channel operations fit a palette without loss. Clustering the weights
of the recognizer's late learned convolutions saved bandwidth but changed
its embedding: relative L2 error against ONNX Runtime reached 0.034
within the 0.05 acceptance limit. The dense fallback matters when that
tradeoff is unsuitable.

For diagonal channel operations most coefficients are exactly zero. A
presence mask plus the FP16 values that are present preserves those
operations without quantization. Replacing palettes on 61 such tasks
reduced device time from 9.80 to 8.99 ms at boot and from 3.73 to 3.55 ms
at level 5, with identical embeddings to the palettized predecessor. This
is the recognizer default, `v10s`. It does not imply the sparse format
works on arbitrary convolutions or makes arbitrary dense weights faster.

## Trade a little extra arithmetic for less detector traffic

The detector's large early feature maps do not fit whole in local memory.
A horizontal band keeps the parent tensor's plane stride, uses a row
offset, and distinguishes a real image boundary from an internal band
edge. The neighboring input rows needed by a convolution (the halo) must
be recomputed or carried forward. Treating every band edge as zero padding
would change the answer.

In `d10b6` the stem and pool became 27 short chains. Intermediate bands
stayed in L2 and the result matched the unbanded program byte for byte.
Program 1 went from 52 to 312 tasks, yet at level 5 the stem and pool
together fell from 3.35 to 1.13 ms. At boot they rose from 4.36 to
4.74 ms: the extra arithmetic and short tasks mattered more there. The
strip-height rule alone did not explain all stride-two errors either.
Narrow inputs needed enough **source staging** between tiles; a job could
finish normally and still return incorrect columns.

The current default, `d10b7p`, uses seven-row stem bands and searches for
L2 placements under the same lifetime rules. It leaves the second program
unchanged. `fullsci` extends bands into the residual blocks, compresses
channel operations, carries halo rows and copies chain inputs into L2.
Its purpose is lower marginal energy on an always-on machine at boot,
not a universal speedup. See [timing and energy](performance-and-energy.md)
for the choice between the two.

The face programs do not use planar-engine fusion. Separate two-source
arithmetic (add, multiply, minimum and maximum), scaling, ReLU and
absolute value have been observed in planar-only work. That does not
establish a generator for those tasks or a way to fuse them into a
convolution. Native sigmoid and tanh are also outside the qualified
operator set.
