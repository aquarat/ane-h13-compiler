# Build the compiler and Linux runtime

The Python compiler and CPU tests need no ANE, Core ML, driver or libane.
The tested Python dependencies are pinned in `requirements.txt`. Native
libraries target AArch64 Linux and use the H13 ABI of libane. The supplied
Containerfile includes GCC, make and the libdrm development headers.

## Model and offline tests

From the repository root:

```sh
podman build -t localhost/h13-tools -f Containerfile .
podman run --rm --network=none -v "$PWD:/src:ro,z" \
  -w /src/h13lab localhost/h13-tools python -m unittest discover
```

For model-dependent tests, mount a local copy of
[`immich-app/buffalo_l` at revision `d097159`](https://huggingface.co/immich-app/buffalo_l/tree/d09715916a0778919a770c343533641e250b8699)
with `recognition/model.onnx` and `detection/model.onnx` below its root.
The [original model terms](https://github.com/deepinsight/insightface#license)
apply. Set `MODELS` to the absolute path of that root.

```sh
podman run --rm --network=none -v "$PWD:/src:ro,z" -v "$MODELS:/models:ro,z" \
  -w /src/h13lab -e BUFFALO_L_DIR=/models -e DETECTOR_ONNX=/models/detection/model.onnx \
  localhost/h13-tools python -m unittest discover
```

To generate the two default packages without access to hardware:

```sh
mkdir -p out
podman run --rm --network=none --userns=keep-id -v "$PWD:/src:ro,z" \
  -v "$MODELS:/models:ro,z" -v "$PWD/out:/out:z" localhost/h13-tools \
  python scripts/build-face.py v10s /models/recognition/model.onnx /out/v10s
podman run --rm --network=none --userns=keep-id -v "$PWD:/src:ro,z" \
  -v "$MODELS:/models:ro,z" -v "$PWD/out:/out:z" localhost/h13-tools \
  python scripts/build-face.py d10b7p /models/detection/model.onnx /out/d10b7p
```

Each package has a layout and one or two device programs. The recognizer
also stores the host projection weights. The command checks the entire
SHA-256 digest of the input ONNX and each resulting device program before
publishing the output directory. Pick `fullsci` explicitly for the
always-on boot-level detector; `d10b6` and `d7` remain selectable. The
recognizer alternatives are `v9cw14`, `v9cw`, `v8` and `v7r`.

For `antelopev2`, download `recognition/model.onnx` and
`detection/model.onnx` from [the pinned InsightFace export](https://huggingface.co/immich-app/antelopev2/tree/51ca7e153bccebdbae224779e23c9c243e2fec85).
With that directory mounted at `/models`, use
`glintr100 /models/recognition/model.onnx /out/glintr100` and
`scrfd /models/detection/model.onnx /out/scrfd` as the builder arguments.
`scrfd` and `fullsci` produce identical files. The `face_gate.py` model
argument is `glintr100` for the recognizer and `detection` for SCRFD.
Set `GLINTR100_ONNX` to the recognizer ONNX path to enable its rebuild test.

## Build libane and the runtime libraries

Use a fresh source directory outside this repository. The patch gives two
H13 programs separate buffer objects on the same exclusive DRM file; the
second handle owns its duplicate file descriptor and can be destroyed
independently. Unmodified libane lacks `ane_h13_init_shared`. Keep libane's
MIT notice when redistributing a linked worker.

```sh
git clone https://github.com/aurora-silicon/omarchy-ane.git ../omarchy-ane
git -C ../omarchy-ane switch --detach 1adf2ee392ef7d3d64a24743d293dbc1670f0e8b
git -C ../omarchy-ane apply --check "$PWD/patches/libane-h13-shared.patch"
git -C ../omarchy-ane apply "$PWD/patches/libane-h13-shared.patch"
mkdir -p out
podman run --rm --network=none --userns=keep-id \
  -v "$PWD/../omarchy-ane:/libane-src:z" localhost/h13-tools \
  make -C /libane-src/libane libane
podman run --rm --network=none --userns=keep-id -v "$PWD:/src:ro,z" \
  -v "$PWD/../omarchy-ane:/libane-src:ro,z" -v "$PWD/out:/out:z" \
  localhost/h13-tools sh h13lab/build.sh /libane-src/libane /out/native
```

This produces `out/native/libface.so` (device execution) and
`out/native/libproj.so` (host projection). On the qualified hardware,
follow the [resident inference example and alternating-input gate](../h13lab/README.md).

## Device setup: J314c, M1 Max

Use a recoverable, one-time test boot with a known-good default entry, a
watchdog and a timed return. The face benchmarks used a 16 KiB-page
J314c Linux 7.3.4 test kernel with the dedicated ANE DART driver and
task-timing instrumentation. For installation, the merged driver package is
[`apple-ane` 0.5.14.6](https://github.com/aquarat/apple-silicon-kernel-plus/tree/77c20d9d96ac9d705da65cb6132a7271222fd56d/packages/apple-ane).
Follow that package's matching kernel-devel and DKMS instructions. Patches
0070–0073 supply the engine and its scoped IOMMU support; 0074 adds the
resources for the optional level-5 policy. The *live* device tree passed
by the boot loader must match: installing a kernel DTB on disk does not
select it. The [M1 Max driver guide](https://github.com/aquarat/apple-silicon-kernel-plus/blob/77c20d9d96ac9d705da65cb6132a7271222fd56d/docs/apple-ane.md)
lists the compatible strings, admission checks and module arguments.
The packaged 7.3.7 `plus2` stack passed arithmetic and soak tests. Face
programs were separately checked on `plus1`; the current face-preset
timings in the [results](performance-and-energy.md) refer to the instrumented test kernel.

Before enabling the module, verify that the device is absent. After
explicit load, require `/dev/accel/accel0` and admission and attachment of
all three DART banks in the kernel log. The driver requires `CAP_SYS_RAWIO`
and exclusive open. Leave its 1,000 ms completion deadline in place.
Check independent references on alternating different inputs. A timeout
ends the test: outstanding mappings remain pinned; recover via the
known-good boot rather than retrying or unloading.

Boot-level measurements leave the engine at its initial performance level.
Level 5 requires the matching performance resources. The optional packaged
busy-queue policy raises the level on demand; a short isolated call
therefore need not match a fixed-level benchmark. Task-by-task timing in
the charts used the `prof1` modification of the event-depth-corrected
0.5.14 driver. With `evlog` enabled it retained the two event lines'
24 MHz timestamps for the last job in the `ane_evlog` debugfs entry.
These measurements used separate profiling programs; the shipping programs
request terminal events only. For inference use the normal driver. The
[profiling method](performance-and-energy.md#profiling-without-changing-the-inference-being-timed)
is documented here; the instrumentation patch is not part of the release.

## M1 Pro (J314s)

The qualified configuration is T6000/J314s, 16 KiB pages, Linux 7.3.7
`plus3` and [`apple-ane` 0.5.14.6](https://github.com/aquarat/apple-silicon-kernel-plus/tree/77c20d9d96ac9d705da65cb6132a7271222fd56d/packages/apple-ane),
at boot performance level. Follow the [M1 Pro DKMS and boot-entry instructions](https://github.com/aquarat/apple-silicon-kernel-plus/blob/77c20d9d96ac9d705da65cb6132a7271222fd56d/packages/apple-ane/README.md):
install the RPM and matching kernel-devel package, then register and build
the module for the selected kernel. Add `apple_ane.j314s=active` only to
the selected boot entry and keep a known-good entry without it. For
automatic module loading on that entry, also add `systemd.wants=apple-ane-j314s.service`.
The [J314s kernel patch](https://github.com/aquarat/apple-silicon-kernel-plus/blob/77c20d9d96ac9d705da65cb6132a7271222fd56d/packages/kernel/patches/0075-arm64-apple-opt-in-J314s-ANE.patch)
checks the board and SoC before applying the early device-tree overlay.
With admission disabled there must be no
accelerator device. Before use, the driver checks the three DART banks
read-only, including ownership masks `0x1`, `0x8001`, `0x1`; all three
must be admitted. Device checks include the 1,000 ms completion deadline,
zero fault interrupts, intact scratch and a clear wedged flag.

The face compiler uses the existing `tiling_t6001.json` rows unchanged:
J314s ran the same program bytes. This is transfer qualification, not a
new per-geometry T6000 sweep. Only `v10s`, `d10b7p`, `fullsci` (including
`scrfd`) and `glintr100` face presets are admitted here. The packaged
driver passed 30-second alternating soaks of 2,639 / 1,294 / 1,183 calls
for the first three presets respectively. The glintr100 five-input gate
gave cosine 0.999487–0.999656. Neither the longer M1 Max soak nor level-5
figures are J314s measurements.
