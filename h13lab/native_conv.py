"""Generate a planar FP16 spatial convolution for the qualified H13 profile."""
import struct

from native_coefficients import pack_coefficients
from native_geometry import lower_geometry


def align(n, granularity):
    return (n + granularity - 1) // granularity * granularity


def spatial_envelope(chunks):
    """Linux ANEC wrapper for one task, one planar input and one output."""
    descriptor_bytes = 628
    payload_offset = align(descriptor_bytes, 16)
    kernel_bytes = sum(map(len, chunks))
    command_bytes = payload_offset + kernel_bytes
    prefix = bytearray(4096 + payload_offset)
    struct.pack_into("<QIIQQII", prefix, 0, command_bytes, descriptor_bytes,
                     1, descriptor_bytes, kernel_bytes, 1, 1)
    struct.pack_into("<I", prefix, 40, align(command_bytes, 16384) // 16384)
    return prefix


def register_packets(prefix):
    """Write a full, contiguous register image for each unit, including zeros."""
    sections = ((0x028, 0x1f800), (0x124, 0x0000), (0x168, 0x13800),
                (0x1dc, 0x4800), (0x228, 0x8800), (0x23c, 0xc800),
                (0x254, 0x17800))
    start = 4096
    for i, (offset, address) in enumerate(sections):
        end = sections[i+1][0] if i+1 < len(sections) else 628
        registers = (end-offset)//4 - 1
        struct.pack_into("<I", prefix, start+offset, address | (registers-1) << 26)


STAGING_LIMIT = 1 << 20


def stride_two_strip_ok(oh, tile_rows, shape):
    """At stride two, use one output tile or tiles at least one strip tall."""
    return tile_rows >= oh or tile_rows >= 1 << shape


def narrow_stride_two_ok(width, oh, tile_rows, shape=None, doubled=False):
    """At widths up to 32, use one output tile. Multiple tiles require
    one row per tile, strip shape 0 and doubled source staging."""
    return width > 32 or tile_rows >= oh or (doubled and tile_rows == 1 and shape == 0)

# Planar engine (PE) and second-source settings for descriptor validation.
# Field names and bit positions are from the public H13
# map. PE.Cfg (0x22c): En bit 1, OpMode
# bits 2-4, ReluEn bit 5, FirstSrc bit 16, SecSrc bits 18-19
# (name: (lowest bit, largest value)).
PE_CFG_FIELDS = dict(op_mode=(2, 7), relu=(5, 1), first_src=(16, 1), sec_src=(18, 3))
# A two-source PE add computes scale * (pre_scale * s1 + s2).
# Both multipliers are FP16 in bits 16–31 of their respective words.
# Bias and final_scale have no measured effect on this operation.
PE_SCALE_FIELDS = dict(bias=(0x230, 0, "<e"), scale=(0x230, 16, "<e"), pre_scale=(0x234, 16, "<e"),
                       final_scale=(0x238, 0, "<f"))
# Second source: Header[8] (0x20) RBase1 bits 6-10 and RBE1 bit 11, set to
# read the same buffer as source 1 (RBase0, bits 0-4). The public map names
# no address or stride words for it, so it gets none (see
# routed_link.check_task_fields). "planar" / "conv" also enable the L2
# SourceCfg (0x1e4) AliasPlanarSrc (bit 20) / AliasConvSrc (bit 4).
SOURCE2_ALIAS = {"same": 0, "planar": 1 << 20, "conv": 1 << 4}


def planar_words(pe=None, source2=None):
    """Return {offset: (mask, value)} for the PE and source-2 fields."""
    words = {}
    if pe is not None:
        unknown = set(pe) - set(PE_CFG_FIELDS) - set(PE_SCALE_FIELDS)
        if unknown:
            raise ValueError(f"unknown PE fields {sorted(unknown)}")
        cfg_mask, cfg = 1 << 1, 1 << 1  # En
        for name, (shift, top) in PE_CFG_FIELDS.items():
            value = int(pe.get(name, 0))
            if not 0 <= value <= top:
                raise ValueError(f"PE {name} {value} outside its field")
            cfg_mask |= top << shift
            cfg |= value << shift
        words[0x22c] = (cfg_mask, cfg)
        for name, (offset, shift, fmt) in PE_SCALE_FIELDS.items():
            if name in pe:
                raw = int.from_bytes(struct.pack(fmt, pe[name]), "little")
                width = (1 << 8 * struct.calcsize(fmt)) - 1
                mask, value = words.get(offset, (0, 0))
                words[offset] = (mask | width << shift, value | raw << shift)
    if source2 is not None:
        if source2 not in SOURCE2_ALIAS:
            raise ValueError("unknown second-source setting")
        words[0x1e4] = (1 << 4 | 1 << 20, SOURCE2_ALIAS[source2])
    return words


def spatial_program(weights, bias, hw, stride, tile_rows, relu=False, *, kernel=3,
                    cin=128, cout=128, shape=None, staging_limit=STAGING_LIMIT, stream=False,
                    groups=1, group_layout="contiguous", palette=0, palette_fit="kmeans", sparse=False,
                    pe=None, source2=None, vpad=None, source_rows=None, result_rows=None, double_staging=False):
    """One same-padded planar FP16 convolution of ``cin`` to ``cout`` channels.

    Row bands: ``vpad``
    (top, bottom), each 0 or 1, replaces the vertical padding of a 3x3 task;
    the top pad is the geometry origin bit 22 and the bottom pad only sets the
    output height (native_geometry). ``source_rows`` / ``result_rows`` make
    the source / result a band view of a planar tensor that many rows tall:
    the plane stride (0x17c / 0x264), the spans and the buffer descriptor are
    the whole tensor's, while the task reads ``hw[0]`` rows / writes its
    output rows from its base (the linker region offset selects the first
    row). The linker rejects all three unless asked for ``bands``.

    ``double_staging`` (surfaces of at most 32 columns): start the result
    staging at twice the source rows, as on wider surfaces. See ``narrow_stride_two_ok``.

    Each planar surface holds exactly its own channel count; the coefficient
    segments split ``cout`` as in ``native_coefficients.lane_split``.
    ``staging_limit`` bounds the local source and result staging in bytes.
    ``stream`` sets word 0x15c bit 2 for a 32-lane task
    and admits coefficient segments above 64 KiB; the linker rejects it
    unless asked for ``stream_mode``.

    ``groups`` (Common.GroupConvCfg NumGroups, word 0x14c)
    makes a grouped 1x1 stride-one task: ``weights`` are [cout, cin/groups]
    and are packed like a dense task with cin/groups inputs. With
    ``group_layout="contiguous"`` group g reads inputs [g*cin/groups, ...)
    (source group stride = cin/groups planes); with ``"halves"`` it reads
    inputs g, g+groups, ... (plane stride = groups planes, group stride one
    plane), the layout of [y | relu(y)] and [z | x] surfaces. Outputs are
    contiguous per group. Grouped descriptors are for CPU replay only:
    the linker rejects them in every program.

    ``sparse`` packs a stride-one 1x1
    task's coefficients in the stride-two sparse body (presence masks and
    nonzero halfwords, ``pack_coefficients(sparse=True)``) and sets the two
    bits stride two sets, 0x2c bit 5 and 0x240 bit 8. Outputs must fill whole
    16-lane groups (equal segments, as stride two needs). The linker rejects
    it unless asked for ``sparse``.

    ``pe`` and ``source2`` are unused by the face presets. ``pe`` is
    a dict of planar-engine fields (``PE_CFG_FIELDS``, ``PE_SCALE_FIELDS``)
    and sets PE.Cfg En; ``source2`` ("same", "planar" or "conv") enables the
    second read port on source 1's buffer, with "planar"/"conv" also setting
    that SourceCfg alias bit (``planar_words``). Both need a dense 1x1
    stride-one task with as many outputs as inputs in one tile. The linker
    rejects them unless asked for ``pe``.
    """
    if (pe is not None or source2 is not None) and (
            (kernel, stride, groups) != (1, 1, 1) or cin != cout or palette or sparse or stream
            or relu):
        raise ValueError("PE and second-source operations require dense 1x1 stride-one tasks with cin == cout, no NE ReLU")
    if groups != 1:
        if (kernel, stride) != (1, 1) or cin % groups or cout % groups or stream:
            raise ValueError("grouped tasks are 1x1, stride one, whole groups")
        if group_layout not in ("contiguous", "halves"):
            raise ValueError("unknown group layout")
    if stream and cout != 512:
        raise ValueError("stream mode requires 32 lanes in every segment (512 outputs)")
    if kernel not in (1, 3):
        raise ValueError("unsupported spatial kernel")
    h, w = hw
    if vpad is not None and (kernel != 3 or len(vpad) != 2 or any(v not in (0, 1) for v in vpad)):
        raise ValueError("vertical pads are 0 or 1 on 3x3 tasks")
    top, bottom = (kernel // 2,) * 2 if vpad is None else tuple(vpad)
    geom = lower_geometry(hw, (kernel, kernel), (stride, stride), (top, bottom, kernel // 2, kernel // 2))
    oh, ow = geom.output_hw
    if max(h, w, oh, ow) > 32767 or not 1 <= tile_rows <= oh:
        raise ValueError("invalid dimensions or tile height")
    if (source_rows is not None and source_rows < h) or (result_rows is not None and result_rows < oh):
        raise ValueError("a band view is no taller than its tensor")
    if (source_rows, result_rows) != (None, None) and groups != 1:
        raise ValueError("band views are dense ungrouped tasks")
    if stride == 2 and cout % 16:
        raise ValueError("stride-two outputs must fill whole 16-lane groups")
    if stride == 2 and cout // 16 % 2:
        raise ValueError("stride-two lane counts must be even")
    if stride == 2 and not stream and 2 * cin * 4 * ((kernel + 1) // 2) ** 2 * (cout // 16) > 65536:
        raise ValueError("stride-two phase-expanded kernel above 64 KiB per segment")
    if sparse and (stride != 1 or kernel != 1 or cout % 16 or groups != 1 or palette or stream):
        raise ValueError("sparse stride-one tasks are dense 1x1 tasks in whole 16-lane groups")
    if sparse and cout // 16 % 2:
        raise ValueError("sparse stride-one tasks need an even lane count per segment")
    if palette:
        # Exact palette fitting must represent every distinct weight in a segment.
        if stride != 1 or groups != 1:
            raise ValueError("palettized tasks are stride one and dense")
        from native_coefficients import pack_palettized
        chunks, _ = pack_palettized(weights, bias, (kernel, kernel), cin, cout, palette, fit=palette_fit)
    else:
        chunks = pack_coefficients(weights, bias, (kernel, kernel), (stride, stride), cin // groups, cout,
                                   sparse=sparse)
    prefix = spatial_envelope(chunks)

    def write(offset, value):
        struct.pack_into("<I", prefix, 4096 + offset, value)

    def field(offset, mask, value):
        if value & ~mask:
            raise ValueError("field value too large")
        old, = struct.unpack_from("<I", prefix, 4096 + offset)
        write(offset, (old & ~mask) | value)

    register_packets(prefix)
    # Request completion for the final task.
    fifo_id = 0x40
    completion_event = 1 << 5
    write(0, fifo_id << 16 | 1 << 25)
    write(8, completion_event)
    write(0x10, completion_event)
    engines_log2 = (len(chunks)-1).bit_length()
    write(0x20, 5 | 1 << 5 | 4 << 12 | 1 << 17 | (engines_log2+1) << 24)
    write(0x24, 1 | 1 << 5)  # coefficient allocation relative to BAR 1

    fp16 = 2
    unit_depth = 1
    write(0x2c, 1 << 6)  # coefficient DMA stage enable
    for segment in range(len(chunks)):
        write(0x34 + 4*segment, 1)
    write(0x12c, unit_depth)
    write(0x130, fp16 | fp16 << 4)
    write(0x140, unit_depth)
    write(0x144, 1 << 28 | 1 << 30)  # unit output steps
    write(0x148, unit_depth | unit_depth << 6 | unit_depth << 13)
    write(0x14c, 1)
    strip = 4 if w <= 32 else 0
    write(0x15c, strip << 8 | strip << 12 | strip << 16 | engines_log2 << 19)
    read_policy = 8
    write(0x16c, 1 | read_policy << 8 | read_policy << 12)
    io_format = 1 | 3 << 4 | fp16 << 12 | 1 << 24
    write(0x1a4, io_format)
    local_format = fp16 | 1 << 6 | 1 << 8
    write(0x1e4, local_format)
    write(0x210, local_format)
    write(0x240, fp16)
    write(0x244, 14 << 9)  # point position for FP16 arithmetic
    struct.pack_into("<e", prefix, 4096 + 0x250, 1.0)
    write(0x258, 1 | 12 << 4)
    write(0x270, io_format | 1 << 20 | 1 << 21)  # clear unused edge lanes

    cursor = 0
    for slot, chunk in enumerate(chunks):
        if not 0 < len(chunk) <= (1 << 20 if stream else 65536) or len(chunk) % 64:
            raise ValueError("invalid coefficient DMA span")
        write(0x74 + 4 * slot, cursor)
        write(0xb4 + 4 * slot, len(chunk))
        cursor += len(chunk)

    write(0x128, w | h << 16)
    write(0x134, cin)
    write(0x138, cout)
    write(0x13c, ow | oh << 16)
    # The lane field is ceil(log2(lanes per coefficient segment)).
    lanes = -(-cout // 16)
    field(0x144, geom.mask | 7 << 10, geom.value | (lanes - 1).bit_length() << 10)
    write(0x150, tile_rows)
    field(0x15c, 4, 4 if stream else 0)
    if shape is None:
        if w > 32:
            field(0x15c, 7 << 8 | 7 << 12 | 7 << 16, 0)
    else:
        # Strip-shape preference, minimum and maximum, all set to one value.
        # Measured 2026-12-05: the engine works through a tile in strips of
        # 2**shape output rows; a tile shorter than a strip still costs a
        # whole strip. Values 0-4 measured.
        if not 0 <= shape <= 4:
            raise ValueError("strip shape outside the measured range")
        field(0x15c, 7 << 8 | 7 << 12 | 7 << 16, shape << 8 | shape << 12 | shape << 16)
    strip = struct.unpack_from("<I", prefix, 4096 + 0x15c)[0] >> 8 & 7
    if stride == 2 and not stride_two_strip_ok(oh, tile_rows, strip):
        raise ValueError(f"stride two in {tile_rows}-row tiles of a {oh}-row output with {1 << strip}-row "
                         "strips: a strip taller than a tile requires one output tile")
    if double_staging and w > 32:
        raise ValueError("double_staging is for surfaces of at most 32 columns (wider ones are always doubled)")
    if stride == 2 and not narrow_stride_two_ok(w, oh, tile_rows, strip, double_staging):
        raise ValueError(f"stride two on a {w}-column surface in {tile_rows}-row tiles of a {oh}-row output: "
                         "use one tile without doubled source staging; multiple tiles require doubled staging, "
                         "one row per tile and strip shape 0")
    field(0x2c, 1 << 5, int(stride == 2 or sparse) << 5)
    field(0x240, 1 << 8, int(stride == 2 or sparse) << 8)
    field(0x244, 1 << 4 | 3 << 16, 1 << 4 | int(relu) << 16)

    for slot, height, width, reg, channels in [(5, source_rows or h, w, 0x178, cin),
                                                (4, result_rows or oh, ow, 0x260, cout)]:
        row = align(width * 2, 64)
        plane = height * row
        span = channels * plane
        if span > 16 << 20:
            raise ValueError("tensor exceeds the 64 MiB surface limit")
        for index, size in enumerate((row, plane, span, span)):
            write(reg + 4 * index, size)
        struct.pack_into("<I", prefix, 40 + slot * 4, align(span, 16384) // 16384)
        struct.pack_into("<6Q", prefix, 168 + 48 * slot, 1, channels, height, width, plane, row)
        if groups != 1:
            per_group = channels // groups
            if reg == 0x178 and group_layout == "halves":
                write(reg + 4, groups * plane)   # plane stride: g, g+groups, ...
                write(reg + 12, plane)           # group stride: one plane
            else:
                write(reg + 12, per_group * plane)
    if groups != 1:
        write(0x14c, groups)
    if palette:
        field(0x240, 1 << 2 | 15 << 4, 1 << 2 | palette << 4)

    source_channel = 2 * align(w, 8)
    result_channel = 2 * align(ow, 8)
    source_row = cin * source_channel
    result_row = cout * result_channel
    source_pitch = source_row + 3 * 16
    result_pitch = result_row + 2 * 16
    # Keep the qualified staging headroom even for a one-tap kernel.
    buffered = min(h, (tile_rows - 1) * stride + 3)
    result_base = source_pitch * buffered
    if w > 32 or double_staging:
        result_base = align(2 * result_base, 64)
    if result_base + result_pitch * tile_rows > staging_limit:
        raise ValueError("source and result staging exceed lab SRAM budget")
    write(0x1ec, source_channel)
    write(0x1f0, source_pitch)
    write(0x1f4, source_row)
    write(0x1f8, source_row)
    write(0x214, result_base)
    write(0x218, result_channel)
    write(0x21c, result_pitch)
    write(0x220, result_row)
    write(0x224, result_row)
    if pe is not None or source2 is not None:
        if tile_rows != oh:
            raise ValueError("PE and second-source operations require one output tile")
        for offset, (mask, value) in planar_words(pe, source2).items():
            field(offset, mask, value)
        if source2 is not None:
            # RBE1 with RBase1 = RBase0: the second port reads source 1's buffer.
            field(0x20, 63 << 6, (struct.unpack_from("<I", prefix, 4096 + 0x20)[0] & 31) << 6 | 1 << 11)
    return bytes(prefix) + b"".join(chunks)
