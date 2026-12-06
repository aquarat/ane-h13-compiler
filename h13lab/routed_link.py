"""Link independent H13 planar tasks with explicit device-side tensor lifetimes.

Only previously used input, scratch and output BAR selectors are generated.
Each named scratch region has a lifetime from its first write to its last read.
Offsets permit planar channel joins without ever writing the command buffer.
"""
from dataclasses import dataclass
import struct

from native_conv import align, narrow_stride_two_ok, stride_two_strip_ok


@dataclass(frozen=True)
class Region:
    name: str
    offset: int = 0


@dataclass(frozen=True)
class Task:
    program: bytes
    source: Region
    target: Region


def _describe(program):
    size, first, count, stream, coeff, inputs, outputs = struct.unpack_from("<QIIQQII", program)
    if ((first, count, stream, inputs, outputs) != (628, 1, 628, 1, 1)
            or size != 640 + coeff or len(program) != 4096 + size):
        raise ValueError("expected one complete generated spatial program")
    layouts = []
    groups = struct.unpack_from("<I", program, 4096+0x14c)[0] & 0x1fff
    for slot, register in ((5, 0x178), (4, 0x260)):
        shape = struct.unpack_from("<6Q", program, 168 + 48*slot)
        batch, channels, height, width, plane, row = shape
        span = plane*channels
        expect = {(row,plane,span,span)}
        if groups > 1:
            # Grouped descriptors: contiguous groups, or for the
            # source the "halves" layout (see native_conv.spatial_program).
            expect = {(row,plane,span,channels//groups*plane)}
            if register == 0x178:
                expect.add((row,groups*plane,span,plane))
        if (batch != 1 or channels < 1 or min(height,width) < 1 or row != align(width*2,64)
                or plane != height*row or struct.unpack_from("<4I",program,4096+register)
                not in expect):
            raise ValueError("incompatible planar layout")
        layouts.append(shape)
    return layouts


def _extents(program, layouts):
    """Bytes a task's source and result touch from their region offsets:
    all planes but the last in full, then the rows the task reads (0x128) or
    writes (0x13c). Equal to channels*plane unless the surface is a band view
    (``spatial_program(source_rows=, result_rows=)``)."""
    rows = (struct.unpack_from("<I", program, 4096+0x128)[0] >> 16,
            struct.unpack_from("<I", program, 4096+0x13c)[0] >> 16)
    return tuple((s[1]-1)*s[4]+r*s[5] for s, r in zip(layouts, rows))


def _spans(program, layouts, offsets):
    """The byte intervals a task's source and result touch: one per surface,
    or one per plane for a band view (the rows between its planes belong to
    other bands)."""
    rows = (struct.unpack_from("<I", program, 4096+0x128)[0] >> 16,
            struct.unpack_from("<I", program, 4096+0x13c)[0] >> 16)
    out = []
    for s, r, off in zip(layouts, rows, offsets):
        if r*s[5] == s[4]:
            out.append([(off, off+s[1]*s[4])])
        else:
            out.append([(off+c*s[4], off+c*s[4]+r*s[5]) for c in range(s[1])])
    return out


def _merge(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _storage(tasks, layouts):
    written = {}
    life = {}
    sizes = {}
    for i, task in enumerate(tasks):
        if task.source.name == "output" or task.target.name == "input":
            raise ValueError("incorrect external surface direction")
        extents = _extents(task.program, layouts[id(task.program)])
        for reg, extent in zip((task.source, task.target), extents):
            if reg.offset < 0 or reg.offset % 64:
                raise ValueError("unaligned surface slice")
            end = reg.offset + extent
            sizes[reg.name] = max(sizes.get(reg.name, 0),end)
            life[reg.name] = (life.get(reg.name,(i,i))[0],i)
        src, dst = task.source, task.target
        reads, writes = _spans(task.program, layouts[id(task.program)], (src.offset, dst.offset))
        if src.name != "input" and not all(any(a <= s and b >= e for a,b in written.get(src.name,()))
                                           for s, e in reads):
            raise ValueError(f"task {i} reads an uninitialized device interval")
        if src.name == dst.name and any(s < we and ws < e for s, e in reads for ws, we in writes):
            raise ValueError("overlapping input and output within a task")
        written[dst.name] = _merge(written.get(dst.name, [])+writes)
    offsets = {}
    end = 0
    for name,(first,last) in life.items():
        if name in ("input","output"):
            continue
        size = align(sizes[name],16384)
        busy = sorted((pos,pos+align(sizes[key],16384)) for key,pos in offsets.items()
                      if life[key][1] >= first)
        pos = 0
        for start,stop in busy:
            if pos+size <= start:
                break
            pos = max(pos,stop)
        offsets[name] = pos
        end = max(end,pos+size)
    return offsets,end,sizes,written


# Measured DMA cache hints: a cache preference
# on each coefficient segment and the spare input-read hint. The qualified
# full recognizer applied exactly these bits after linking.
COEFFICIENT_HINT = 2 << 6
INPUT_HINT = 8 << 4


def _external(shape, nbytes):
    """Describe a packed external region by its first surface's geometry."""
    batch, channels, height, width, plane, row = shape
    return [batch, -(-nbytes//plane), height, width, plane, row]


def link_routed(tasks, *, output_channels=None, scratch_limit=16<<20, command_limit=256<<20,
                input_bytes=None, output_bytes=None, cache_hints=False, input_dependency=False,
                resident=(), stream_mode=False, groups=False, l2_policy="unique",
                palette=False, l2_window=None, l2_stride2=False, sparse=False, pe=False,
                bands=False, l2_footprint=False):
    """Return the ANEC and allocation statistics. Limits are software budgets.

    By default the external input is the first task's source surface and the
    output is ``output_channels`` planes (default: the last task's own
    channel count) of the last task's result. With
    ``input_bytes``/``output_bytes`` the regions are packed byte ranges: tasks
    may read the input, or write the output, at any 64-byte offset and
    resolution. Every input read must lie inside ``input_bytes`` and the
    output writes must cover exactly ``[0, output_bytes)``.
    ``cache_hints`` sets the measured coefficient and input DMA hints.
    ``resident`` names scratch regions kept in L2 instead of DRAM, or is
    "auto" for every scratch region that qualifies and fits (see
    ``_keep_in_l2``). ``stream_mode`` admits 32-lane tasks with word 0x15c bit 2
    in the qualified envelope (see ``check_task_fields``). ``palette`` and ``sparse`` admit
    palettized tasks and stride-one tasks with the sparse coefficient body
    (see ``check_task_fields``). ``pe`` admits
    planar-engine and second-source fields (``native_conv.planar_words``);
    a second read port is kept on source 1's buffer. ``bands`` admits vertical pads and band views
    (``spatial_program(vpad=, source_rows=, result_rows=)``). ``l2_footprint``
    selects ``_keep_in_l2(footprint=True)``.

    A source without the dependent-read mode does not wait for the previous
    task, so a later dependent reader may see earlier results still in
    flight. ``input_dependency`` gives every external-input reader after the
    first task the same dependent-read mode as scratch readers.
    Every program must pass ``check_read_order`` (scratch read-after-write
    and write-after-read order).
    """
    if not 1 <= len(tasks) <= 65535:
        raise ValueError("task count outside the Linux submit ABI")
    packed_input = input_bytes is not None
    packed_output = output_bytes is not None
    if (not packed_input and tasks[0].source != Region("input")) or tasks[-1].target.name != "output":
        raise ValueError("missing external boundary")
    unique = {id(t.program):t.program for t in tasks}
    layouts = {k:_describe(p) for k,p in unique.items()}
    offsets,scratch,sizes,written = _storage(tasks,layouts)
    if scratch > scratch_limit:
        raise ValueError(f"needs {scratch} bytes of scratch; budget {scratch_limit}")
    first = next((t for t in tasks if t.source.name == "input"), None)
    if first is None:
        raise ValueError("no task reads the external input")
    src = layouts[id(first.program)][0]
    dst = list(layouts[id(tasks[-1].program)][1])
    if packed_input:
        if input_bytes <= 0 or input_bytes % 64 or sizes["input"] > input_bytes:
            raise ValueError("input read outside the packed external input")
        src = _external(src, input_bytes)
    elif sizes["input"] > src[1]*src[4]:
        raise ValueError("input or output outside external shape")
    if packed_output:
        if output_bytes <= 0 or written["output"] != [(0,output_bytes)]:
            raise ValueError("incomplete or overrunning packed external output")
        dst = _external(dst, output_bytes)
    else:
        if output_channels is None:
            output_channels = dst[1]
        if output_channels <= 0:
            raise ValueError("input or output outside external shape")
        dst[1] = output_channels
        if written["output"] != [(0,dst[1]*dst[4])]:
            raise ValueError("incomplete external output")
    spacing = 768
    stream = spacing*(len(tasks)-1)+628
    kernel_start = align(stream,16)
    data = bytearray(kernel_start)
    relocations = {}
    chunks = {}
    for k,p in unique.items():
        relocations[k] = []
        for bank in range(16):
            start, = struct.unpack_from("<I",p,4096+0x74+4*bank)
            length, = struct.unpack_from("<I",p,4096+0xb4+4*bank)
            if not length or (start|length)%64 or start+length > len(p)-4736:
                raise ValueError("invalid coefficient extent")
            chunk = memoryview(p)[4736+start:4736+start+length]
            if chunk not in chunks:
                if len(data)+length > command_limit:
                    raise ValueError("command/coefficients exceed program budget")
                chunks[chunk] = len(data)-kernel_start
                data.extend(chunk)
            relocations[k].append(chunks[chunk])
    for i,task in enumerate(tasks):
        p = task.program
        off = spacing*i
        data[off:off+628] = p[4096:4096+628]
        def word(pos):
            return struct.unpack_from("<I",data,off+pos)[0]
        def put(pos,value):
            struct.pack_into("<I",data,off+pos,value)
        def field(pos,mask,value):
            if value & ~mask:
                raise ValueError("link value exceeds field")
            put(pos,word(pos)&~mask | value)
        for bank,address in enumerate(relocations[id(p)]):
            put(0x74+4*bank,address)
        last = i+1==len(tasks)
        # Bit 25 marks the last task; bit 24 a task that follows another
        # task of this job. A lone task must not claim a predecessor.
        field(0,3<<24|65535,(1<<25 if last else 0)|(1<<24 if last and i else 0)|i)
        if not last:
            field(4,511<<16,156<<16)
            field(32,63<<18,1<<23)
            put(28,spacing*(i+1))
            # Request no task-manager events for nonterminal tasks: the
            # driver only waits for the terminal one, and a per-task event
            # flood overflows the event lines whenever the poller is late.
            field(8,42,0)
            field(16,34,0)
        if task.source.name!="input":
            field(32,31,3)
            field(0x16c,15<<16,5<<16)
        elif input_dependency and i:
            field(0x16c,15<<16,5<<16)
        if word(32)>>11&1:
            # RBase1 follows RBase0 for the second read port.
            field(32,31<<6,(word(32)&31)<<6)
        if task.target.name!="output":
            field(32,31<<12,3<<12)
            field(0x258,15<<8,3<<8)
        put(0x174,offsets.get(task.source.name,0)+task.source.offset)
        put(0x25c,offsets.get(task.target.name,0)+task.target.offset)
        if cache_hints:
            for pos,mask in [(0x34+4*j,COEFFICIENT_HINT) for j in range(16)]+[(0x16c,INPUT_HINT)]:
                if word(pos) & mask:
                    raise ValueError("cache hint already present")
                put(pos,word(pos)|mask)
    l2 = _keep_in_l2(tasks, layouts, data, spacing, resident, sizes, l2_policy,
                     window=l2_window, stride2=l2_stride2, footprint=l2_footprint, rows=bands) if resident else {}
    header = bytearray(tasks[0].program[:4096])
    struct.pack_into("<QIIQQ",header,0,len(data),628,len(tasks),stream,len(data)-kernel_start)
    struct.pack_into("<I",header,40,align(len(data),16384)//16384)
    struct.pack_into("<I",header,52,scratch//16384)
    struct.pack_into("<I",header,56,align(sizes["output"],16384)//16384)
    struct.pack_into("<6Q",header,168+48*4,*dst)
    if packed_input:
        struct.pack_into("<I",header,60,align(input_bytes,16384)//16384)
        struct.pack_into("<6Q",header,168+48*5,*src)
    stats = dict(descriptors=len(tasks),scratch_bytes=scratch,command_bytes=len(data),
                 last_link_offset=spacing*(len(tasks)-1),unique_programs=len(unique))
    if l2:
        stats["l2_regions"] = l2
    if packed_input or packed_output or cache_hints:
        stats.update(input_bytes=align(input_bytes if packed_input else src[1]*src[4],16384),
                     output_bytes=align(sizes["output"],16384),
                     scratch_offsets=dict(sorted(offsets.items())),cache_hints=cache_hints,
                     input_dependency=input_dependency)
    program = header+data
    check_task_chain(program)
    check_task_fields(program, stream=stream_mode, groups=groups, palette=palette, sparse=sparse, pe=pe,
                      bands=bands)
    check_l2_fields(program)
    check_l2_window(program)
    check_read_order(program)
    return program,stats


L2_LIMIT = 1 << 20
# Upper bound on the end of an L2 allocation under a reuse policy.
L2_PROBE_LIMIT = 0x1CE000


def staging_footprint(w, base=0):
    """Local-memory intervals a linked task's own staging occupies, from its
    final fields (``base`` is its descriptor offset): the source staging
    [0, result base as generated) when its source is in DRAM, and the result
    staging [0x214, 0x214 + pitch * tile rows) when its result is. An
    L2-resident source or result is its region instead (no staging)."""
    def word(o):
        return struct.unpack_from("<I", w, base+o)[0]
    out = []
    conv = word(0x144)
    stride = conv >> 15 & 3
    h, width = word(0x128) >> 16, word(0x128) & 65535
    tile = word(0x150)
    if word(0x16c) & 1:
        # native_conv.spatial_program: buffered source rows, doubled above 32 columns.
        size = word(0x1f0)*min(h, (tile-1)*stride+3)
        if width > 32:
            size = align(2*size, 64)
        out.append((word(0x1e8), word(0x1e8)+size))
    if word(0x258) & 1:
        out.append((word(0x214), word(0x214)+word(0x21c)*tile))
    return out


PACK_BUDGET = 200000


def pack_l2(items, limit, granule=256, budget=PACK_BUDGET):
    """Place L2 regions by search instead of first fit (``_keep_in_l2(policy="pack")``).

    ``items`` are (name, first, last, size, floor): the region's lifetime
    (first write to last read, in task positions), its bytes and the lowest
    base it may take (the end of the staging of every task within the
    staging window of its lifetime). Two regions may share bytes only when
    one's first write is at least two tasks after the other's last read: the
    same separation as ``reuse1``. Every region must end at or below ``limit``.

    Regions are taken in order of first use. Each may start at the bottom or
    the top of any free gap left by the regions it conflicts with; the search
    backtracks (graph-based backjumping: to the latest region that conflicts
    with the dead end) until every region fits, so it finds a placement
    whenever first fit does (its first choices are first fit's) and many
    where first fit fails. Deterministic. Returns {name: base}."""
    order = sorted(items, key=lambda r: (r[1], -r[3], r[0]))
    for name, first, last, size, floor in order:
        if align(floor, granule)+size > limit:
            raise ValueError(f"{name}: no L2 placement below {limit} ({size} bytes above {floor})")
    n = len(order)
    conf = [[j for j in range(i) if order[j][1]-1 <= order[i][2] and order[i][1] <= order[j][2]+1]
            for i in range(n)]
    base = [None]*n
    cands = [None]*n
    jump = [set() for _ in range(n)]

    def candidates(i):
        name, first, last, size, floor = order[i]
        busy = sorted((base[j], base[j]+order[j][3]) for j in conf[i])
        out = []
        pos = align(floor, granule)
        for b, e in busy + [(limit, limit)]:
            if pos+size <= b:
                out.append(pos)
                top = (b-size)//granule*granule
                if top > pos:
                    out.append(top)
            pos = max(pos, align(e, granule))
        return sorted(set(out))

    i = nodes = 0
    while i < n:
        if cands[i] is None:
            cands[i] = candidates(i)
        if cands[i]:
            base[i] = cands[i].pop(0)
            i += 1
            nodes += 1
            if nodes > budget:
                raise ValueError(f"L2 packing gave up after {budget} placements")
            continue
        why = set(conf[i]) | jump[i]
        if not why:
            raise ValueError(f"{order[i][0]}: no L2 placement below {limit} ({order[i][3]} bytes above "
                             f"{order[i][4]})")
        j = max(why)
        jump[j] |= why - {j}
        for k in range(j+1, i+1):
            cands[k], base[k], jump[k] = None, None, set()
        base[j] = None
        i = j
    return {order[i][0]: base[i] for i in range(n)}


def _keep_in_l2(tasks, layouts, data, spacing, names, sizes, policy="unique", window=None, stride2=False,
                footprint=False, rows=False):
    """Keep the named scratch regions in the engine's L2 between tasks.

    The producer and consumer use local type 0 with their DMA ports off.
    A region holds rows of all channels: channel stride 2*align(W,8), row
    pitch channels*stride+32. Every user needs a tile covering the full
    output. Stride-two users also require ``stride2=True``.

    With ``policy="unique"`` each region gets its own range for the whole job, above the local staging of every
    task in the job and below ``L2_LIMIT``.

    ``policy="reuse1"`` (the recognizer's default) lets regions whose
    lifetimes (first write to last read, widened by one task each side) do
    not overlap share an L2 range. It gives Dependent 1 when the task just before wrote the region
    since its previous reader, else 0.

    ``window`` (an integer W,
    reuse policies only) places a region above the local staging of the
    tasks from W before its first user to W after its last user instead of
    above every task's staging in the job; ``stride2`` admits users with
    stride two (their tiles must still cover the whole output).

    ``footprint`` (explicit ``names``, a reuse policy
    and a window only): a task's extent is the staging it really uses once
    the named regions are resident (``staging_footprint``): none for a task
    whose source and result are both regions, the source staging alone for
    a task writing a region from DRAM, and for a task reading a region into
    DRAM its result staging, moved to start at 0 (its source staging is
    unused). Without it every task counts its generated staging even where a
    region replaces it.

    ``policy="pack"`` (explicit ``names`` and a
    window): the reuse1 rules (separation, Dependent, window, limit) with the
    ranges chosen by ``pack_l2`` instead of first fit. ``rows`` (``bands``):
    a user may be a band view of the region (``spatial_program(source_rows=,
    result_rows=)`` equal to the region's rows) at a whole-row offset; it is
    placed at base + row * pitch.
    """
    if footprint and (names == "auto" or policy == "unique" or window is None):
        raise ValueError("footprint placement needs explicit regions, a reuse policy and a window")
    if policy not in ("unique", "reuse1", "pack"):
        raise ValueError("unknown L2 policy")
    if policy == "pack" and (names == "auto" or window is None):
        raise ValueError("pack placement needs explicit regions and a window")
    if window is not None and (policy == "unique" or not isinstance(window, int) or window < 2):
        raise ValueError("an L2 staging window needs a reuse policy and W >= 2")
    strides = (1, 2) if stride2 else (1,)
    def word(i, pos):
        return struct.unpack_from("<I", data, spacing*i+pos)[0]

    def put(i, pos, value):
        struct.pack_into("<I", data, spacing*i+pos, value)

    life = {}
    for i, t in enumerate(tasks):
        for reg in (t.source, t.target):
            life[reg.name] = (life.get(reg.name, (i, i))[0], i)
    extent = []
    for i, t in enumerate(tasks):
        end = word(i, 0x214)+word(i, 0x21c)*word(i, 0x150)
        if footprint:
            src_l2, dst_l2 = t.source.name in names, t.target.name in names
            if src_l2 and not dst_l2:
                # Its source is a region, so the generated source staging below
                # the result staging is unused: the result staging starts at 0.
                put(i, 0x214, 0)
                end = word(i, 0x21c)*word(i, 0x150)
            end = 0 if src_l2 and dst_l2 else word(i, 0x214) if dst_l2 else end
        extent.append(end)
    auto = names == "auto"
    if auto:
        names = [n for n in life if n not in ("input", "output")]

    def surface(name):
        if name in ("input", "output") or name not in life:
            raise ValueError(f"{name}: not a scratch region")
        users = [(i, t, role) for i, t in enumerate(tasks)
                 for role, reg in (("w", t.target), ("r", t.source)) if reg.name == name]
        shapes = {layouts[id(t.program)][0 if role == "r" else 1][2:4] for i, t, role in users}
        if len(shapes) != 1:
            raise ValueError(f"{name}: users disagree on the surface")
        h, w = shapes.pop()
        plane = h*align(2*w, 64)
        channel = 2*align(w, 8)
        channels = -(-sizes[name]//plane)
        pitch = channels*channel+32
        for i, t, role in users:
            if word(i, 0x144) >> 13 & 3 not in strides or word(i, 0x150) != word(i, 0x13c) >> 16:
                raise ValueError(f"{name}: task {i} needs stride one and a full-height tile")
            rest = (t.target if role == "w" else t.source).offset % plane
            if rest and not (rows and rest % align(2*w, 64) == 0):
                raise ValueError(f"{name}: task {i} offset is not a whole plane"
                                 + (" or row" if rows else ""))
        return users, h, plane, channel, pitch

    if policy == "pack":
        items = []
        for name in sorted(set(names)):
            users, h, plane, channel, pitch = surface(name)
            first, last = life[name]
            items.append((name, first, last, pitch*h, max(extent[max(0, first-window):last+window+1])))
        packed = pack_l2(items, L2_PROBE_LIMIT)
    placed = {}
    for name in sorted(set(names), key=lambda n: life[n][0]):
        try:
            users, h, plane, channel, pitch = surface(name)
            first, last = life[name]
            if policy == "pack":
                base = packed[name]
            elif policy == "unique":
                base = align(max([max(extent)]+[e for b, e, f, l in placed.values()]), 256)
            else:
                size = pitch*h
                busy = sorted((b, e) for b, e, f, l in placed.values() if f-1 <= last and first <= l+1)
                if window is None:
                    base = align(max(extent), 256)
                else:
                    base = align(max(extent[max(0, first-window):last+window+1]), 256)
                for b, e in busy:
                    if base+size <= b:
                        break
                    base = max(base, align(e, 256))
            end = base+pitch*h
            limit = L2_LIMIT if policy == "unique" else L2_PROBE_LIMIT
            if end > limit:
                raise ValueError(f"{name}: L2 region ends at {end}, limit {limit}")
        except ValueError:
            if auto:
                continue
            raise
        placed[name] = (base, end, first, last)
        for i, t, role in users:
            c0, rest = divmod((t.target if role == "w" else t.source).offset, plane)
            # A band view of the region (rows=True): its first row is rest // row.
            at = base+c0*channel+rest//(plane//h)*pitch
            if role == "w":
                put(i, 0x258, word(i, 0x258) & ~1)
                put(i, 0x20, word(i, 0x20) & ~(1 << 17))
                put(i, 0x210, word(i, 0x210) & ~3)
                put(i, 0x214, at)
                put(i, 0x21c, pitch)
            else:
                span = word(i, 0x134)*channel
                put(i, 0x16c, word(i, 0x16c) & ~1)
                put(i, 0x20, word(i, 0x20) & ~(1 << 5))
                # Unshared ranges use Dependent 1 immediately after a writer, otherwise 2.
                dependent = 1 if any(j == i-1 and rj == "w" for j, tj, rj in users) else 2
                if policy in ("reuse1", "pack"):
                    writers = [j for j, tj, rj in users if rj == "w" and j < i]
                    readers = [j for j, tj, rj in users if rj == "r" and j < i]
                    # A task that reads and writes the region (the ReLU copy
                    # beside y) still counts as a writer for the next reader.
                    since = [j for j in writers if not readers or j >= max(readers)]
                    dependent = 1 if i-1 in since else 0
                put(i, 0x1e4, word(i, 0x1e4) & ~15 | dependent << 2)
                put(i, 0x1e8, at)
                put(i, 0x1ec, channel)
                put(i, 0x1f0, pitch)
                put(i, 0x1f4, span)
                put(i, 0x1f8, span)
    return {k: [b, e] for k, (b, e, f, l) in placed.items()}


def check_l2_fields(program):
    """Re-check L2-resident regions in a linked program (``_keep_in_l2``).

    L2 users require full-height tiles at stride one or two. All ranges
    must end within the measured L2 limit. To avoid reading stale data,
    a reader immediately after a writer to an overlapping range needs
    SourceCfg Dependent 1, whether or not the allocator reuses the range.
    """
    count, = struct.unpack_from("<I", program, 12)
    ptr = 0
    uses = []
    for i in range(count):
        base = 4096+ptr
        w = lambda o, b=base: struct.unpack_from("<I", program, b+o)[0]
        conv = w(0x144)
        reader, writer = not w(0x16c) & 1, not w(0x258) & 1
        if reader or writer:
            stride = conv >> 13 & 3
            if stride not in (1, 2) or conv >> 15 & 3 != stride or w(0x150) != w(0x13c) >> 16:
                raise ValueError(f"task {i}: L2 users need stride one or two and a tile covering the whole "
                                 "output")
        if reader:
            dependent = w(0x1e4) >> 2 & 3
            if dependent == 3:
                raise ValueError(f"task {i}: SourceCfg Dependent 3 is unsupported")
            # Rows of the region are interleaved: the last byte this task
            # touches is in its last row, after its own channels.
            end = w(0x1e8) + w(0x1f0)*((w(0x128) >> 16) - 1) + w(0x134)*w(0x1ec)
            uses.append((i, "r", w(0x1e8), end, w(0x1f0), dependent))
        if writer:
            end = w(0x214) + w(0x21c)*((w(0x13c) >> 16) - 1) + w(0x138)*w(0x218)
            uses.append((i, "w", w(0x214), end, w(0x21c), None))
        if i+1 < count:
            ptr = w(28)
    for i, kind, start, end, pitch, dependent in uses:
        if end > L2_PROBE_LIMIT:
            raise ValueError(f"task {i}: L2 range ends at {end}, beyond the furthest measured "
                             f"end offset ({L2_PROBE_LIMIT})")
    overlap = lambda a, b: a[2] < b[3] and b[2] < a[3]
    for r in (u for u in uses if u[1] == "r"):
        if r[5] != 1 and any(u[1] == "w" and u[0] == r[0]-1 and overlap(u, r) for u in uses):
            raise ValueError(f"task {r[0]}: reads an L2 range that task {r[0]-1} wrote with Dependent {r[5]}; only "
                             "Dependent 1 is supported immediately after a writer")
    return count


L2_WINDOW = 2


def check_l2_window(program, window=L2_WINDOW):
    """Re-check, on the final fields, that no task within ``window`` positions
    of an L2-resident tensor's lifetime has local staging over it.

    A lifetime runs from a task writing an L2 range to the last task reading
    it before another task writes over it. Every task from ``window`` before
    the writer to ``window`` after that reader must keep its staging
    (``staging_footprint``) off the range. For row bands this includes
    only the staging each task actually uses.
    """
    count, = struct.unpack_from("<I", program, 12)
    ptr = 0
    uses, foot = [], []
    for i in range(count):
        base = 4096+ptr
        w = lambda o, b=base: struct.unpack_from("<I", program, b+o)[0]
        foot.append(staging_footprint(program, base))
        if not w(0x16c) & 1:
            end = w(0x1e8) + w(0x1f0)*((w(0x128) >> 16) - 1) + w(0x134)*w(0x1ec)
            uses.append((i, "r", w(0x1e8), end))
        if not w(0x258) & 1:
            end = w(0x214) + w(0x21c)*((w(0x13c) >> 16) - 1) + w(0x138)*w(0x218)
            uses.append((i, "w", w(0x214), end))
        if i+1 < count:
            ptr = w(28)
    for i, kind, start, end in uses:
        if kind != "w":
            continue
        later = [u for u in uses if u[0] > i and u[2] < end and start < u[3]]
        last = i
        for j, k, *_ in sorted(later):
            if k == "w":
                break
            last = j
        for t in range(max(0, i-window), min(count, last+window+1)):
            for a, b in foot[t]:
                if a < end and start < b:
                    raise ValueError(f"task {t}: staging [{a:#x}, {b:#x}) overlaps the L2 range [{start:#x}, "
                                     f"{end:#x}) that task {i} writes and task {last} still reads; only staging "
                                     f"{window + 1} or more tasks away may overlap")
    return count


# Task-manager event selections (header words 0x8 and 0x10): the bits the
# linker clears on nonterminal tasks, and line 0's measured depth.
NONTERMINAL_EVENTS = (42, 34)
EVENT_LINE_LIMIT = 64


def check_task_chain(program, diagnostic_events=False):
    """Check task indices, first and last task flags, and event queue limits.

    Only the final task may set the last-task flag. It must select event 5
    on both lines. Ordinary jobs longer than 64 tasks must suppress
    nonterminal events to stay within the queue depth.
    """
    count, = struct.unpack_from("<I", program, 12)
    ptr = 0
    for i in range(count):
        word, = struct.unpack_from("<I", program, 4096+ptr)
        if word & 65535 != i:
            raise ValueError(f"task {i}: index field {word & 65535}")
        if i == 0 and word & 1 << 24:
            raise ValueError("first task claims a predecessor (word 0 bit 24)")
        if bool(word & 1 << 25) != (i+1 == count):
            raise ValueError(f"task {i}: last-task bit disagrees with the task count")
        line0, = struct.unpack_from("<I", program, 4096+ptr+8)
        line1, = struct.unpack_from("<I", program, 4096+ptr+16)
        if i+1 == count and not (line0 & 1 << 5 and line1 & 1 << 5):
            raise ValueError(f"task {i}: the terminal task must select event 5 on both lines (0x8 {line0:#x}, "
                             f"0x10 {line1:#x})")
        if (i+1 < count and count > EVENT_LINE_LIMIT and not diagnostic_events
                and (line0 & NONTERMINAL_EVENTS[0] or line1 & NONTERMINAL_EVENTS[1])):
            raise ValueError(f"task {i}: nonterminal task selects events (0x8 {line0:#x}, 0x10 {line1:#x}) in a "
                             f"{count}-task job; event queue overflow can return EIO")
        if i+1 < count:
            ptr, = struct.unpack_from("<I", program, 4096+ptr+28)
    return count


def check_read_order(program):
    """Reject a scratch read that may overtake its producer.

    A task without the dependent-read mode (0x16c bits 16-19 = 5) does not
    wait for its predecessor, so the wait chain from a producer to a later
    reader breaks there. For every DRAM scratch read, each task after the latest writers of
    the bytes it reads, up to the reader, must have the mode. L2-resident
    regions use SourceCfg Dependent instead (``check_l2_fields``).

    The same chain is required for write-after-read reuse of a scratch range
    as a conservative ordering constraint:
    every task after the latest earlier reader of the bytes a task writes,
    up to and including the writer, must have the mode, so the writer
    cannot start before that reader has finished.
    """
    count, = struct.unpack_from("<I", program, 12)
    ptr = 0
    writes = []
    reads = []
    modes = []
    for i in range(count):
        base = 4096+ptr
        w = lambda o, b=base: struct.unpack_from("<I", program, b+o)[0]
        head = w(0x20)
        modes.append(w(0x16c) >> 16 & 15)
        if head >> 12 & 31 == 3 and w(0x258) & 1:
            start, end = w(0x25c), w(0x25c)+w(0x268)
            readers = [t for a, b, t in reads if a < end and start < b]
            if readers:
                loose = [t for t in range(max(readers)+1, i+1) if modes[t] != 5]
                if loose:
                    raise ValueError(f"task {i} overwrites scratch that task {max(readers)} read, but task(s) "
                                     f"{loose} lack the dependent-read mode (0x16c bits 16-19 = 5), so the "
                                     "writer may violate write-after-read order")
        if head & 31 == 3 and w(0x16c) & 1:
            reads.append((w(0x174), w(0x174)+w(0x180), i))
            need = [(w(0x174), w(0x174)+w(0x180))]
            producers = []
            for start, end, t in reversed(writes):
                if not any(a < end and start < b for a, b in need):
                    continue
                producers.append(t)
                rest = []
                for a, b in need:
                    if a < end and start < b:
                        rest += [(a, start)] if a < start else []
                        rest += [(end, b)] if end < b else []
                    else:
                        rest.append((a, b))
                need = rest
                if not need:
                    break
            if producers:
                loose = [t for t in range(min(producers)+1, i+1) if modes[t] != 5]
                if loose:
                    raise ValueError(f"task {i} reads scratch written by task {min(producers)}, but task(s) "
                                     f"{loose} lack the dependent-read mode (0x16c bits 16-19 = 5)")
        if head >> 12 & 31 == 3 and w(0x258) & 1:
            writes.append((w(0x25c), w(0x25c)+w(0x268), i))
        if i+1 < count:
            ptr = w(28)
    return count


# Excluded ((output rows, columns), tile rows, strip shape) tuples.
STREAM_STALLED = {((14, 14), 14, 4), ((14, 14), 7, 3), ((14, 7), 14, 4), ((14, 14), 14, 2)}


def stream_block_ok(oh, ow, tile, shape):
    """Check the eight-column output and eight-row strip bounds."""
    return ow <= 8 and min(1 << shape, tile) <= 8


SPARSE_SEGMENT_LIMIT = 65536
# Maximum phase-expanded kernel bytes per non-stream segment, excluding biases.
STRIDE_TWO_KERNEL_LIMIT = 65536


def _check_sparse_stride_one(program, i, base, conv, cin, cout, kernel_cfg, cfg):
    """A stride-one task with the sparse coefficient body:
    1x1, dense connectivity, no palette or stream mode, outputs in
    whole 16-lane groups (equal segments of n lanes, n*cin a whole number of
    eight-value groups), a dense-equivalent segment of at most 64 KiB, and
    every segment exactly [biases | 3-byte length | body] padded to 64 bytes,
    with the length equal to the bytes its masks consume."""
    from native_coefficients import sparse_body_length
    if (conv & 3, conv >> 5 & 3) != (1, 1):
        raise ValueError(f"task {i}: sparse coefficients at stride one only for 1x1 kernels")
    if kernel_cfg & 4 or cfg & 4 or conv >> 10 & 7 >= 5:
        raise ValueError(f"task {i}: sparse coefficients with a palette or stream mode are not admitted")
    if cout % 16:
        raise ValueError(f"task {i}: sparse coefficients at stride one need whole 16-lane groups, not {cout}")
    n = cout // 16
    if n % 2:
        raise ValueError(f"task {i}: sparse coefficients need an even lane count per segment, got {n}")
    if n * cin % 8:
        raise ValueError(f"task {i}: {n} lanes of {cin} inputs are not whole eight-value groups")
    if align(2 * n * (1 + cin), 64) > SPARSE_SEGMENT_LIMIT:
        raise ValueError(f"task {i}: dense-equivalent sparse segment above 64 KiB")
    stream, = struct.unpack_from("<Q", program, 16)
    payload = 4096 + align(stream, 16)
    for j in range(16):
        start, size = (struct.unpack_from("<I", program, base + o + 4*j)[0] for o in (0x74, 0xb4))
        chunk = program[payload + start:payload + start + size]
        if len(chunk) != size or size < 2*n + 3:
            raise ValueError(f"task {i}: sparse segment {j} outside the program")
        length = int.from_bytes(chunk[2*n:2*n + 3], "little")
        used = sparse_body_length(chunk[2*n + 3:2*n + 3 + length], n * cin // 8)
        want = align(2*n + 3 + length, 64)
        if used != length or size != want or any(chunk[2*n + 3 + length:]):
            raise ValueError(f"task {i}: sparse segment {j} is not exactly its packed body padded to 64 "
                             f"bytes ({size} bytes, body length {length}, masks consume {used})")


# Words the public H13 map leaves unnamed in the source DMA block (0x170,
# 0x188-0x1a0) and in the L2 source block (0x1fc-0x20c). A second source's
# address and strides would have to live in words like these; we cannot name
# them, so every build keeps them zero and a second source can only read
# source 1's buffer from its start.
UNNAMED_SOURCE_WORDS = (0x170,) + tuple(range(0x188, 0x1a4, 4)) + tuple(range(0x1fc, 0x210, 4))
PE_WORDS = (0x22c, 0x230, 0x234, 0x238)  # PE.Cfg, BiasScale, PreScale, FinalScale
# L2 SourceCfg/ResultCfg AliasConvSrc, AliasConvRslt, AliasPlanarSrc, AliasPlanarRslt.
ALIAS_BITS = 1 << 4 | 1 << 5 | 1 << 20 | 1 << 22
# Supported PE.Cfg fields: En, OpMode, ReluEn, FirstSrc, SecSrc.
PE_CFG_ADMITTED = 1 << 1 | 7 << 2 | 1 << 5 | 1 << 16 | 3 << 18


def _check_planar(program, i, base, pe):
    """NE nonlinear modes, unnamed source words, and the planar-engine and
    second-source fields. Returns whether the task
    uses the PE or the second source."""
    def w(offset):
        return struct.unpack_from("<I", program, base + offset)[0]
    nonlinear = w(0x244) >> 16 & 3
    if nonlinear > 1:
        raise ValueError(f"task {i}: NE nonlinear mode {nonlinear} is unsupported; expected 0 or 1")
    if not w(0x244) & 1 << 4:
        # These L2 constraints apply to planar-engine-only tasks.
        if w(0x258) & 1 and w(0x210) >> 2 & 3 != 2:
            raise ValueError(f"task {i}: a planar-engine-only task writing to DRAM needs ResultCfg L2BfrMode 2")
        if w(0x20) >> 11 & 1 and not w(0x1e4) & 1 << 24:
            raise ValueError(f"task {i}: a planar-engine-only task reading a second source needs L2 SourceCfg "
                             "bit 24")
    for offset in UNNAMED_SOURCE_WORDS:
        if w(offset):
            raise ValueError(f"task {i}: word {offset:#x} has no public name and must stay zero "
                             "(a second source may only read source 1's buffer)")
    cfg, bias_scale, pre_scale, final_scale = (w(o) for o in PE_WORDS)
    head = w(0x20)
    port2 = head >> 6 & 63
    source_alias, result_alias = w(0x1e4) & ALIAS_BITS, w(0x210) & ALIAS_BITS
    if not (cfg or bias_scale or pre_scale or final_scale or port2 or source_alias or result_alias):
        return False
    if not pe:
        raise ValueError(f"task {i}: planar-engine or second-source fields require explicit PE validation")
    if cfg & 1 << 6:
        raise ValueError(f"task {i}: PE Cond (0x22c bit 6) is unsupported")
    if cfg & ~PE_CFG_ADMITTED:
        raise ValueError(f"task {i}: PE.Cfg {cfg:#x} sets bits outside En, OpMode, ReluEn, FirstSrc, SecSrc")
    if not cfg & 2 and (cfg or bias_scale or pre_scale or final_scale):
        raise ValueError(f"task {i}: PE fields without PE En")
    if pre_scale & 0xffff:
        # The source-1 multiplier is the FP16 in bits 16–31.
        raise ValueError(f"task {i}: PE.PreScale bits 0-15 had no measured effect; the multiplier is bits 16-31")
    enabled = head >> 11 & 1
    if port2 and not enabled:
        raise ValueError(f"task {i}: RBase1 without RBE1")
    if enabled and ((head >> 6 & 31) != (head & 31) or not head >> 5 & 1 or not w(0x16c) & 1 or w(0x174)):
        raise ValueError(f"task {i}: the second source must read source 1's DMA buffer from offset 0 "
                         f"(0x20 {head:#x}, 0x16c {w(0x16c):#x}, 0x174 {w(0x174):#x})")
    if result_alias or source_alias & (1 << 5 | 1 << 22):
        raise ValueError(f"task {i}: only SourceCfg AliasConvSrc or AliasPlanarSrc is supported")
    if source_alias and (not enabled or source_alias == 1 << 4 | 1 << 20):
        raise ValueError(f"task {i}: one SourceCfg alias bit, and only with the second source enabled")
    if cfg & (1 << 16 | 3 << 18) and not enabled:
        raise ValueError(f"task {i}: PE FirstSrc/SecSrc without the second source enabled")
    conv = w(0x144)
    if ((conv & 31, conv >> 5 & 31, conv >> 13 & 3, conv >> 15 & 3) != (1, 1, 1, 1) or w(0x134) != w(0x138)
            or w(0x128) != w(0x13c) or w(0x150) != w(0x13c) >> 16 or w(0x240) != 2 or w(0x2c) & 1 << 5
            or w(0x15c) & 4 or w(0x14c) != 1 or nonlinear):
        raise ValueError(f"task {i}: PE and second-source operations require dense FP16 1x1 stride-one tasks with "
                         "cin == cout, one tile and no NE nonlinearity")
    return True


def _check_bands(program, i, base, conv, bands):
    """Row bands: a 3x3 task's vertical pads
    other than one row each (origin bit 22 clear, or an output height other
    than the same-padded one), and band views (a plane stride above the rows
    the task reads or writes), require ``bands``. The implied bottom pad
    must be 0 or 1."""
    def w(offset):
        return struct.unpack_from("<I", program, base + offset)[0]
    if w(0x14c) != 1:
        return  # grouped tasks (their own strides) are refused by the GroupConvCfg rule
    h, oh = w(0x128) >> 16, w(0x13c) >> 16
    k, s = conv & 31, conv >> 15 & 3
    same = (h + 2*(k//2) - k)//s + 1
    pads = k == 3 and (not conv >> 22 & 1 or oh != same)
    views = w(0x17c) != w(0x178)*h or w(0x264) != w(0x260)*oh
    if (pads or views) and not bands:
        raise ValueError(f"task {i}: {'vertical pads' if pads else 'a band view'} (row bands) are admitted only "
                         "with link_routed(bands=True)")
    if k == 3 and (oh-1)*s + 3 - h - (conv >> 22 & 1) not in (0, 1):
        raise ValueError(f"task {i}: a {h}-row input and {oh}-row output imply a bottom pad outside 0-1")
    if views and (w(0x180) != w(0x17c)*w(0x134) or w(0x268) != w(0x264)*w(0x138)):
        raise ValueError(f"task {i}: a band view's spans must be its whole tensor's")


def check_task_fields(program, stream=False, groups=False, palette=False, sparse=False, pe=False, bands=False):
    """Validate the encoded T6001 task chain against the selected features.

    All tasks use a single dense convolution group. Ordinary coefficient
    segments are limited to 64 KiB; at stride two the expanded kernel
    must fit as well. Stream mode requires 512 outputs in one tile and strip.
    The optional encodings (8-bit palettes, sparse stride-one coefficients,
    row bands and planar-engine fields) each have their own layout checks.
    """
    if stream not in (False, True):
        raise ValueError("unknown stream setting")
    count, = struct.unpack_from("<I", program, 12)
    ptr = 0
    for i in range(count):
        base = 4096+ptr
        conv, = struct.unpack_from("<I", program, base+0x144)
        cout, = struct.unpack_from("<I", program, base+0x138)
        cfg, = struct.unpack_from("<I", program, base+0x15c)
        if (conv >> 13 & 3) == 2 and cout % 16:
            raise ValueError(f"task {i}: stride two with {cout} outputs")
        if (conv >> 13 & 3) == 2 and cout // 16 % 2:
            raise ValueError(f"task {i}: stride two with {cout // 16} lanes per segment; stride-two lane counts "
                             "must be even")
        if (conv >> 13 & 3) == 2 and not cfg & 4:
            cin, = struct.unpack_from("<I", program, base+0x134)
            slots = 4 * -(-(conv & 31) // 2) * -(-(conv >> 5 & 31) // 2)
            expanded = 2 * cin * slots * (cout // 16)
            if expanded > STRIDE_TWO_KERNEL_LIMIT:
                raise ValueError(f"task {i}: stride-two phase-expanded kernel of {expanded} bytes per segment "
                                 f"({cin} inputs x {slots} slots x {cout // 16} lanes) is above 64 KiB")
        _check_planar(program, i, base, pe)
        _check_bands(program, i, base, conv, bands)
        coeff_dma, depth = (struct.unpack_from("<I", program, base+o)[0] for o in (0x2c, 0x148))
        if not coeff_dma & 1 << 6:
            raise ValueError(f"task {i}: coefficient DMA stage (0x2c bit 6) must be enabled")
        if not depth & 63:
            raise ValueError(f"task {i}: kernel depth (0x148 bits 0-5) must be nonzero")
        group_cfg, = struct.unpack_from("<I", program, base+0x14c)
        if group_cfg != 1:
            raise ValueError(f"task {i}: GroupConvCfg {group_cfg:#x} is not one dense group")
        kernel_cfg, = struct.unpack_from("<I", program, base+0x240)
        coeff_cfg, = struct.unpack_from("<I", program, base+0x2c)
        sparse_bits = (coeff_cfg >> 5 & 1, kernel_cfg >> 8 & 1)
        if (conv >> 13 & 3) != 2 and any(sparse_bits):
            if not sparse:
                raise ValueError(f"task {i}: sparse coefficients (0x2c bit 5, 0x240 bit 8) at stride one "
                                 "require explicit sparse validation")
            if sparse_bits != (1, 1):
                raise ValueError(f"task {i}: 0x2c bit 5 and 0x240 bit 8 must be set together")
            cin, = struct.unpack_from("<I", program, base+0x134)
            _check_sparse_stride_one(program, i, base, conv, cin, cout, kernel_cfg, cfg)
        if kernel_cfg & 4 and not (palette and (conv >> 13 & 3) != 2 and kernel_cfg >> 4 & 15 == 8):
            raise ValueError(f"task {i}: palettized coefficients {kernel_cfg:#x} not admitted")
        if kernel_cfg & 4:
            # Each segment is exactly [palette | biases | indices], padded to 64 bytes.
            if kernel_cfg & 3 != 2:
                raise ValueError(f"task {i}: palettized tasks need KernelFmt 2 (0x240 bits 0-1, {kernel_cfg:#x})")
            from native_coefficients import lane_split
            cin, = struct.unpack_from("<I", program, base+0x134)
            k = conv & 3
            for j, (first, n) in enumerate(lane_split(cout)):
                size, = struct.unpack_from("<I", program, base+0xb4+4*j)
                want = -(-(512 + 2*n + n*cin*k*k) // 64) * 64
                if size != want:
                    raise ValueError(f"task {i}: palettized segment {j} is {size} bytes, not exactly "
                                     f"the padded block ({want})")
        shapes = {cfg >> 8 & 7, cfg >> 12 & 7, cfg >> 16 & 7}
        if len(shapes) != 1 or max(shapes) > 4:
            raise ValueError(f"task {i}: strip shape fields {cfg:#x} outside the measured range")
        if (conv >> 13 & 3) == 2 or (conv >> 15 & 3) == 2:
            oh = struct.unpack_from("<I", program, base+0x13c)[0] >> 16
            tile, = struct.unpack_from("<I", program, base+0x150)
            if not stride_two_strip_ok(oh, tile, cfg >> 8 & 7):
                raise ValueError(f"task {i}: stride two in {tile}-row tiles of a {oh}-row output with "
                                 f"{1 << (cfg >> 8 & 7)}-row strips; a strip taller than a tile requires one tile")
            width = struct.unpack_from("<I", program, base+0x128)[0] & 65535
            h = struct.unpack_from("<I", program, base+0x128)[0] >> 16
            pitch, result_base = (struct.unpack_from("<I", program, base+o)[0] for o in (0x1f0, 0x214))
            doubled = (struct.unpack_from("<I", program, base+0x258)[0] & 1
                       and result_base == align(2*pitch*min(h, (tile-1)*2+3), 64))
            if not narrow_stride_two_ok(width, oh, tile, cfg >> 8 & 7, doubled):
                raise ValueError(f"task {i}: stride two on a {width}-column surface in {tile}-row tiles of a "
                                 f"{oh}-row output; narrow multi-tile tasks need doubled staging, one-row tiles "
                                 "and strip shape 0")
        lanes = conv >> 10 & 7
        if lanes != (-(-cout // 16) - 1).bit_length():
            raise ValueError(f"task {i}: lane field {lanes} (0x144 bits 10-12) is not ceil(log2) of the "
                             f"{-(-cout // 16)} lanes per segment")
        if cfg & 4 and not (stream and lanes == 5):
            raise ValueError(f"task {i}: word 0x15c bit 2 requires stream mode and lane field 5")
        if cfg & 4 and cout != 512:
            raise ValueError(f"task {i}: stream mode requires 32 lanes in every segment (512 outputs), got {cout}")
        if cfg & 4:
            ow, oh = struct.unpack_from("<HH", program, base+0x13c)
            tile, = struct.unpack_from("<I", program, base+0x150)
            if ((oh, ow), tile, cfg >> 8 & 7) in STREAM_STALLED:
                raise ValueError(f"task {i}: stream mode with a {oh}x{ow} output, {tile}-row tiles and strip "
                                 f"shape {cfg >> 8 & 7} is unsupported")
            if not stream_block_ok(oh, ow, tile, cfg >> 8 & 7):
                raise ValueError(f"task {i}: stream mode exceeds the 8-column output or 8-row strip limit "
                                 f"({oh}x{ow}, {tile}-row tiles, strip shape {cfg >> 8 & 7})")
            if oh > 7 or ow > 7 or tile != oh:
                raise ValueError(f"task {i}: stream mode needs one output tile no larger than 7x7")
            if 1 << (cfg >> 8 & 7) < tile:
                # Every stream task that ran wrote its tile in one strip.
                raise ValueError(f"task {i}: stream mode with {tile}-row tiles in strips of "
                                 f"{1 << (cfg >> 8 & 7)} rows is untested")
        if lanes >= 5 and not (stream and cfg & 4):
            raise ValueError(f"task {i}: 32 lanes per segment require stream mode and 0x15c bit 2")
        if not cfg & 4:
            largest = max(struct.unpack_from("<16I", program, base+0xb4))
            if largest > 65536:
                raise ValueError(f"task {i}: a {largest}-byte coefficient segment without stream mode; ordinary "
                                 "tasks keep segments at most 64 KiB")
        if i+1 < count:
            ptr, = struct.unpack_from("<I", program, base+28)
    return count
