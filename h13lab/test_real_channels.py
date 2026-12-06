"""Real channel counts: segment split, packing and replay round trip."""
import unittest

import numpy as np

from linked_replay import Program
from native_coefficients import lane_split, pack_coefficients
from native_conv import spatial_program
from routed_link import Region, Task, link_routed


def reference(x, w, b, stride):
    k = w.shape[-1]
    p = k // 2
    xp = np.pad(x.astype(np.float64), ((0, 0), (p, p), (p, p)))
    oh, ow = ((n - 1) // stride + 1 for n in x.shape[1:])
    y = np.zeros((len(w), oh, ow))
    for ky in range(k):
        for kx in range(k):
            patch = xp[:, ky:ky + stride * (oh - 1) + 1:stride, kx:kx + stride * (ow - 1) + 1:stride]
            y += np.tensordot(w[:, :, ky, kx].astype(np.float64), patch, axes=(1, 0))
    return y + b.astype(np.float64)[:, None, None]


class RealChannelTest(unittest.TestCase):
    def test_lane_split(self):
        self.assertEqual(lane_split(24)[:9], tuple((2 * j, 2) for j in range(8)) + ((16, 1),))
        self.assertEqual(sum(n for _, n in lane_split(100)), 100)
        with self.assertRaises(ValueError):
            lane_split(15)

    def test_default_matches_128(self):
        rng = np.random.default_rng(1)
        w = rng.standard_normal((128, 128, 3, 3)).astype("<f2")
        b = rng.standard_normal(128).astype("<f2")
        for stride in (1, 2):
            self.assertEqual(pack_coefficients(w.tobytes(), b.tobytes(), (3, 3), (stride, stride)),
                             pack_coefficients(w.tobytes(), b.tobytes(), (3, 3), (stride, stride), 128, 128))

    def test_segment_sizes(self):
        w = np.ones((64, 64, 3, 3), "<f2")
        chunks = pack_coefficients(w.tobytes(), bytes(128), (3, 3), (1, 1), 64, 64)
        self.assertEqual({len(c) for c in chunks}, {4672})
        w = np.ones((24, 128, 1, 1), "<f2")
        chunks = pack_coefficients(w.tobytes(), bytes(48), (1, 1), (1, 1), 128, 24)
        self.assertEqual([len(c) for c in chunks], [576] * 8 + [320] * 8)

    def test_replay_round_trip(self):
        rng = np.random.default_rng(2)
        for cin, cout, k, s in ((3, 64, 3, 1), (65, 24, 3, 1), (64, 96, 3, 2), (100, 17, 1, 1)):
            x = rng.standard_normal((cin, 5, 7)).astype(np.float16)
            w = (rng.standard_normal((cout, cin, k, k)) / 8).astype("<f2")
            b = rng.standard_normal(cout).astype("<f2")
            # Stride two on a surface of at most 32 columns writes one tile (2026-12-06).
            program = spatial_program(w.tobytes(), b.tobytes(), (5, 7), s, 1 if s == 1 else 3, kernel=k,
                                      cin=cin, cout=cout, shape=0 if s == 2 else None)
            data, _ = link_routed([Task(program, Region("input"), Region("output"))])
            inp = np.zeros((cin, 5, 32), np.float16)
            inp[:, :, :7] = x
            out = Program(data).run(inp.tobytes())[4]
            oh, ow = (4 // s + 1, 6 // s + 1)
            y = np.frombuffer(out, "<f2")[:cout * oh * 32].reshape(cout, oh, 32)
            ref = reference(x, w, b, s)
            self.assertLess(np.abs(y[:, :, :ow] - ref).max(), 0.02, (cin, cout, k, s))
            self.assertFalse(y[:, :, ow:].any())


    def test_grouped_round_trip_and_gate(self):
        rng = np.random.default_rng(5)
        cin, cout, groups = 64, 32, 32
        x = rng.standard_normal((cin, 5, 7)).astype(np.float16)
        w = rng.standard_normal((cout, cin // groups, 1, 1)).astype("<f2")
        b = rng.standard_normal(cout).astype("<f2")
        for layout in ("contiguous", "halves"):
            p = spatial_program(w.tobytes(), b.tobytes(), (5, 7), 1, 5, kernel=1, cin=cin, cout=cout,
                                groups=groups, group_layout=layout)
            # Grouped tasks are for CPU replay only.
            for flag in (False, True):
                with self.assertRaises(ValueError):
                    link_routed([Task(p, Region("input"), Region("output"))], groups=flag)

    def test_palettized_round_trip_and_gate(self):
        from native_coefficients import pack_palettized
        rng = np.random.default_rng(6)
        cin, cout = 16, 32
        x = rng.standard_normal((cin, 5, 7)).astype(np.float16)
        w = (rng.standard_normal((cout, cin, 3, 3)) / 12).astype("<f2")
        b = rng.standard_normal(cout).astype("<f2")
        p4 = spatial_program(w.tobytes(), b.tobytes(), (5, 7), 1, 5, kernel=3, cin=cin, cout=cout, palette=4)
        with self.assertRaises(ValueError):  # Only 8-bit palettes are linkable.
            link_routed([Task(p4, Region("input"), Region("output"))], palette=True)
        for bits in (8,):
            _, decoded = pack_palettized(w.tobytes(), b.tobytes(), (3, 3), cin, cout, bits)
            p = spatial_program(w.tobytes(), b.tobytes(), (5, 7), 1, 5, kernel=3, cin=cin, cout=cout,
                                palette=bits)
            with self.assertRaises(ValueError):
                link_routed([Task(p, Region("input"), Region("output"))])
            data, _ = link_routed([Task(p, Region("input"), Region("output"))], palette=True)
            inp = np.zeros((cin, 5, 32), np.float16)
            inp[:, :, :7] = x
            y = np.frombuffer(Program(data).run(inp.tobytes())[4], "<f2")[:cout * 5 * 32].reshape(cout, 5, 32)
            ref = reference(x, decoded, b, 1)
            self.assertLess(np.abs(y[:, :, :7] - ref).max(), 0.02, bits)
            self.assertLess(np.abs(decoded.astype(np.float64) - w).max(), 0.05 if bits == 8 else 0.2)

    def test_stride_two_needs_whole_lane_groups(self):
        w = np.zeros((40, 64, 3, 3), "<f2")
        with self.assertRaises(ValueError):
            spatial_program(w.tobytes(), bytes(80), (5, 7), 2, 1, kernel=3, cin=64, cout=40)

    def test_sparse_stride_one_round_trip_and_gate(self):
        import struct
        rng = np.random.default_rng(10)
        cin, cout = 64, 32  # even lanes per segment
        w = np.zeros((cout, cin, 1, 1), "<f2")
        w[np.arange(cout), np.arange(cout), 0, 0] = rng.standard_normal(cout)
        w[5, 40, 0, 0] = -0.5
        w[:, 63, 0, 0] = rng.standard_normal(cout)
        b = rng.standard_normal(cout).astype("<f2")
        args = (w.tobytes(), b.tobytes(), (5, 7), 1, 5)
        dense = spatial_program(*args, kernel=1, cin=cin, cout=cout)
        self.assertEqual(dense, spatial_program(*args, kernel=1, cin=cin, cout=cout, sparse=False))
        p = spatial_program(*args, kernel=1, cin=cin, cout=cout, sparse=True)
        bits = [struct.unpack_from("<I", q, 4096 + o)[0] >> s & 1 for q in (dense, p) for o, s in ((0x2c, 5), (0x240, 8))]
        self.assertEqual(bits, [0, 0, 1, 1])
        self.assertLess(len(p), len(dense))
        chunks = pack_coefficients(w.tobytes(), b.tobytes(), (1, 1), (1, 1), cin, cout, sparse=True)
        for chunk in chunks:
            length = int.from_bytes(chunk[4:7], "little")  # two lanes per segment
            self.assertEqual(len(chunk), -(-(4 + 3 + length) // 64) * 64)
        with self.assertRaises(ValueError):
            link_routed([Task(p, Region("input"), Region("output"))])
        data, _ = link_routed([Task(p, Region("input"), Region("output"))], sparse=True)
        ref, _ = link_routed([Task(dense, Region("input"), Region("output"))])
        x = np.zeros((cin, 5, 32), np.float16)
        x[:, :, :7] = rng.standard_normal((cin, 5, 7))
        out = Program(data).run(x.tobytes())[4]
        self.assertEqual(out, Program(ref).run(x.tobytes())[4])
        y = np.frombuffer(out, "<f2")[:cout * 5 * 32].reshape(cout, 5, 32)
        self.assertLess(np.abs(y[:, :, :7] - reference(x[:, :, :7], w, b, 1)).max(), 0.02)
        # A chain: dense, then sparse, linked with the flag.
        front = spatial_program(np.eye(cin, dtype="<f2").tobytes(), bytes(2 * cin), (5, 7), 1, 5, kernel=1,
                                cin=cin, cout=cin)
        link_routed([Task(front, Region("input"), Region("a")), Task(p, Region("a"), Region("output"))], sparse=True)

    def test_sparse_stride_one_validator(self):
        import struct
        from routed_link import check_task_fields
        eye = np.eye(64, dtype="<f2")[:, :, None, None]
        for kw in (dict(kernel=3, cout=64), dict(kernel=1, cout=40), dict(kernel=1, cout=64, palette=8),
                   dict(kernel=1, cout=48)):
            k, cout = kw.pop("kernel"), kw.pop("cout")
            w = np.zeros((cout, 64, k, k), "<f2")
            with self.assertRaises(ValueError):
                spatial_program(w.tobytes(), bytes(2 * cout), (5, 7), 1, 5, kernel=k, cin=64, cout=cout,
                                sparse=True, **kw)
        p = spatial_program(eye.tobytes(), bytes(128), (5, 7), 1, 5, kernel=1, cin=64, cout=64, sparse=True)
        data, _ = link_routed([Task(p, Region("input"), Region("output"))], sparse=True)
        check_task_fields(data, sparse=True)

        def patched(offset, value):
            bad = bytearray(data)
            struct.pack_into("<I", bad, 4096 + offset, value)
            return bytes(bad)

        word = lambda o: struct.unpack_from("<I", data, 4096 + o)[0]
        # Either bit alone, or both without the flag, at stride one.
        for bad in (patched(0x2c, word(0x2c) & ~32), patched(0x240, word(0x240) & ~256)):
            with self.assertRaises(ValueError):
                check_task_fields(bad, sparse=True)
        with self.assertRaises(ValueError):
            check_task_fields(data)
        dense = spatial_program(eye.tobytes(), bytes(128), (5, 7), 1, 5, kernel=1, cin=64, cout=64)
        ref, _ = link_routed([Task(dense, Region("input"), Region("output"))])
        for o, bit in ((0x2c, 32), (0x240, 256)):
            bad = bytearray(ref)
            struct.pack_into("<I", bad, 4096 + o, struct.unpack_from("<I", ref, 4096 + o)[0] | bit)
            with self.assertRaises(ValueError):
                check_task_fields(bytes(bad))
        # Slack after the padded body, or a length that disagrees with the masks.
        with self.assertRaises(ValueError):
            check_task_fields(patched(0xb4, word(0xb4) + 64), sparse=True)
        payload = 4096 + -(-struct.unpack_from("<Q", data, 16)[0] // 16) * 16
        bad = bytearray(data)
        bad[payload + word(0x74) + 8] += 2
        with self.assertRaises(ValueError):
            check_task_fields(bytes(bad), sparse=True)
        # Dense-equivalent segment above 64 KiB (16 lanes of 2,048 inputs).
        w = np.zeros((256, 2048, 1, 1), "<f2")
        big = spatial_program(w.tobytes(), bytes(512), (2, 3), 1, 2, kernel=1, cin=2048, cout=256,
                              sparse=True)
        with self.assertRaises(ValueError):
            link_routed([Task(big, Region("input"), Region("output"))], sparse=True)


class TaskChainTest(unittest.TestCase):
    def test_lone_task_has_no_predecessor(self):
        import struct
        from routed_link import check_task_chain
        p = spatial_program(bytes(2 * 64 * 64 * 9), bytes(128), (5, 7), 1, 1, cin=64, cout=64)
        data, _ = link_routed([Task(p, Region("input"), Region("output"))])
        word, = struct.unpack_from("<I", data, 4096)
        self.assertEqual(word >> 24 & 3, 2)
        bad = bytearray(data)
        struct.pack_into("<I", bad, 4096, word | 1 << 24)
        with self.assertRaises(ValueError):
            check_task_chain(bytes(bad))

    def test_chain_keeps_terminal_flags(self):
        import struct
        p = spatial_program(bytes(2 * 64 * 64 * 9), bytes(128), (5, 7), 1, 1, cin=64, cout=64)
        data, _ = link_routed([Task(p, Region("input"), Region("t")), Task(p, Region("t"), Region("output"))])
        first, = struct.unpack_from("<I", data, 4096)
        last, = struct.unpack_from("<I", data, 4096 + 768)
        self.assertEqual((first >> 24 & 3, last >> 24 & 3), (0, 3))

    def test_terminal_task_needs_event_five_on_both_lines(self):
        from routed_link import check_task_chain
        data = lone(conv(16, 16, (6, 9)))
        check_task_chain(data)
        for offset in (0x8, 0x10):
            with self.assertRaisesRegex(ValueError, "event 5"):
                check_task_chain(patched(data, offset, word(data, offset) & ~32))

    def test_nonterminal_events_only_refused_above_64_tasks(self):
        from routed_link import check_task_chain
        p = conv(16, 16, (6, 9), k=1)
        short, long = chain(p, 17), chain(p, 65)
        for data in (short, long):
            self.assertEqual((word(data, 0x8), word(data, 0x10)), (0, 0))
        # 17 tasks with per-task events cannot queue more than 64.
        check_task_chain(patched(patched(short, 0x8, 8), 0x10, 32, task=3))
        for offset, value in ((0x8, 8), (0x10, 32)):
            bad = patched(long, offset, value, task=5)
            with self.assertRaisesRegex(ValueError, "EIO"):
                check_task_chain(bad)
            check_task_chain(bad, diagnostic_events=True)


def conv(cin, cout, hw, k=3, stride=1, rows=None, **kw):
    w = np.zeros((cout, cin, k, k), np.float16)
    oh = (hw[0] - 1) // stride + 1
    return spatial_program(w.tobytes(), bytes(2 * cout), hw, stride, rows or oh, kernel=k, cin=cin,
                           cout=cout, **kw)


def word(data, offset, task=0):
    import struct
    return struct.unpack_from("<I", data, 4096 + 768 * task + offset)[0]


def patched(data, offset, value, task=0):
    import struct
    bad = bytearray(data)
    struct.pack_into("<I", bad, 4096 + 768 * task + offset, value)
    return bytes(bad)


def lone(program, **kw):
    return link_routed([Task(program, Region("input"), Region("output"))], **kw)[0]


def chain(program, n, **kw):
    names = ["input"] + [f"t{i}" for i in range(n - 1)] + ["output"]
    return link_routed([Task(program, Region(names[i]), Region(names[i + 1])) for i in range(n)], **kw)[0]


class AuditRuleTest(unittest.TestCase):
    """Check both sides of the supported descriptor boundaries."""

    def test_stride_two_odd_lane_counts_are_refused(self):
        from routed_link import check_task_fields
        for cout in (16, 48, 112):  # odd lane counts
            with self.assertRaisesRegex(ValueError, "even"):
                conv(16, cout, (9, 16), stride=2)
        for cout in (32, 64, 96, 224, 256):  # 2, 4, 6, 14, 16 lanes ran at stride two
            check_task_fields(lone(conv(16, cout, (9, 16), stride=2)))
        data = lone(conv(16, 32, (9, 16), stride=2))
        # The same program with one lane per segment (the voice prefix's depthwise banks).
        one = patched(patched(data, 0x138, 16), 0x144, word(data, 0x144) & ~(7 << 10))
        with self.assertRaisesRegex(ValueError, "lanes per segment"):
            check_task_fields(one)

    def test_stride_two_phase_expanded_kernel_limit(self):
        from routed_link import check_task_fields
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            conv(512, 96, (14, 14), stride=2)  # exceeds the per-segment limit
        data = lone(conv(256, 128, (14, 14), stride=2))  # exactly 64 KiB: ran
        check_task_fields(data)
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            check_task_fields(patched(data, 0x134, 257))
        check_task_fields(lone(conv(512, 256, (14, 14), k=1, stride=2)))  # 1x1: 4 slots, 64 KiB
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            conv(1024, 256, (14, 14), k=1, stride=2)
        # The non-stream segment limit does not apply in stream mode.
        check_task_fields(lone(conv(256, 512, (14, 14), stride=2, stream=True), stream_mode=True), stream=True)

    def test_coefficient_stage_and_kernel_depth(self):
        from routed_link import check_task_fields
        data = lone(conv(16, 16, (6, 9)))
        with self.assertRaisesRegex(ValueError, "0x2c bit 6"):
            check_task_fields(patched(data, 0x2c, word(data, 0x2c) & ~64))
        with self.assertRaisesRegex(ValueError, "kernel depth"):
            check_task_fields(patched(data, 0x148, word(data, 0x148) & ~63))

    def test_lane_field_matches_the_segments(self):
        from routed_link import check_task_fields
        for cout, field in ((16, 0), (24, 1), (64, 2), (128, 3), (256, 4)):
            data = lone(conv(16, cout, (6, 9)))
            self.assertEqual(word(data, 0x144) >> 10 & 7, field)
            for wrong in {field - 1, field + 1} - {-1, 5}:
                with self.assertRaisesRegex(ValueError, "lane field"):
                    check_task_fields(patched(data, 0x144, word(data, 0x144) & ~(7 << 10) | wrong << 10))

    def test_stream_needs_512_outputs(self):
        from routed_link import check_task_fields
        with self.assertRaises(ValueError):
            conv(64, 500, (7, 7), stream=True)
        data = lone(conv(64, 512, (7, 7), stream=True), stream_mode=True)
        check_task_fields(data, stream=True)
        with self.assertRaisesRegex(ValueError, "512 outputs"):
            check_task_fields(patched(data, 0x138, 500), stream=True)

    def test_palettized_kernel_format(self):
        from routed_link import check_task_fields
        w = (np.random.default_rng(1).standard_normal((32, 16, 1, 1)) / 8).astype("<f2")
        p = spatial_program(w.tobytes(), bytes(64), (6, 9), 1, 6, kernel=1, cin=16, cout=32, palette=8)
        data = lone(p, palette=True)
        check_task_fields(data, palette=True)
        with self.assertRaisesRegex(ValueError, "KernelFmt"):
            check_task_fields(patched(data, 0x240, word(data, 0x240) & ~3), palette=True)

    def test_dense_segments_stay_within_64_kib(self):
        from routed_link import check_task_fields
        data = lone(conv(16, 16, (6, 9)))
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            check_task_fields(patched(data, 0xb4, 65600))

    def test_read_order_is_enforced(self):
        from routed_link import check_read_order
        p = conv(16, 16, (6, 9), k=1)
        tasks = [Task(p, Region("input"), Region("a")), Task(p, Region("input"), Region("b")),
                 Task(p, Region("a"), Region("output"))]
        with self.assertRaisesRegex(ValueError, "dependent-read mode"):
            link_routed(tasks)
        data, _ = link_routed(tasks, input_dependency=True)
        check_read_order(data)
        # Two readers of external input do not depend on one another.
        both, _ = link_routed([Task(p, Region("input"), Region("output")),
                               Task(p, Region("input"), Region("output", 16 * 6 * 64))], output_channels=32)
        check_read_order(both)

    def test_write_after_read_order(self):
        from routed_link import check_read_order
        p = conv(16, 16, (6, 9), k=1)
        # Task 1 reads a; c reuses a's scratch range (a's life ended), written by
        # task 2, an external-input reader without the mode unless input_dependency.
        tasks = [Task(p, Region("input"), Region("a")), Task(p, Region("a"), Region("b")),
                 Task(p, Region("input"), Region("c")), Task(p, Region("b"), Region("d")),
                 Task(p, Region("c"), Region("output", 0)), Task(p, Region("d"), Region("output", 16 * 6 * 64))]
        with self.assertRaisesRegex(ValueError, "write-after-read"):
            link_routed(tasks, output_channels=32, cache_hints=True, input_bytes=16 * 6 * 64,
                        output_bytes=32 * 6 * 64)
        data, stats = link_routed(tasks, output_channels=32, cache_hints=True, input_bytes=16 * 6 * 64,
                              output_bytes=32 * 6 * 64, input_dependency=True)
        self.assertEqual(stats["scratch_offsets"]["a"], stats["scratch_offsets"]["c"])
        check_read_order(data)


class PlanarProbeTest(unittest.TestCase):
    """PE and second-source fields require explicit validation with ``pe=True``."""

    @staticmethod
    def build(**kw):
        eye = np.eye(64, dtype="<f2")[:, :, None, None]
        return spatial_program(eye.tobytes(), bytes(128), (5, 7), 1, 5, kernel=1, cin=64, cout=64, **kw)

    @staticmethod
    def word(data, offset, task=0):
        import struct
        return struct.unpack_from("<I", data, 4096 + 768 * task + offset)[0]

    @staticmethod
    def patched(data, offset, value, task=0):
        import struct
        bad = bytearray(data)
        struct.pack_into("<I", bad, 4096 + 768 * task + offset, value)
        return bytes(bad)

    def test_defaults_unchanged_and_fields_placed(self):
        plain = self.build()
        self.assertEqual(plain, self.build(pe=None, source2=None))
        p = self.build(pe=dict(op_mode=3, relu=1, sec_src=2, scale=1.0, pre_scale=1.0, final_scale=1.0),
                       source2="planar")
        changed = {o for o in range(0, 628, 4) if self.word(plain, o) != self.word(p, o)}
        self.assertEqual(changed, {0x20, 0x1e4, 0x22c, 0x230, 0x234, 0x238})
        self.assertEqual(self.word(p, 0x22c), 1 << 1 | 3 << 2 | 1 << 5 | 2 << 18)
        self.assertEqual((self.word(p, 0x230), self.word(p, 0x234), self.word(p, 0x238)),
                         (0x3c00 << 16, 0x3c00 << 16, 0x3f800000))
        self.assertEqual(self.word(p, 0x1e4), self.word(plain, 0x1e4) | 1 << 20)
        self.assertEqual(self.word(p, 0x20), self.word(plain, 0x20) | 5 << 6 | 1 << 11)
        self.assertEqual(p[4736:], plain[4736:])
        self.assertEqual(self.word(self.build(source2="conv"), 0x1e4), self.word(plain, 0x1e4) | 1 << 4)
        for bad in (dict(op_mode=8), dict(sec_src=4), dict(first_src=2), dict(cond=1)):
            with self.assertRaises(ValueError):
                self.build(pe=bad)
        with self.assertRaises(ValueError):
            self.build(source2="result")
        w = np.zeros((32, 64, 1, 1), "<f2")
        with self.assertRaises(ValueError):
            spatial_program(w.tobytes(), bytes(64), (5, 7), 1, 5, kernel=1, cin=64, cout=32, pe={})
        w = np.zeros((64, 64, 3, 3), "<f2")
        with self.assertRaises(ValueError):
            spatial_program(w.tobytes(), bytes(128), (5, 7), 1, 5, kernel=3, cin=64, cout=64, source2="same")
        eye = np.eye(64, dtype="<f2")[:, :, None, None]
        for stride, tile, relu in ((1, 5, True), (1, 2, False), (2, 3, False)):
            with self.assertRaises(ValueError):
                spatial_program(eye.tobytes(), bytes(128), (5, 7), stride, tile, relu, kernel=1, cin=64,
                                cout=64, pe={})

    def test_linker_gate_replay_and_second_port(self):
        from routed_link import check_task_fields
        p = self.build(pe=dict(relu=1))
        with self.assertRaises(ValueError):
            link_routed([Task(p, Region("input"), Region("output"))])
        data, _ = link_routed([Task(p, Region("input"), Region("output"))], pe=True)
        check_task_fields(data, pe=True)
        with self.assertRaises(ValueError):
            check_task_fields(data)
        with self.assertRaises(ValueError):  # the CPU oracle does not guess PE semantics
            Program(data).run(bytes(64 * 5 * 64))
        # The second port follows source 1 into scratch.
        plain, s2 = self.build(), self.build(source2="planar")
        chain, _ = link_routed([Task(plain, Region("input"), Region("a")), Task(s2, Region("a"), Region("output"))],
                               pe=True)
        head = self.word(chain, 0x20, 1)
        self.assertEqual((head & 31, head >> 6 & 31, head >> 11 & 1), (3, 3, 1))
        # Not when source 1 starts past offset 0 of its buffer, nor from L2.
        tasks = [Task(plain, Region("input"), Region("a")), Task(plain, Region("a"), Region("b")),
                 Task(s2, Region("b"), Region("output"))]
        with self.assertRaises(ValueError):
            link_routed(tasks, pe=True)
        link_routed(tasks[:2] + [Task(plain, Region("b"), Region("output"))])
        link_routed([tasks[0], Task(plain, Region("a"), Region("output"))], resident=["a"])
        with self.assertRaises(ValueError):
            link_routed([tasks[0], Task(s2, Region("a"), Region("output"))], pe=True, resident=["a"])

    def test_refusals(self):
        from routed_link import check_task_fields
        plain, _ = link_routed([Task(self.build(), Region("input"), Region("output"))])
        pe, _ = link_routed([Task(self.build(pe=dict(scale=1.0)), Region("input"), Region("output"))], pe=True)
        s2, _ = link_routed([Task(self.build(pe={}, source2="planar"), Region("input"), Region("output"))], pe=True)
        check_task_fields(s2, pe=True)
        w = lambda d, o: self.word(d, o)
        refused_always = [
            # Unsupported NE nonlinear modes and unnamed source words.
            (plain, 0x244, w(plain, 0x244) | 2 << 16), (plain, 0x244, w(plain, 0x244) | 3 << 16),
            (plain, 0x170, 1), (plain, 0x188, 64), (plain, 0x1a0, 64), (plain, 0x1fc, 64), (plain, 0x20c, 64),
            (s2, 0x190, 64),
            # PE Cond, unnamed PE.Cfg bits, PE words without En, PreScale low half (no measured effect).
            (pe, 0x22c, w(pe, 0x22c) | 1 << 6), (pe, 0x22c, w(pe, 0x22c) | 1), (pe, 0x22c, w(pe, 0x22c) | 1 << 8),
            (plain, 0x238, 0x3f800000), (plain, 0x22c, 1 << 5), (pe, 0x234, 0x3c00),
            # Second port: RBase1 without RBE1, another buffer, past offset 0, source DMA off.
            (plain, 0x20, w(plain, 0x20) | 5 << 6), (s2, 0x20, w(s2, 0x20) & ~(31 << 6) | 4 << 6),
            (s2, 0x174, 64), (s2, 0x16c, w(s2, 0x16c) & ~1), (s2, 0x20, w(s2, 0x20) & ~(1 << 5)),
            # Alias bits: without the second source, result aliases, two at once.
            (plain, 0x1e4, w(plain, 0x1e4) | 1 << 20), (s2, 0x210, w(s2, 0x210) | 1 << 20),
            (s2, 0x1e4, w(s2, 0x1e4) | 1 << 22), (s2, 0x1e4, w(s2, 0x1e4) | 1 << 5),
            (s2, 0x1e4, w(s2, 0x1e4) | 1 << 4),
            # FirstSrc / SecSrc without the second source.
            (pe, 0x22c, w(pe, 0x22c) | 1 << 16), (pe, 0x22c, w(pe, 0x22c) | 1 << 18),
            # Outside the envelope: NE ReLU, palette bit, cin != cout, two tiles, 3x3.
            (pe, 0x244, w(pe, 0x244) | 1 << 16), (pe, 0x240, w(pe, 0x240) | 4), (pe, 0x134, 32),
            (pe, 0x150, 2), (pe, 0x144, w(pe, 0x144) & ~31 | 3),
        ]
        for data, offset, value in refused_always:
            with self.assertRaises(ValueError, msg=f"{offset:#x}={value:#x}"):
                check_task_fields(self.patched(data, offset, value), pe=True)
        # PE fields must also be rejected when PE validation is disabled.
        for data, offset, value in [(pe, 0x22c, 2), (s2, 0x20, w(s2, 0x20)), (plain, 0x22c, 2 | 7 << 2)]:
            with self.assertRaises(ValueError):
                check_task_fields(self.patched(data, offset, value))
        for offset, value in ((0x22c, 2 | 7 << 2 | 1 << 5 | 1 << 16 | 3 << 18), (0x1e4, w(s2, 0x1e4) ^ (1 << 20 | 1 << 4))):
            check_task_fields(self.patched(s2, offset, value), pe=True)

    def test_planar_only_requirements(self):
        """Planar-only DRAM writes require L2BfrMode 2; second-source reads
        require SourceCfg bit 24, including when PE validation is disabled."""
        from routed_link import check_task_fields
        s2, _ = link_routed([Task(self.build(pe={}, source2="planar"), Region("input"), Region("output"))], pe=True)
        w = lambda d, o: self.word(d, o)
        no_kernel = self.patched(s2, 0x244, w(s2, 0x244) & ~(1 << 4))
        for pe in (False, True):
            with self.assertRaisesRegex(ValueError, "L2BfrMode 2"):
                check_task_fields(no_kernel, pe=pe)
        mode2 = self.patched(no_kernel, 0x210, w(s2, 0x210) & ~(3 << 2) | 2 << 2)
        with self.assertRaisesRegex(ValueError, "SourceCfg bit 24"):
            check_task_fields(mode2, pe=True)
        for mode in (1, 3):
            with self.assertRaisesRegex(ValueError, "L2BfrMode 2"):
                check_task_fields(self.patched(no_kernel, 0x210, w(s2, 0x210) & ~(3 << 2) | mode << 2), pe=True)
        # Convolution tasks (KernelMode set) are outside these measurements and unchanged.
        check_task_fields(s2, pe=True)


class RecognizerSplitTest(unittest.TestCase):
    def recognizer(self, **kw):
        from real_recognition import RealRecognizer
        r = RealRecognizer(tiling="measured", **kw)
        r.programs = {}
        return r

    def test_greedy_split_fills_the_coefficient_segments(self):
        rng = np.random.default_rng(3)
        w = (rng.standard_normal((256, 257, 3, 3)) * .01).astype("<f2")
        b = np.zeros(256, "<f2")
        bounds, programs = self.recognizer(split="greedy").greedy("t", w, b, (14, 14), 1, 3, False)
        self.assertEqual(bounds, [(0, 224), (224, 256)])

    def test_measured_limits_allow_16_lanes_on_7x7(self):
        from real_recognition import MEASURED_LIMITS
        w = np.zeros((256, 512, 1, 1), "<f2")
        b = np.zeros(256, "<f2")
        with self.assertRaises(OverflowError):
            self.recognizer().program(w, b, (7, 7), 1, 1, False)
        self.recognizer(limits=MEASURED_LIMITS).program(w, b, (7, 7), 1, 1, False)

    def test_stream_mode_is_the_default_for_7x7_outputs_only(self):
        import struct
        from routed_link import check_task_fields
        w = np.zeros((512, 64, 3, 3), "<f2")
        b = np.zeros(512, "<f2")

        def bit2(program):
            return struct.unpack_from("<I", program, 4096 + 0x15c)[0] >> 2 & 1

        self.assertEqual(bit2(self.recognizer().program(w, b, (7, 7), 1, 3, False)), 1)
        self.assertEqual(bit2(self.recognizer().program(w, b, (14, 14), 2, 3, False)), 1)
        self.assertEqual(bit2(self.recognizer(stream=False, limits=dict(lanes=32, narrow_lanes=32, cin=1025))
                              .program(w[:256], b[:256], (7, 7), 1, 3, False)), 0)
        with self.assertRaises(OverflowError):
            # 14x14 outputs never stream: 512 outputs need a split there.
            self.recognizer().program(w, b, (14, 14), 1, 3, False)
        p = self.recognizer().program(w, b, (7, 7), 1, 3, False)
        data, _ = link_routed([Task(p, Region("input"), Region("output"))], stream_mode=True)
        with self.assertRaises(ValueError):
            check_task_fields(data)  # the explicit stream flag is still required

    def test_stream_envelope_rejects_unqualified_shapes(self):
        w = np.zeros((512, 64, 3, 3), "<f2")
        b = np.zeros(512, "<f2")

        def link(hw, rows, shape, mode):
            p = spatial_program(w.tobytes(), b.tobytes(), hw, 1, rows, kernel=3, cin=64, cout=512,
                                shape=shape, stream=True)
            return link_routed([Task(p, Region("input"), Region("output"))], stream_mode=mode)

        for mode in (True, False):
            with self.assertRaises(ValueError):
                link((8, 8), 8, 3, mode)
        for hw, rows, shape in (((14, 14), 14, 4), ((14, 14), 7, 3), ((14, 7), 14, 4), ((14, 14), 14, 2),
                                ((7, 14), 7, 3)):
            with self.assertRaises(ValueError):
                link(hw, rows, shape, True)
        link((7, 7), 7, 3, True)

    def test_l2_reuse_is_the_default(self):
        # L2 ranges reused with Dependent 1
        # ("v7r"), then with a staging window of 2 and stride-two users
        # ("v8"), are the default build; v7r and v7 stay selectable.
        r = self.recognizer()
        self.assertEqual((r.resident, r.l2, r.l2_window, r.l2_stride2), ("auto", "reuse1", 2, True))
        v7r = self.recognizer(l2_window=None, l2_stride2=False)
        self.assertEqual((v7r.l2_window, v7r.l2_stride2), (None, False))
        self.assertEqual(self.recognizer(resident=()).resident, ())
        with self.assertRaises(ValueError):
            self.recognizer(l2="reuse2")

    def test_palette_ops_options(self):
        # "v9cw14" supplies the default palette classes; v9cw and the
        # dense v8 stay selectable, and the old palette= option still works.
        self.assertEqual(self.recognizer().palette_ops, frozenset(("chan", "conv7", "conv14", "stream")))
        self.assertEqual(self.recognizer(palette_ops=()).palette_ops, frozenset())
        self.assertEqual(self.recognizer(palette=8).palette_ops, frozenset())
        for bad in (dict(palette_ops=["conv9"]), dict(palette_ops=["stream"]),
                    dict(palette_ops=["chan"], palette=8)):
            with self.assertRaises(ValueError):
                self.recognizer(**bad)
        r = self.recognizer(palette_ops=["chan", "conv14"])
        self.assertEqual(r.palette_mode("b3:prelu:mix", (28, 28), 1), "exact")
        self.assertEqual(r.palette_mode("b21:add", (7, 7), 1), "exact")
        self.assertEqual(r.palette_mode("b8:conv1", (14, 14), 1), "multistart")
        self.assertIsNone(r.palette_mode("b8:conv1", (28, 28), 1))
        self.assertIsNone(r.palette_mode("b7:conv2", (14, 14), 2))  # stride two stays dense
        self.assertIsNone(self.recognizer(palette_ops=["conv7"]).palette_mode("b3:add", (28, 28), 1))

    def test_channel_op_palettes_are_exact_and_exactly_sized(self):
        import struct
        from native_coefficients import lane_split, pack_palettized
        from routed_link import check_task_fields
        rng = np.random.default_rng(8)
        c = 40
        a = rng.standard_normal(c).astype("<f2").astype(np.float64)
        mix = np.concatenate([np.diag(a), np.diag(1 - a)], axis=1)[:, :, None, None].astype("<f2")
        b = np.zeros(c, "<f2")
        chunks, decoded = pack_palettized(mix.tobytes(), b.tobytes(), (1, 1), 2 * c, c, 8, fit="exact")
        self.assertEqual(decoded.tobytes(), mix.tobytes())
        for chunk, (_, n) in zip(chunks, lane_split(c)):
            self.assertEqual(len(chunk), -(-(512 + 2 * n + n * 2 * c) // 64) * 64)
        noisy = rng.standard_normal((32, 300, 1, 1)).astype("<f2")
        with self.assertRaises(ValueError):  # 600 distinct values in a 2-lane segment
            pack_palettized(noisy.tobytes(), bytes(64), (1, 1), 300, 32, 8, fit="exact")

        r = self.recognizer(palette_ops=["chan"])
        p = r.program(mix, b, (5, 7), 1, 1, False, "exact")
        dense = self.recognizer().program(mix, b, (5, 7), 1, 1, False)
        self.assertEqual(struct.unpack_from("<I", p, 4096 + 0x240)[0] >> 2 & 1, 1)
        with self.assertRaises(ValueError):
            link_routed([Task(p, Region("input"), Region("output"))])
        data, _ = link_routed([Task(p, Region("input"), Region("output"))], palette=True)
        ref, _ = link_routed([Task(dense, Region("input"), Region("output"))])
        x = np.zeros((2 * c, 5, 32), np.float16)
        x[:, :, :7] = rng.standard_normal((2 * c, 5, 7))
        self.assertEqual(Program(data).run(x.tobytes())[4], Program(ref).run(x.tobytes())[4])
        # One spare 64-byte block in any palettized segment is refused.
        bad = bytearray(data)
        size, = struct.unpack_from("<I", bad, 4096 + 0xb4)
        struct.pack_into("<I", bad, 4096 + 0xb4, size + 64)
        with self.assertRaises(ValueError):
            check_task_fields(bytes(bad), palette=True)

    def test_stream_tasks_stay_dense_unless_named(self):
        import struct
        w = np.zeros((512, 64, 1, 1), "<f2")
        w[np.arange(64), np.arange(64)] = 1
        b = np.zeros(512, "<f2")

        def bits(program):
            return [struct.unpack_from("<I", program, 4096 + o)[0] >> s & 1 for o, s in ((0x15c, 2), (0x240, 2))]

        self.assertEqual(bits(self.recognizer(palette_ops=["chan"]).program(w, b, (7, 7), 1, 1, False, "exact")),
                         [1, 0])
        p = self.recognizer(palette_ops=["chan", "stream"]).program(w, b, (7, 7), 1, 1, False, "exact")
        self.assertEqual(bits(p), [1, 1])
        link_routed([Task(p, Region("input"), Region("output"))], stream_mode=True, palette=True)

    def test_sparse_ops_replace_channel_palettes_where_admitted(self):
        import struct
        # Default since 2026-12-06 ("v10s"); explicit palette choices keep
        # their old programs, and sparse_ops=() gives v9cw14.
        self.assertEqual(self.recognizer().sparse_ops, frozenset(("chan",)))
        self.assertEqual(self.recognizer(sparse_ops=()).sparse_ops, frozenset())
        self.assertEqual(self.recognizer(palette_ops=()).sparse_ops, frozenset())
        self.assertEqual(self.recognizer(palette=8).sparse_ops, frozenset())
        with self.assertRaises(ValueError):
            self.recognizer(sparse_ops=["conv7"])
        r = self.recognizer(sparse_ops=["chan"])
        self.assertEqual(r.palette_ops, frozenset(("chan", "conv7", "conv14", "stream")))
        c = 64
        a = np.linspace(-0.5, 1.5, c)
        mix = np.concatenate([np.diag(a), np.diag(1 - a)], axis=1)[:, :, None, None].astype("<f2")

        def bits(p):
            return [struct.unpack_from("<I", p, 4096 + o)[0] >> s & 1 for o, s in ((0x240, 2), (0x240, 8), (0x2c, 5))]

        p = r.program(mix, np.zeros(c, "<f2"), (14, 14), 1, 1, False, "exact", True)
        self.assertEqual(bits(p), [0, 1, 1])
        self.assertEqual(bits(r.program(mix, np.zeros(c, "<f2"), (14, 14), 1, 1, False, "exact")), [1, 0, 0])
        # A ones-plane writer (65 lanes) keeps its exact palette.
        ones = np.concatenate([mix, np.zeros((1, 2 * c, 1, 1), "<f2")])
        self.assertEqual(bits(r.program(ones, np.append(np.zeros(c), 1).astype("<f2"), (14, 14), 1, 1, False,
                                        "exact", True)), [1, 0, 0])
        data, _ = link_routed([Task(p, Region("input"), Region("output"))], sparse=True)
        ref, _ = link_routed([Task(self.recognizer(palette_ops=()).program(mix, np.zeros(c, "<f2"), (14, 14), 1, 1,
                                                                           False), Region("input"), Region("output"))])
        x = np.zeros((2 * c, 14, 32), np.float16)
        x[:, :, :14] = np.random.default_rng(11).standard_normal((2 * c, 14, 14))
        self.assertEqual(Program(data).run(x.tobytes())[4], Program(ref).run(x.tobytes())[4])

    def test_multistart_palette_is_never_worse(self):
        from native_coefficients import kmeans1d
        rng = np.random.default_rng(9)
        v = (rng.standard_t(2, 5000) * 0.01).astype(np.float16).astype(np.float64)

        def error(q):
            q = np.sort(q.astype(np.float16).astype(np.float64))
            return ((q[np.clip(np.searchsorted((q[1:] + q[:-1]) / 2, v), 0, len(q) - 1)] - v) ** 2).sum()

        self.assertLessEqual(error(kmeans1d(v, 64, starts=9)), error(kmeans1d(v, 64)))

    def test_relu_form_prelu(self):
        y = np.linspace(-3, 3, 13)
        for a in (-0.3, 0.0, 0.123, 0.9, 1.7):
            self.assertTrue(np.allclose(a * y + (1 - a) * np.maximum(y, 0), np.where(y > 0, y, a * y)))


if __name__ == "__main__":
    unittest.main()
