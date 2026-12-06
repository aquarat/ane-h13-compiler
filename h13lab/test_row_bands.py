"""Row bands: vertical pads and band views are
refused unless asked for, link with exact coverage checks and replay like
the whole convolution."""
import unittest

import numpy as np

from linked_replay import Program
from native_conv import align, spatial_program
from routed_link import Region, Task, link_routed

W = 24
ROW = align(2 * W, 64)


def reference(x, w, b, top=1, bottom=1):
    xp = np.pad(x.astype(np.float64), ((0, 0), (top, bottom), (1, 1)))
    oh = x.shape[1] + top + bottom - 2
    out = np.zeros((len(w), oh, W))
    for ky in range(3):
        for kx in range(3):
            out += np.tensordot(w[:, :, ky, kx].astype(np.float64), xp[:, ky:ky + oh, kx:kx + W], axes=(1, 0))
    return out + b.astype(np.float64)[:, None, None]


def planar(x):
    buf = np.zeros((x.shape[0], x.shape[1], ROW // 2), np.float16)
    buf[:, :, :W] = x
    return buf.tobytes()


class RowBandTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = rng.standard_normal((16, 24, W)).astype(np.float16)
        self.w = (rng.standard_normal((16, 16, 3, 3)) / 12).astype(np.float16)
        self.b = (rng.standard_normal(16) * 0.1).astype(np.float16)

    def conv(self, h, **kw):
        return spatial_program(self.w.tobytes(), self.b.tobytes(), (h, W), 1, 8, kernel=3, cin=16, cout=16,
                               shape=2, **kw)

    def run_tasks(self, tasks, out_rows):
        data, _ = link_routed(tasks, input_bytes=16 * 24 * ROW, output_bytes=16 * out_rows * ROW, bands=True)
        out = Program(data).run(planar(self.x))[4]
        return np.frombuffer(bytes(out), "<f2", 16 * out_rows * ROW // 2).reshape(16, out_rows, ROW // 2)[:, :, :W]

    def test_vertical_pads_refused_unless_bands(self):
        p = self.conv(24, vpad=(0, 0))
        with self.assertRaisesRegex(ValueError, "vertical pads"):
            link_routed([Task(p, Region("input"), Region("output"))])
        with self.assertRaises(ValueError):
            spatial_program(bytes(512), bytes(32), (8, W), 1, 8, kernel=1, cin=16, cout=16, vpad=(0, 0))

    def test_band_view_refused_unless_bands(self):
        p = self.conv(8, source_rows=24)
        with self.assertRaisesRegex(ValueError, "band view"):
            link_routed([Task(p, Region("input", 8 * ROW), Region("output"))], input_bytes=16 * 24 * ROW)

    def test_banded_convolution_replays_as_the_whole(self):
        tasks = [Task(self.conv(9, vpad=(1, 0), source_rows=24, result_rows=24), Region("input"), Region("output")),
                 Task(self.conv(10, vpad=(0, 0), source_rows=24, result_rows=24), Region("input", 7 * ROW),
                      Region("output", 8 * ROW)),
                 Task(self.conv(9, vpad=(0, 1), source_rows=24, result_rows=24), Region("input", 15 * ROW),
                      Region("output", 16 * ROW))]
        got = self.run_tasks(tasks, 24).astype(np.float64)
        want = reference(self.x, self.w, self.b)
        self.assertLess(np.linalg.norm(got - want) / np.linalg.norm(want), 2e-3)

    def test_vertical_pads_replay(self):
        got = self.run_tasks([Task(self.conv(24, vpad=(0, 0)), Region("input"), Region("output"))], 22)
        want = reference(self.x, self.w, self.b, 0, 0)
        self.assertLess(np.linalg.norm(got - want) / np.linalg.norm(want), 2e-3)

    def test_unwritten_band_rows_are_not_readable(self):
        one = spatial_program(bytes(2 * 16 * 16), bytes(32), (8, W), 1, 8, kernel=1, cin=16, cout=16,
                              result_rows=24)
        reader = spatial_program(bytes(2 * 16 * 16), bytes(32), (8, W), 1, 8, kernel=1, cin=16, cout=16,
                                 source_rows=24)
        # Rows 0..7 of every plane written; reading rows 0..7 is fine, rows 8..15 are not.
        ok = [Task(one, Region("input"), Region("s")), Task(reader, Region("s"), Region("output"))]
        link_routed(ok, input_bytes=16 * 8 * ROW, bands=True)
        bad = [Task(one, Region("input"), Region("s")), Task(reader, Region("s", 8 * ROW), Region("output"))]
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            link_routed(bad, input_bytes=16 * 8 * ROW, bands=True)
        # A full-height reader of the 24-row tensor is refused too.
        full = spatial_program(bytes(2 * 16 * 16), bytes(32), (24, W), 1, 8, kernel=1, cin=16, cout=16)
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            link_routed([Task(one, Region("input"), Region("s")), Task(full, Region("s"), Region("output"))],
                        input_bytes=16 * 8 * ROW, bands=True)


class FootprintTest(unittest.TestCase):
    """Check L2 placement using the staging footprint of each band."""

    def chain(self):
        rng = np.random.default_rng(4)
        w = (rng.standard_normal((32, 32, 3, 3)) / 16).astype(np.float16).tobytes()
        b = bytes(64)
        a = spatial_program(w, b, (18, 160), 1, 18, kernel=3, cin=32, cout=32, shape=2)
        c = spatial_program(w, b, (18, 160), 1, 16, kernel=3, cin=32, cout=32, shape=2, vpad=(0, 0))
        return [Task(a, Region("input"), Region("r")), Task(c, Region("r"), Region("output"))]

    def test_footprint_moves_reader_staging_and_passes_the_window(self):
        from routed_link import check_l2_window, staging_footprint
        plain, s0 = link_routed(self.chain(), resident=["r"], l2_policy="reuse1", l2_window=2, bands=True)
        data, s1 = link_routed(self.chain(), resident=["r"], l2_policy="reuse1", l2_window=2, bands=True,
                               l2_footprint=True)
        # The reader's result staging starts at 0 once its source is a region.
        self.assertEqual(staging_footprint(data, 4096 + 768)[0][0], 0)
        self.assertNotEqual(staging_footprint(plain, 4096 + 768)[0][0], 0)
        # The region sits just above the writer's source staging, not above every staging.
        self.assertLessEqual(s1["l2_regions"]["r"][0], s0["l2_regions"]["r"][0])
        check_l2_window(data)
        with self.assertRaisesRegex(ValueError, "footprint placement"):
            link_routed(self.chain(), resident="auto", l2_policy="reuse1", l2_window=2, bands=True,
                        l2_footprint=True)

    def test_window_refuses_staging_over_a_live_region(self):
        import struct
        from routed_link import check_l2_window
        data, stats = link_routed(self.chain(), resident=["r"], l2_policy="reuse1", l2_window=2, bands=True,
                                  l2_footprint=True)
        bad = bytearray(data)
        base, end = stats["l2_regions"]["r"]
        struct.pack_into("<I", bad, 4096 + 768 + 0x214, base)  # the reader's result staging over its own source
        with self.assertRaisesRegex(ValueError, "overlaps the L2 range"):
            check_l2_window(bytes(bad))


if __name__ == "__main__":
    unittest.main()
