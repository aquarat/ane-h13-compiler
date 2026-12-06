"""Check stride-two tiling limits during code generation and after linking."""
import struct
import unittest

import numpy as np

from native_conv import narrow_stride_two_ok, spatial_program, stride_two_strip_ok
from routed_link import Region, Task, check_task_fields, link_routed

CFG = 4096 + 0x15c  # single-task program: the descriptor starts at 4096


def depthwise32(shape, rows=1):
    """Generate a narrow depthwise convolution with configurable tiling."""
    rng = np.random.default_rng(5)
    w = np.zeros((32, 32, 3, 3), np.float16)
    d = np.arange(32)
    w[d, d] = (rng.integers(-8, 9, (32, 3, 3)) / 64).astype(np.float16)
    b = (rng.integers(-16, 17, 32) / 16).astype(np.float16)
    return spatial_program(w.tobytes(), b.tobytes(), (101, 32), 2, rows, kernel=3, cin=32, cout=32,
                           shape=shape)


def dense(cin, cout, hw, stride, rows, shape, k=3):
    w = np.zeros((cout, cin, k, k), np.float16)
    return spatial_program(w.tobytes(), bytes(2 * cout), hw, stride, rows, kernel=k, cin=cin, cout=cout,
                           shape=shape)


def linked(task):
    data, _ = link_routed([Task(task, Region("input"), Region("output"))])
    return data


def with_strip(data, s):
    bad = bytearray(data)
    cfg, = struct.unpack_from("<I", bad, CFG)
    struct.pack_into("<I", bad, CFG, cfg & ~(7 << 8 | 7 << 12 | 7 << 16) | s << 8 | s << 12 | s << 16)
    return bytes(bad)


class StrideTwoStripTileTest(unittest.TestCase):
    def test_helper(self):
        self.assertFalse(stride_two_strip_ok(51, 1, 4))   # the failure
        self.assertTrue(stride_two_strip_ok(51, 1, 0))    # its passing twin
        self.assertFalse(stride_two_strip_ok(51, 1, 1))   # unmeasured class, refused
        self.assertFalse(stride_two_strip_ok(51, 8, 4))
        self.assertTrue(stride_two_strip_ok(14, 14, 4))   # one tile
        self.assertTrue(stride_two_strip_ok(40, 16, 4))   # tiles one strip tall
        self.assertTrue(stride_two_strip_ok(4, 4, 4))     # one short tile

    def test_failing_geometry_refused_per_task(self):
        with self.assertRaisesRegex(ValueError, "strip taller than a tile"):
            depthwise32(4)

    def test_failing_geometry_default_strip_refused(self):
        # shape=None keeps the w <= 32 default of strip 4: same failure.
        with self.assertRaisesRegex(ValueError, "strip taller than a tile"):
            depthwise32(None)

    def test_unmeasured_strips_refused(self):
        for s in (1, 2, 3):
            with self.subTest(shape=s), self.assertRaisesRegex(ValueError, "strip taller than a tile"):
                depthwise32(s)

    def test_strip_zero_refused_on_narrow_surface(self):
        # Narrow surfaces still require doubled staging for one-row tiles.
        with self.assertRaisesRegex(ValueError, "without doubled source staging"):
            depthwise32(0)

    def test_failing_geometry_refused_when_linked(self):
        data = linked(depthwise32(0, rows=51))
        one_row = bytearray(data)
        struct.pack_into("<I", one_row, 4096 + 0x150, 1)
        with self.assertRaisesRegex(ValueError, "task 0: stride two in 1-row tiles of a 51-row output with "
                                                "16-row strips"):
            check_task_fields(with_strip(bytes(one_row), 4))
        with self.assertRaisesRegex(ValueError, "task 0: stride two on a 32-column surface in 1-row tiles"):
            check_task_fields(bytes(one_row))

    def test_taller_tiles_on_failing_geometry(self):
        # One 51-row tile: admitted at strip 4 (one-tile envelope; not run on
        # this geometry). Several tiles on this 32-column surface: refused,
        # whatever their height (source staging not doubled).
        self.assertEqual(check_task_fields(linked(depthwise32(4, rows=51))), 1)
        with self.assertRaisesRegex(ValueError, "without doubled source staging"):
            depthwise32(4, rows=16)
        with self.assertRaisesRegex(ValueError, "strip taller than a tile"):
            depthwise32(4, rows=8)

    def test_doubled_staging_one_row_admitted(self):
        rng = np.random.default_rng(5)
        w = np.zeros((32, 32, 3, 3), np.float16)
        w[np.arange(32), np.arange(32)] = (rng.integers(-8, 9, (32, 3, 3)) / 64).astype(np.float16)
        task = spatial_program(w.tobytes(), bytes(64), (101, 32), 2, 1, kernel=3, cin=32, cout=32, shape=0,
                               double_staging=True)
        data = linked(task)
        self.assertEqual(struct.unpack_from("<I", data, 4096 + 0x214)[0], 12608)  # doubled staging result base
        self.assertEqual(check_task_fields(data), 1)
        # Only that form: 8-row tiles (strip 3) with doubled staging stay refused, and so does
        # the doubled layout with the result base put back.
        with self.assertRaisesRegex(ValueError, "without doubled source staging"):
            spatial_program(w.tobytes(), bytes(64), (101, 32), 2, 8, kernel=3, cin=32, cout=32, shape=3,
                            double_staging=True)
        single = bytearray(data)
        struct.pack_into("<I", single, 4096 + 0x214, 6288)
        with self.assertRaisesRegex(ValueError, "32-column surface"):
            check_task_fields(bytes(single))
        with self.assertRaises(ValueError):
            spatial_program(w.tobytes(), bytes(64), (201, 64), 2, 1, kernel=3, cin=32, cout=32, shape=0,
                            double_staging=True)

    def test_narrow_helper(self):
        self.assertFalse(narrow_stride_two_ok(32, 51, 1))   # narrow surface with default staging
        self.assertFalse(narrow_stride_two_ok(32, 51, 16))  # several tiles, not measured
        self.assertTrue(narrow_stride_two_ok(32, 51, 51))   # one tile
        self.assertTrue(narrow_stride_two_ok(64, 101, 1))   # wider surface
        w = np.zeros((32, 32, 3, 3), np.float16)
        task = spatial_program(w.tobytes(), bytes(64), (201, 64), 2, 1, kernel=3, cin=32, cout=32, shape=0)
        self.assertEqual(check_task_fields(linked(task)), 1)

    def test_measured_stride_two_neighbours_admitted(self):
        self.assertEqual(check_task_fields(linked(dense(128, 256, (28, 28), 2, 14, 4))), 1)
        self.assertEqual(check_task_fields(linked(dense(56, 64, (80, 80), 2, 16, 4))), 1)
        self.assertEqual(check_task_fields(linked(dense(64, 64, (7, 9), 2, 4, None))), 1)
        self.assertEqual(check_task_fields(linked(dense(64, 64, (112, 112), 2, 1, None))), 1)

    def test_stride_one_short_tiles_admitted(self):
        self.assertEqual(check_task_fields(linked(dense(64, 64, (56, 56), 1, 1, 4))), 1)
        self.assertEqual(check_task_fields(linked(dense(512, 256, (28, 28), 1, 1, 4, k=1))), 1)


if __name__ == "__main__":
    unittest.main()
