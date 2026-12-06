import struct
import unittest

import numpy as np

from native_conv import spatial_program
from routed_link import Region, Task, link_routed


def conv(cin, cout, hw, k=3, rows=None):
    w = np.zeros((cout, cin, k, k), np.float16)
    return spatial_program(w.tobytes(), bytes(2 * cout), hw, 1, rows or hw[0], kernel=k, cin=cin, cout=cout)


def word(data, task, off):
    return struct.unpack_from("<I", data, 4096 + 768 * task + off)[0]


class ResidentTest(unittest.TestCase):
    def test_two_producers_one_consumer(self):
        hw = (14, 14)
        plane = 14 * 64
        a, b = conv(64, 32, hw), conv(64, 32, hw)
        c = conv(64, 16, hw, k=1)
        tasks = [Task(a, Region("input"), Region("y")), Task(b, Region("input"), Region("y", 32 * plane)),
                 Task(c, Region("y"), Region("output"))]
        # In DRAM, task 1 (an input reader) sits between y's first producer and
        # its reader, so the read order needs input_dependency (check_read_order).
        with self.assertRaisesRegex(ValueError, "dependent-read mode"):
            link_routed(tasks)
        plain, _ = link_routed(tasks, input_dependency=True)
        data, stats = link_routed(tasks, resident=["y"])
        base, end = stats["l2_regions"]["y"]
        pitch = 64 * 32 + 32
        self.assertEqual(end - base, pitch * 14)
        for i in (0, 1):
            self.assertEqual(word(data, i, 0x258) & 1, 0)
            self.assertEqual(word(data, i, 0x20) >> 17 & 1, 0)
            self.assertEqual(word(data, i, 0x210) & 3, 0)
            self.assertEqual(word(data, i, 0x214), base + 32 * 32 * i)
            self.assertEqual(word(data, i, 0x21c), pitch)
        self.assertEqual(word(data, 2, 0x16c) & 1, 0)
        self.assertEqual(word(data, 2, 0x20) >> 5 & 1, 0)
        # Every reader immediately following its writer needs Dependent 1.
        self.assertEqual(word(data, 2, 0x1e4) & 15, 4)
        self.assertEqual(word(data, 2, 0x1e8), base)
        self.assertEqual(word(data, 2, 0x1f0), pitch)
        self.assertGreaterEqual(base, max(word(plain, i, 0x214) + word(plain, i, 0x21c) * 14 for i in range(3)))

    def test_reuse_policy_shares_ranges_and_sets_dependent(self):
        hw = (14, 14)
        p = conv(64, 64, hw)
        names = ["input", "a", "b", "c", "d", "output"]
        tasks = [Task(p, Region(names[i]), Region(names[i + 1])) for i in range(5)]
        _, unique = link_routed(tasks, resident="auto")
        self.assertEqual(len({b for b, e in unique["l2_regions"].values()}), 4)
        with self.assertRaises(ValueError):
            # Immediate reads cannot use Dependent 0 even in a reused range.
            link_routed(tasks, resident="auto", l2_policy="reuse0")
        for policy, dep in (("reuse1", 1),):
            data, stats = link_routed(tasks, resident="auto", l2_policy=policy)
            r = stats["l2_regions"]
            # a (tasks 0-1) and c (2-3) may not share (adjacent lifetimes); a and d (3-4) may.
            self.assertNotEqual(r["a"][0], r["b"][0])
            self.assertNotEqual(r["a"][0], r["c"][0])
            self.assertEqual(r["a"][0], r["d"][0])
            for i in range(1, 5):
                self.assertEqual(word(data, i, 0x1e4) >> 2 & 3, dep)

    def test_partial_tiles_are_refused(self):
        hw = (56, 56)
        tasks = [Task(conv(16, 16, hw, rows=8), Region("input"), Region("y")),
                 Task(conv(16, 16, hw, rows=8), Region("y"), Region("output"))]
        with self.assertRaises(ValueError):
            link_routed(tasks, resident=["y"])
        data, stats = link_routed(tasks, resident="auto")
        self.assertNotIn("l2_regions", stats)

    def test_probe_window_and_stride_two(self):
        # A staging window places a region
        # above its neighbours' staging only; stride-two users are admitted
        # only when asked for.
        big, small = conv(256, 256, (14, 14), k=1), conv(64, 64, (14, 14))
        names = ["input", "a", "b", "c", "d", "output"]
        progs = [big, small, small, small, small]
        tasks = [Task(progs[i], Region(names[i]), Region(names[i + 1])) for i in range(5)]
        _, whole = link_routed(tasks, resident=["d"], l2_policy="reuse1")
        _, near = link_routed(tasks, resident=["d"], l2_policy="reuse1", l2_window=2)
        self.assertLess(near["l2_regions"]["d"][0], whole["l2_regions"]["d"][0])
        with self.assertRaises(ValueError):
            link_routed(tasks, resident=["d"], l2_window=2)  # needs a reuse policy
        w = np.zeros((64, 64, 3, 3), np.float16)
        s2 = spatial_program(w.tobytes(), bytes(128), (14, 14), 2, 7, kernel=3, cin=64, cout=64)
        tasks = [Task(small, Region("input"), Region("y")), Task(s2, Region("y"), Region("output"))]
        with self.assertRaises(ValueError):
            link_routed(tasks, resident=["y"], l2_policy="reuse1")
        data, stats = link_routed(tasks, resident=["y"], l2_policy="reuse1", l2_stride2=True)
        self.assertEqual(word(data, 1, 0x1e8), stats["l2_regions"]["y"][0])
        self.assertEqual(word(data, 1, 0x1e4) >> 2 & 3, 1)


def patched(data, offset, value, task=0):
    bad = bytearray(data)
    struct.pack_into("<I", bad, 4096 + 768 * task + offset, value)
    return bytes(bad)


class L2RuleTest(unittest.TestCase):
    """Recheck the L2 rules on the linked program."""

    def setUp(self):
        p = conv(64, 64, (14, 14))
        names = ["input", "a", "b", "c", "d", "output"]
        self.tasks = [Task(p, Region(names[i]), Region(names[i + 1])) for i in range(5)]

    def test_dependent_one_on_reused_ranges(self):
        from routed_link import check_l2_fields
        data, stats = link_routed(self.tasks, resident="auto", l2_policy="reuse1")
        self.assertEqual(stats["l2_regions"]["a"][0], stats["l2_regions"]["d"][0])
        for dep in (0, 2):
            with self.assertRaisesRegex(ValueError, f"Dependent {dep}"):
                check_l2_fields(patched(data, 0x1e4, word(data, 4, 0x1e4) & ~12 | dep << 2, task=4))
        # An unshared range has the same immediate-reader dependency.
        unique, _ = link_routed(self.tasks, resident="auto")
        self.assertEqual(word(unique, 4, 0x1e4) >> 2 & 3, 1)
        check_l2_fields(unique)
        for dep in (0, 2):
            with self.assertRaisesRegex(ValueError, f"Dependent {dep}"):
                check_l2_fields(patched(unique, 0x1e4, word(unique, 4, 0x1e4) & ~12 | dep << 2, task=4))

    def test_l2_extent_and_tiles(self):
        from routed_link import check_l2_fields
        data, _ = link_routed(self.tasks, resident="auto", l2_policy="reuse1")
        with self.assertRaisesRegex(ValueError, "furthest measured"):
            check_l2_fields(patched(data, 0x1e8, 0x1CA000, task=2))
        with self.assertRaisesRegex(ValueError, "whole"):
            check_l2_fields(patched(data, 0x150, 7, task=2))

    def test_staging_window_two_only(self):
        with self.assertRaisesRegex(ValueError, "W >= 2"):
            link_routed(self.tasks, resident="auto", l2_policy="reuse1", l2_window=1)
        link_routed(self.tasks, resident="auto", l2_policy="reuse1", l2_window=2)


if __name__ == "__main__":
    unittest.main()
