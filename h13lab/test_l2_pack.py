"""L2 placement by search (``routed_link.pack_l2``, ``l2_policy="pack"``)."""
import unittest

import numpy as np

from native_conv import spatial_program
from routed_link import (L2_PROBE_LIMIT, Region, Task, check_l2_fields, check_l2_window, link_routed,
                         pack_l2)


def conflicts(a, b):
    """The separation rule: regions may share bytes only when one's first
    write is at least two tasks after the other's last read."""
    return a[1]-1 <= b[2] and b[1] <= a[2]+1


def check(items, placed, limit):
    for name, first, last, size, floor in items:
        base = placed[name]
        assert base >= floor and base+size <= limit and base % 256 == 0, name
    for a in items:
        for b in items:
            if a[0] < b[0] and conflicts(a, b):
                pa, pb = placed[a[0]], placed[b[0]]
                assert pa+a[3] <= pb or pb+b[3] <= pa, (a[0], b[0])


def first_fit(items, limit):
    placed = {}
    for it in sorted(items, key=lambda r: (r[1], -r[3], r[0])):
        pos = -(-it[4]//256)*256
        for b, e in sorted((placed[o[0]], placed[o[0]]+o[3]) for o in items if o[0] in placed and conflicts(o, it)):
            if pos+it[3] <= b:
                break
            pos = max(pos, -(-e//256)*256)
        if pos+it[3] > limit:
            return None
        placed[it[0]] = pos
    return placed


class PackTest(unittest.TestCase):
    def test_fits_where_first_fit_fails(self):
        # First fit puts d just above a, which leaves c no room; packing moves d to the top.
        items = [("a", 0, 3, 512, 0), ("b", 1, 2, 256, 0), ("c", 5, 8, 768, 0), ("d", 4, 6, 256, 0)]
        self.assertIsNone(first_fit(items, 1024))
        placed = pack_l2(items, 1024)
        check(items, placed, 1024)

    def test_separation_floor_limit_and_refusal(self):
        rng = np.random.default_rng(5)
        for trial in range(200):
            items = []
            for k in range(12):
                first = int(rng.integers(0, 30))
                items.append((f"r{k}", first, first+int(rng.integers(0, 4)), int(rng.integers(1, 40))*256,
                              int(rng.integers(0, 8))*100))
            limit = int(rng.integers(20, 120))*256
            try:
                placed = pack_l2(items, limit)
            except ValueError as e:
                self.assertRegex(str(e), "no L2 placement|gave up")
                # First fit's choices are packing's first choices: it cannot succeed either.
                self.assertIsNone(first_fit(items, limit))
                continue
            check(items, placed, limit)
            self.assertEqual(placed, pack_l2(list(reversed(items)), limit))  # deterministic

    def test_regions_two_tasks_apart_may_share(self):
        items = [("a", 0, 1, 512, 0), ("b", 3, 4, 512, 0)]
        self.assertEqual(pack_l2(items, 512), {"a": 0, "b": 0})
        with self.assertRaisesRegex(ValueError, "no L2 placement"):
            pack_l2([("a", 0, 1, 512, 0), ("b", 2, 3, 512, 0)], 512)

    def test_linked_chain_with_pack(self):
        rng = np.random.default_rng(4)
        w = (rng.standard_normal((32, 32, 3, 3)) / 16).astype(np.float16).tobytes()
        b = bytes(64)
        a = spatial_program(w, b, (18, 160), 1, 18, kernel=3, cin=32, cout=32, shape=2)
        c = spatial_program(w, b, (18, 160), 1, 16, kernel=3, cin=32, cout=32, shape=2, vpad=(0, 0))
        tasks = [Task(a, Region("input"), Region("r")), Task(c, Region("r"), Region("output"))]
        ref, s0 = link_routed(tasks, resident=["r"], l2_policy="reuse1", l2_window=2, bands=True, l2_footprint=True)
        data, s1 = link_routed(tasks, resident=["r"], l2_policy="pack", l2_window=2, bands=True, l2_footprint=True)
        # One region: packing places it where first fit does.
        self.assertEqual(data, ref)
        self.assertEqual(s1["l2_regions"], s0["l2_regions"])
        check_l2_fields(data)
        check_l2_window(data)
        with self.assertRaisesRegex(ValueError, "pack placement needs"):
            link_routed(tasks, resident=["r"], l2_policy="pack", bands=True)
        self.assertLessEqual(s1["l2_regions"]["r"][1], L2_PROBE_LIMIT)


if __name__ == "__main__":
    unittest.main()
