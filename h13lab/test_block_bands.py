"""Residual-block row bands (``DetectorLowering.band_chain``) on a small synthetic block:
the banded program links with every validator, keeps y and [z | x] in L2 band regions with copies of x,
and replays byte for byte like the unbanded program, with and without the L2 model."""
import unittest

import numpy as np

from linked_detection import DetectorLowering, centre, terms
from linked_replay import Program
from native_conv import align
from routed_link import check_l2_fields, check_l2_window, link_routed

H, W, C = 40, 64, 32


class BlockBandTest(unittest.TestCase):
    def build(self, rows=None, staging=None, sparse=False, carry=False, y_only=False, ysep=False):
        low = DetectorLowering(real=True, point=True, tiling="measured", unfold160=True, wide=True)
        if staging is not None:
            low.band_staging = staging
        low.band_sparse, low.band_carry, low.band_y_only = sparse, carry, y_only
        low.in_p1 = True
        rng = np.random.default_rng(7)
        x0 = low.tensor("x0", "input", (H, W), range(C), host=True)
        s0 = low.scratch("S0", (H, W))
        x = low.tensor("x", "S0", (H, W), range(64, 64+C))
        low.emit("in", x0.key, 0, 1, s0, 64, [terms(x0, x, centre(rng.standard_normal((C, C))/4))])
        # y beside x and z in S0 (the 160 blocks), or in its own region Y (the 80 blocks' ry).
        ykey, yfirst = (low.scratch("Y", (H, W)), 0) if ysep else (s0, 128)
        y = low.tensor("y", ykey[0], (H, W), range(yfirst, yfirst+C))
        w1 = rng.standard_normal((C, C, 3, 3))/8
        low.emit("c1", s0, 64, 1, ykey, yfirst, [terms(x, y, w1)], [(y, range(C), rng.standard_normal(C)/8)],
                 relu=True)
        z = low.tensor("z", "S0", (H, W), range(64-C, 64))
        w2 = rng.standard_normal((C, C, 3, 3))/8
        low.emit("c2", ykey, yfirst, 1, s0, 64-C, [terms(y, z, w2)], [(z, range(C), rng.standard_normal(C)/8)])
        s1 = low.scratch("S1", (H, W))
        xn = low.tensor("xn", "S1", (H, W), range(64, 64+C))
        one = centre(np.eye(C))
        low.emit("c2:sum", s0, 64-C, 1, s1, 64, [terms(z, xn, one), terms(x, xn, one)], relu=True)
        out = low.tensor("out", "output", (H, W), range(C))
        low.emit("head", s1, 64, 1, ("output", 0, (H, W)), 0, [terms(xn, out, centre(np.eye(C)))])
        names = low.band_chain(("c1", "c2", "c2:sum"), rows, "t") if rows else []
        kw = dict(resident=names, l2_policy="pack", l2_window=2, l2_stride2=True, l2_footprint=True,
                  input_dependency=True) if names else {}
        data, stats = link_routed(low.tasks, bands=True, sparse=sparse, **kw)
        return low, data, stats, names

    def test_bands_replay_like_the_block(self):
        rng = np.random.default_rng(8)
        x = np.zeros((C, H, align(2*W, 64)//2), np.float16)
        x[:, :, :W] = rng.uniform(-1, 1, (C, H, W))
        _, ref, _, _ = self.build()
        want = bytes(Program(ref).run(x.tobytes())[4])
        for rows, staging, sparse, carry in ((8, None, False, False), (13, None, False, False),
                                             (16, 24 << 10, False, False), (8, None, True, False),
                                             (8, None, True, True), (13, 24 << 10, False, True)):
            low, data, stats, names = self.build(rows, staging, sparse, carry)
            labels = [i.label for i in low.info]
            # Carrying: c1 computes each y row once, and later bands start with carries of y and x.
            c1_rows = sum(i.out_hw[0] for i in low.info if i.label.startswith("c1@"))
            self.assertEqual(c1_rows == H, carry)
            self.assertEqual(any(lab.startswith("carry:c1@") for lab in labels), carry)
            self.assertEqual(any(lab.startswith("carry:copy:S0@") for lab in labels), carry)
            codings = {i.label.split("@")[0]: i.coding for i in low.info}
            # The sum and the copy (1x1, two lanes per segment) take the compressed body only when asked.
            self.assertEqual(codings["c2:sum"] == "sparse" and codings["copy:S0"] == "sparse", sparse)
            self.assertEqual(codings["c1"], "dense")
            check_l2_fields(data)
            check_l2_window(data)
            labels = [i.label for i in low.info]
            bands = -(-H//rows)
            # (Carrying, the last band may need no new y rows at all.)
            self.assertIn(sum(lab.startswith("c1@") for lab in labels), (bands, bands-1) if carry else (bands,))
            self.assertTrue(any(lab.startswith("copy:S0@") for lab in labels))
            # y and [z | x] each get a region per band; S1 (read after the chain) stays in DRAM.
            self.assertEqual(len(names), 2*bands)
            self.assertFalse(any(n.startswith("S1") for n in names))
            if staging:
                self.assertTrue(any("#" in lab for lab in labels))  # row chunks
            for l2 in (False, True):
                got = bytes(Program(data).run(x.tobytes(), l2=l2)[4])
                self.assertEqual(got, want, (rows, l2))

    def test_y_only_bands(self):
        rng = np.random.default_rng(9)
        x = np.zeros((C, H, align(2*W, 64)//2), np.float16)
        x[:, :, :W] = rng.uniform(-1, 1, (C, H, W))
        _, ref, _, _ = self.build(ysep=True)
        want = bytes(Program(ref).run(x.tobytes())[4])
        for rows, carry in ((8, False), (8, True), (13, True)):
            low, data, stats, names = self.build(rows, 48 << 10, carry=carry, y_only=True, ysep=True)
            labels = [i.label for i in low.info]
            # Only y is in L2: no copies, z and the sum stay in DRAM.
            self.assertTrue(names and all(n.startswith("Y.") for n in names))
            self.assertFalse(any(lab.startswith("copy:") for lab in labels))
            for l2 in (False, True):
                self.assertEqual(bytes(Program(data).run(x.tobytes(), l2=l2)[4]), want, (rows, carry, l2))
        # With y beside x and z in one region, y-only keeps nothing of the block in L2.
        with self.assertRaisesRegex(ValueError, "resident|region|L2"):
            low, data, stats, names = self.build(8, y_only=True)
            if not names:
                raise ValueError("no L2 region")

    def test_input_rows(self):
        low = DetectorLowering(real=True)
        from linked_detection import TaskInfo
        ti = TaskInfo("t", (40, 64), 1, (40, 64), False, 0, ("a", 0), ("b", 0), 3, 1, 1)
        w = np.ones((1, 1, 3, 3), np.float16).tobytes()
        self.assertEqual(low._band_input_rows(ti, 3, w, 0, 8), (0, 9, (1, 0)))
        self.assertEqual(low._band_input_rows(ti, 3, w, 8, 16), (7, 17, (0, 0)))
        self.assertEqual(low._band_input_rows(ti, 3, w, 32, 40), (31, 40, (0, 1)))
        two = TaskInfo("t", (40, 64), 2, (20, 32), False, 0, ("a", 0), ("b", 0), 3, 1, 1)
        self.assertEqual(low._band_input_rows(two, 3, w, 4, 8), (7, 16, (0, 0)))
        top0 = np.ones((1, 1, 3, 3), np.float16)
        top0[:, :, 0] = 0
        self.assertEqual(low._band_input_rows(two, 3, top0.tobytes(), 4, 8), (8, 16, (1, 0)))
        self.assertEqual(low._band_input_rows(ti, 1, w, 3, 9), (3, 9, None))


if __name__ == "__main__":
    unittest.main()
