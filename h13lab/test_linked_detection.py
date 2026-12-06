import os
import struct
import unittest

import numpy as np

from linked_detection import DetectorLowering, average_1x1, centre, channel_op, coarse, plane_bytes, terms
from linked_detector_host import DetectorGlue, planes_view, scatter
from linked_replay import Program, conv
from native_coefficients import pack_palettized
from native_conv import spatial_program
from routed_link import COEFFICIENT_HINT, INPUT_HINT, Region, Task, link_routed


def fine_conv(x, w, stride, pad):
    c, h, wd = x.shape
    k = w.shape[-1]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    oh, ow = (h+2*pad-k)//stride+1, (wd+2*pad-k)//stride+1
    out = np.zeros((len(w), oh, ow))
    for ky in range(k):
        for kx in range(k):
            patch = xp[:, ky:ky+stride*(oh-1)+1:stride, kx:kx+stride*(ow-1)+1:stride]
            out += np.einsum("oc,chw->ohw", w[:, :, ky, kx], patch)
    return out


def s2d(x, f):
    c, h, w = x.shape
    return x.reshape(c, h//f, f, w//f, f).transpose(2, 4, 0, 1, 3).reshape(f*f*c, h//f, w//f)


class CoarseTest(unittest.TestCase):
    rng = np.random.default_rng(5)

    def check(self, c, co, n, stride, fi, fo, S, k=3):
        x = self.rng.standard_normal((c, n, n))
        w = self.rng.standard_normal((co, c, k, k))
        fine = fine_conv(x, w, stride, k//2)
        wc = coarse(w, stride, k//2, fi, fo, S)
        got = fine_conv(s2d(x, fi), wc, S, 1)
        np.testing.assert_allclose(got, s2d(fine, fo), atol=1e-9)

    def test_stride_two_input_phases(self):
        self.check(3, 5, 16, 2, 4, 2, 1)

    def test_stride_one_phases(self):
        self.check(4, 3, 12, 1, 2, 2, 1)

    def test_normal_forms_and_point_kernels(self):
        self.check(4, 3, 10, 2, 1, 1, 2)
        self.check(4, 3, 10, 1, 2, 2, 1, k=1)

    def test_rejects_grid_change(self):
        with self.assertRaisesRegex(ValueError, "coarse grid"):
            coarse(np.zeros((1, 1, 3, 3)), 1, 1, 2, 1, 1)

    def test_average_pool_then_point_conv(self):
        x = self.rng.standard_normal((4, 8, 8))
        w = self.rng.standard_normal((3, 4, 1, 1))
        pooled = x.reshape(4, 4, 2, 4, 2).mean(axis=(2, 4))
        np.testing.assert_allclose(fine_conv(x, average_1x1(w), 2, 1), fine_conv(pooled, w, 1, 0), atol=1e-12)


class PiecewiseSigmoidTest(unittest.TestCase):
    def test_clamped_ramps(self):
        knots = np.arange(-8.0, 8.5, 0.5)
        values = 1/(1+np.exp(-knots))
        s = np.linspace(-14, 14, 20001)
        z = 2*s[:, None]-2*knots[None, :32]
        f = values[0]+(np.diff(values)*(np.maximum(z, 0)-np.maximum(z-1, 0))).sum(axis=1)
        self.assertLess(np.abs(f-1/(1+np.exp(-s))).max(), 0.004)


class PackedLinkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(9)
        cls.w = [(rng.integers(-2, 3, (128, 128, 3, 3))/64).astype("<f2") for _ in range(3)]
        cls.b = [(rng.integers(-2, 3, 128)/16).astype("<f2") for _ in range(3)]
        cls.a = spatial_program(cls.w[0].tobytes(), cls.b[0].tobytes(), (4, 8), 1, 4)
        cls.s = spatial_program(cls.w[1].tobytes(), cls.b[1].tobytes(), (4, 8), 2, 2, True)
        cls.c = spatial_program(cls.w[2].tobytes(), cls.b[2].tobytes(), (2, 4), 1, 2)

    def tasks(self):
        return [Task(self.a, Region("input"), Region("s")),
                Task(self.s, Region("s"), Region("output")),
                Task(self.c, Region("input", 128*plane_bytes((4, 8))), Region("output", 128*plane_bytes((2, 4))))]

    def link(self, **kw):
        args = dict(input_bytes=128*plane_bytes((4, 8))+128*plane_bytes((2, 4)),
                    output_bytes=256*plane_bytes((2, 4)), cache_hints=True)
        args.update(kw)
        return link_routed(self.tasks(), **args)

    def test_header_and_offsets(self):
        data, stats = self.link()
        word = lambda i, r: struct.unpack_from("<I", data, 4096+768*i+r)[0]
        self.assertEqual(struct.unpack_from("<I", data, 60)[0], 3)  # 49152 input bytes
        self.assertEqual(struct.unpack_from("<I", data, 56)[0], 2)  # 32768 output bytes
        self.assertEqual(word(2, 0x174), 128*plane_bytes((4, 8)))
        self.assertEqual(word(2, 0x25c), 128*plane_bytes((2, 4)))
        for i in range(3):
            self.assertEqual(word(i, 0x16c) & INPUT_HINT, INPUT_HINT)
            for j in range(16):
                self.assertEqual(word(i, 0x34+4*j) & COEFFICIENT_HINT, COEFFICIENT_HINT)
        self.assertIn("s", stats["scratch_offsets"])

    def test_input_dependency_on_later_input_readers(self):
        mode = lambda data, i: struct.unpack_from("<I", data, 4096+768*i+0x16c)[0] >> 16 & 15
        plain, _ = self.link()
        data, stats = self.link(input_dependency=True)
        self.assertEqual([mode(plain, i) for i in range(3)], [0, 5, 0])
        self.assertEqual([mode(data, i) for i in range(3)], [0, 5, 5])
        self.assertTrue(stats["input_dependency"])

    def test_default_link_has_no_hints(self):
        data, _ = link_routed(self.tasks()[:2])
        self.assertFalse(struct.unpack_from("<I", data, 4096+0x16c)[0] & INPUT_HINT)

    def test_rejects_overrun_and_gaps(self):
        with self.assertRaisesRegex(ValueError, "packed external input"):
            self.link(input_bytes=128*plane_bytes((4, 8)))
        with self.assertRaisesRegex(ValueError, "packed external output"):
            self.link(output_bytes=128*plane_bytes((2, 4)))
        gap = self.tasks()
        gap[2] = Task(self.c, gap[2].source, Region("output", 192*plane_bytes((2, 4))))
        with self.assertRaisesRegex(ValueError, "packed external output"):
            link_routed(gap, input_bytes=49152, output_bytes=320*plane_bytes((2, 4)))

    def test_replay_matches_direct_arithmetic(self):
        data, _ = self.link()
        rng = np.random.default_rng(3)
        xa = (rng.integers(-4, 5, (128, 4, 8))/8).astype("<f2")
        xc = (rng.integers(-4, 5, (128, 2, 4))/8).astype("<f2")
        inp = np.zeros(49152//2, "<f2")
        scatter(inp, dict(hw=[4, 8], base=0, planes=list(range(128))), xa)
        scatter(inp, dict(hw=[2, 4], base=128*plane_bytes((4, 8)), planes=list(range(128))), xc)
        out = np.frombuffer(bytes(Program(data).run(inp.tobytes())[4]), "<f2")
        f = lambda i: self.w[i].astype("f4")
        first = conv(xa, f(0), self.b[0], 1, False)
        expect1 = conv(first, f(1), self.b[1], 2, True)
        expect2 = conv(xc, f(2), self.b[2], 1, False)
        got1 = planes_view(out, dict(hw=[2, 4], base=0, planes=list(range(128))))
        got2 = planes_view(out, dict(hw=[2, 4], base=128*plane_bytes((2, 4)), planes=list(range(128))))
        np.testing.assert_array_equal(got1, expect1)
        np.testing.assert_array_equal(got2, expect2)
        ref = fine_conv(fine_conv(xa.astype("f8"), self.w[0].astype("f8"), 1, 1)
                        + self.b[0][:, None, None], self.w[1].astype("f8"), 2, 1)
        ref = np.maximum(ref+self.b[1][:, None, None], 0)
        np.testing.assert_allclose(got1, ref, rtol=2e-3, atol=2e-3)


class HostGlueTest(unittest.TestCase):
    def layout(self):
        p1 = dict(input=dict(hw=[160, 160], base=0, form=4, channels=3, planes=list(range(48))),
                  input_bytes=128*plane_bytes((160, 160)),
                  outputs={"a": dict(hw=[20, 20], base=0, planes=[3, 1])})
        p2 = dict(inputs={"a": dict(source="a", upsample=1, hw=[20, 20], base=64, planes=[0, 1]),
                          "up(a)": dict(source="a", upsample=2, hw=[40, 40], base=4*plane_bytes((20, 20)),
                                        planes=[5, 2])},
                  input_bytes=16*plane_bytes((40, 40)),
                  outputs={"s": dict(hw=[2, 3], base=0, planes=[0, 1], cols=1),
                           "b": dict(hw=[2, 3], base=0, planes=list(range(2, 10)), cols=4)})
        return dict(programs=[p1, p2])

    def test_space_to_depth_input(self):
        g = DetectorGlue(self.layout())
        x = np.random.default_rng(1).standard_normal((1, 3, 640, 640)).astype(np.float32)
        buf = g.pack_input(x)
        v = planes_view(buf, g.p1["input"])
        half = x[0].astype(np.float16)
        for py, px, c in ((0, 0, 0), (1, 3, 2), (3, 2, 1)):
            np.testing.assert_array_equal(v[(py*4+px)*3+c], half[c, py::4, px::4])

    def test_bridge_upsamples_by_copy(self):
        g = DetectorGlue(self.layout())
        out1 = np.zeros(8*plane_bytes((20, 20))//2, np.float16)
        a = np.random.default_rng(2).standard_normal((2, 20, 20)).astype(np.float16)
        scatter(out1, g.p1["outputs"]["a"], a)
        x2 = g.bridge(out1)
        np.testing.assert_array_equal(planes_view(x2, g.p2["inputs"]["a"]), a)
        up = planes_view(x2, g.p2["inputs"]["up(a)"])
        np.testing.assert_array_equal(up[:, 7, 9], a[:, 3, 4])
        np.testing.assert_array_equal(up, a.repeat(2, 1).repeat(2, 2))

    def test_heads_follow_onnx_transpose_reshape(self):
        g = DetectorGlue(self.layout())
        out = np.zeros(10*plane_bytes((2, 3))//2, np.float16)
        v = np.arange(10*6, dtype=np.float16).reshape(10, 2, 3)
        scatter(out, dict(hw=[2, 3], base=0, planes=list(range(10))), v)
        heads = g.heads(out)
        nchw = v[None, 2:10]  # [1,8,H,W] -> Transpose(2,3,0,1) -> Reshape(-1,4)
        np.testing.assert_array_equal(heads["b"], nchw.transpose(2, 3, 0, 1).reshape(-1, 4))
        np.testing.assert_array_equal(heads["s"], v[None, :2].transpose(2, 3, 0, 1).reshape(-1, 1))
        self.assertEqual(heads["s"].dtype, np.float32)


class PlacementTest(unittest.TestCase):
    def test_reading_a_cleared_plane_is_rejected(self):
        low = DetectorLowering()
        hw = (2, 2)
        x = low.tensor("x", "input", hw, range(4), host=True)
        s = ("s", 0, hw)
        y = low.tensor("y", "s", hw, range(64, 68))
        low.emit("y", x.key, 0, 1, s, 0, [terms(x, y, centre(np.eye(4)))])
        z = low.tensor("z", "s", hw, range(4))
        # z's 128-plane write starts at 0 and clears y's planes 64..67.
        low.emit("z", x.key, 0, 1, s, 0, [terms(x, z, centre(np.eye(4)))])
        out = low.tensor("o", "output", hw, range(4))
        with self.assertRaisesRegex(ValueError, "holds"):
            low.emit("o", s, 0, 1, out.key, 0, [terms(y, out, centre(np.eye(4)))])

    def test_unassigned_output_lane_must_be_zero(self):
        low = DetectorLowering()
        hw = (2, 2)
        x = low.tensor("x", "input", hw, range(4), host=True)
        y = low.tensor("y", "s", hw, range(4))
        with self.assertRaisesRegex(ValueError, "without a term"):
            low.emit("y", x.key, 0, 1, ("s", 0, hw), 0, [terms(x, y, centre(np.eye(4)), dst_idx=range(4))],
                     [(y, [0], [1.0]), (low.tensor("q", "s", hw, [9]), [0], [1.0])])


class CodingOptionsTest(unittest.TestCase):
    """Coefficient encodings and L2 placement options on detector tasks."""
    hw = (20, 20)

    def test_channel_op_labels(self):
        for label in ("maxpool-l1g0", "maxpool-l2h1", "maxpool-l3", "maxpool-l3w0", "290:sum", "311:sum",
                      "311:sum-hi", "321:sum-lo", "359g0:sum1", "422a", "422b"):
            self.assertTrue(channel_op(label), label)
        for label in ("277", "290", "311:z", "311:z-hi", "423", "441+442+444", "441:sigmoid", "441:ramps",
                      "359g0:p1", "380"):
            self.assertFalse(channel_op(label), label)

    def test_defaults_and_refusals(self):
        low = DetectorLowering()
        self.assertEqual(low.options(), {})
        self.assertEqual(low.link_options(), dict(resident=(), l2_policy="unique", palette=False, sparse=False,
                                                  l2_window=None, l2_stride2=False))
        for bad in (dict(real=True, palette_ops=["conv7"]), dict(real=True, sparse_ops=["conv20"]),
                    dict(palette_ops=["chan"]), dict(sparse_ops=["chan"]),
                    dict(real=True, l2_window=2), dict(real=True, resident="auto", l2_window=2),
                    dict(real=True, resident="auto", l2="unique", l2_stride2=True)):
            with self.assertRaises(ValueError):
                DetectorLowering(**bad)
        low = DetectorLowering(real=True, resident="auto", l2="reuse1", l2_window=2, l2_stride2=True,
                               sparse_ops=["chan"], palette_ops=["chan", "conv20"])
        self.assertEqual(low.options(), dict(palette_ops=["chan", "conv20"], sparse_ops=["chan"], l2_window=2,
                                             l2_stride2=True))
        self.assertEqual(low.link_options(), dict(resident="auto", l2_policy="reuse1", palette=True, sparse=True,
                                                  l2_window=2, l2_stride2=True))

    def test_kit_configurations(self):
        from linked_detection import KIT_D7, KIT_D10B6, KIT_D10B7P, KIT_DEFAULT
        self.assertEqual(KIT_DEFAULT, KIT_D10B7P)
        self.assertEqual(KIT_D10B7P, dict(KIT_D7, bands=7, band_l2="pack"))
        self.assertEqual(KIT_D10B6, dict(KIT_D7, bands=6))
        self.assertEqual(DetectorLowering(**KIT_D7).options(), {})
        self.assertEqual(DetectorLowering(**KIT_D10B6).options(), {"bands": 6})
        self.assertEqual(DetectorLowering(**KIT_DEFAULT).options(), {"bands": 7, "band_l2": "pack"})
        for bad in (dict(KIT_D7, bands=0), dict(KIT_D7, bands=6, stem="phase"), dict(KIT_D7, bands=6, resident="auto"),
                    dict(KIT_D7, bands=6, sparse_ops=["chan"])):
            with self.assertRaises(ValueError):
                DetectorLowering(**bad)

    def test_always_on_kit(self):
        from linked_detection import KIT_ALWAYS_ON_BOOT, KIT_D7, KIT_D10FSCI
        self.assertIs(KIT_ALWAYS_ON_BOOT, KIT_D10FSCI)
        self.assertEqual(DetectorLowering(**KIT_D10FSCI).options(), dict(
            bands=7, band_l2="pack", block_bands={"b160": 12, "b40": 40, "b80": 16, "e40": 10, "e80": 8},
            band_staging=196608, band_sparse=True, band_carry=True, band_copy_in=True))
        for bad in (dict(KIT_D7, block_bands={"b80": 16}), dict(KIT_D10FSCI, band_l2="reuse1"),
                    dict(KIT_D10FSCI, block_bands={"b999": 4}), dict(KIT_D7, band_carry=True)):
            with self.assertRaises(ValueError):
                DetectorLowering(**bad)

    def test_coding_choice(self):
        low = DetectorLowering(real=True, sparse_ops=["chan"], palette_ops=["chan", "conv20"])
        self.assertEqual(low.coding("290:sum", 1, 1, 112, 64, (160, 160)), "sparse")
        self.assertEqual(low.coding("290:sum", 1, 1, 112, 56, (160, 160)), "exact")   # not whole 16-lane groups
        self.assertEqual(low.coding("290:sum", 1, 3, 112, 64, (160, 160)), "exact")   # 3x3 kernel
        self.assertIsNone(low.coding("maxpool-l1g0", 2, 3, 16, 64, (160, 160)))       # stride two stays dense
        self.assertEqual(low.coding("366", 1, 3, 224, 224, (20, 20)), "multistart-zero")
        self.assertIsNone(low.coding("287", 1, 3, 56, 64, (160, 160)))
        self.assertIsNone(low.coding("356", 2, 3, 88, 224, (20, 20)))
        self.assertIsNone(DetectorLowering(real=True).coding("290:sum", 1, 1, 112, 64, (160, 160)))

    def build(self, **options):
        """x (input) -conv 3x3-> y (scratch) -1x1 copy (a channel op)-> output."""
        rng = np.random.default_rng(11)
        low = DetectorLowering(real=True, point=True, **options)
        low.in_p1 = True
        hw = self.hw
        x = low.tensor("x", "input", hw, range(24), host=True)
        y = low.tensor("y", "s", hw, range(32))
        w = rng.standard_normal((32, 24, 3, 3))/8
        w[:, 20:] = 0                                   # unused inputs inside the window
        w[5, :, 0, 0] = 0
        low.emit("c", x.key, 0, 1, ("s", 0, hw), 0, [terms(x, y, w)], [(y, range(32), rng.standard_normal(32))])
        out = low.tensor("o", "output", hw, range(32))
        low.emit("c:sum", ("s", 0, hw), 0, 1, out.key, 0, [terms(y, out, centre(np.eye(32)))], relu=True)
        program, _ = link_routed(low.tasks, input_bytes=24*plane_bytes(hw), output_bytes=128*plane_bytes(hw),
                                 cache_hints=True, **low.link_options())
        inp = np.zeros(24*plane_bytes(hw)//2, "<f2")
        scatter(inp, dict(hw=list(hw), base=0, planes=list(range(24))),
                rng.standard_normal((24, *hw)).astype(np.float16))
        result = np.frombuffer(bytes(Program(program).run(inp.tobytes())[4]), "<f2")
        return low, program, result

    def test_sparse_and_exact_palettes_replay_like_dense(self):
        _, dense, ref = self.build()
        low, prog, got = self.build(sparse_ops=["chan"])
        self.assertEqual([i.coding for i in low.info], ["dense", "sparse"])
        np.testing.assert_array_equal(got, ref)
        self.assertNotEqual(prog, dense)
        low, prog, got = self.build(palette_ops=["chan"])
        self.assertEqual([i.coding for i in low.info], ["dense", "exact"])
        np.testing.assert_array_equal(got, ref)

    def test_convolution_palettes_keep_exact_zeros(self):
        _, _, ref = self.build()
        low, prog, got = self.build(sparse_ops=["chan"], palette_ops=["conv20"])
        self.assertEqual([i.coding for i in low.info], ["multistart-zero", "sparse"])
        p = Program(prog)
        (_, first), = [t for t in p.tasks() if t[0] == 0]
        w, _ = p.weights(first, 1, 3)
        dense = Program(spatial_program(*(x.tobytes() for x in self.dense_conv()), self.hw, 1, 20,
                                        cin=20, cout=32)).weights(0, 1, 3)[0]
        self.assertFalse(w[dense == 0].any())           # zero weights stay exactly zero
        self.assertLess(np.abs(w-dense).max(), 0.02)
        err = np.linalg.norm(got.astype(np.float64)-ref)/np.linalg.norm(ref.astype(np.float64))
        self.assertLess(err, 0.02)

    def dense_conv(self):
        rng = np.random.default_rng(11)
        w = rng.standard_normal((32, 24, 3, 3))/8
        w[:, 20:] = 0
        w[5, :, 0, 0] = 0
        b = rng.standard_normal(32)
        return w[:, :20].astype("<f2"), b.astype("<f2")

    def test_multistart_zero_palette(self):
        rng = np.random.default_rng(4)
        w = rng.standard_normal((32, 40, 3, 3))
        w[rng.random(w.shape) < 0.3] = 0
        w16, b16 = w.astype("<f2"), rng.standard_normal(32).astype("<f2")
        chunks, decoded = pack_palettized(w16.tobytes(), b16.tobytes(), (3, 3), 40, 32, 8, fit="multistart-zero")
        self.assertFalse(decoded[w16 == 0].any())
        self.assertTrue(all(len(c) == -(-(512+2*2+2*40*9)//64)*64 for c in chunks))
        self.assertLess(np.abs(decoded.astype(np.float64)-w16).max(), 0.05)
        zero = np.zeros((32, 4, 1, 1), "<f2")
        _, decoded = pack_palettized(zero.tobytes(), b16.tobytes(), (1, 1), 4, 32, 8, fit="multistart-zero")
        self.assertFalse(decoded.any())

    def test_l2_window_and_stride_two_reach_the_linker(self):
        low = DetectorLowering(real=True, point=True, resident="auto", l2="reuse1", l2_window=2, l2_stride2=True)
        low.in_p1 = True
        hw = (14, 14)
        x = low.tensor("x", "input", hw, range(32), host=True)
        y = low.tensor("y", "s", hw, range(32))
        eye = centre(np.eye(32))
        low.emit("a", x.key, 0, 1, ("s", 0, hw), 0, [terms(x, y, eye)])
        out = low.tensor("o", "output", (7, 7), range(32))
        low.emit("b", ("s", 0, hw), 0, 2, out.key, 0, [terms(y, out, eye)])
        _, stats = link_routed(low.tasks, input_bytes=32*plane_bytes(hw), output_bytes=128*plane_bytes((7, 7)),
                               cache_hints=True, **low.link_options())
        self.assertIn("s", stats["l2_regions"])          # the stride-two reader admits the region
        plain = DetectorLowering(real=True, point=True, resident="auto", l2="reuse1")
        _, stats = link_routed(low.tasks, input_bytes=32*plane_bytes(hw), output_bytes=128*plane_bytes((7, 7)),
                               cache_hints=True, **plain.link_options())
        self.assertNotIn("s", stats.get("l2_regions", {}))


@unittest.skipUnless(os.getenv("DETECTOR_ONNX"), "set DETECTOR_ONNX to the public SCRFD-10G model to rebuild the kits")
class DetectorKitRebuild(unittest.TestCase):
    """The measured kits rebuild byte for byte (sha256 prefixes of program 1 and program 2)."""

    def test_kits(self):
        import hashlib
        from linked_detection import KIT_D7, KIT_D10B6, KIT_D10FSCI, KIT_DEFAULT
        for kit, want in ((KIT_D7, ("8791b5bd", "7be9ddf4")), (KIT_D10B6, ("42b4cfc2", "7be9ddf4")),
                          (KIT_DEFAULT, ("fed524f3479d8666", "7be9ddf4acf50325")),
                          (KIT_D10FSCI, ("ddccfa565c5319d4", "7be9ddf4acf50325"))):
            programs, _ = DetectorLowering(**kit).compile(os.environ["DETECTOR_ONNX"])
            got = tuple(hashlib.sha256(p).hexdigest()[:len(w)] for p, w in zip(programs, want))
            self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
