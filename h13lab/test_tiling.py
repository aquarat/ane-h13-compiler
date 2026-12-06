import json
import struct
import unittest

import numpy as np

from native_conv import spatial_program
from tiling import STAGING, TABLE, Tiler, legacy, staging_bytes


def program(hw, stride, rows, kernel, cin, cout, shape):
    w = np.zeros((cout, cin, kernel, kernel), np.float16)
    b = np.zeros(cout, np.float16)
    return spatial_program(w.tobytes(), b.tobytes(), hw, stride, rows, kernel=kernel,
                           cin=cin, cout=cout, shape=shape)


class TilingTest(unittest.TestCase):
    def test_legacy_shape_is_unchanged(self):
        for hw in ((14, 14), (56, 56)):
            rows, shape = legacy(hw, 1, 3, 64, 64)
            old = program(hw, 1, rows, 3, 64, 64, None)
            cfg, = struct.unpack_from("<I", old, 4096 + 0x15c)
            self.assertEqual(cfg >> 8 & 0x777, 0x444 if hw[1] <= 32 else 0)

    def test_shape_field(self):
        p = program((56, 56), 1, 32, 3, 64, 64, 2)
        cfg, = struct.unpack_from("<I", p, 4096 + 0x15c)
        self.assertEqual(cfg & 0x77700, 0x22200)
        with self.assertRaises(ValueError):
            program((56, 56), 1, 32, 3, 64, 64, 5)

    def test_table_entries_fit_and_build(self):
        table = json.loads(TABLE.read_text())
        tiler = Tiler("measured")
        for key, value in table.items():
            if key.startswith("_"):
                continue
            hw, k, s, ch = key.split()
            h, w = map(int, hw.split("x"))
            kernel, stride = int(k[1:]), int(s[1:])
            cin, cout = map(int, ch.split("-"))
            rows, shape = tiler.choose((h, w), stride, kernel, cin, cout)
            self.assertEqual([rows, shape], value, key)
            self.assertLessEqual(staging_bytes((h, w), stride, rows, cin, cout, kernel), STAGING)

    def test_validator_rejects_unmeasured_shapes(self):
        from routed_link import Region, Task, check_task_fields, link_routed
        p = program((14, 14), 1, 14, 3, 64, 64, 3)
        data, _ = link_routed([Task(p, Region("input"), Region("output"))])
        data = bytearray(data)
        struct.pack_into("<I", data, 4096 + 0x15c, 0x253300)
        with self.assertRaises(ValueError):
            check_task_fields(bytes(data))

    def test_validator_rejects_pipeline_bit2(self):
        """The stream flag is rejected on an ordinary convolution."""
        from routed_link import Region, Task, check_task_fields, link_routed
        p = program((6, 9), 1, 6, 3, 64, 64, 3)
        data, _ = link_routed([Task(p, Region("input"), Region("output"))])
        data = bytearray(data)
        check_task_fields(bytes(data))
        word, = struct.unpack_from("<I", data, 4096 + 0x15c)
        struct.pack_into("<I", data, 4096 + 0x15c, word | 4)
        with self.assertRaises(ValueError):
            check_task_fields(bytes(data))

    def test_rule_fits(self):
        tiler = Tiler("rule")
        for hw, cin, cout in (((320, 320), 28, 28), ((24, 24), 96, 96), ((9, 9), 512, 64)):
            rows, shape = tiler.choose(hw, 1, 3, cin, cout)
            program(hw, 1, rows, 3, cin, cout, shape)


if __name__ == "__main__":
    unittest.main()
