"""Qualified antelopev2 face programs. The SCRFD graph is shared with buffalo_l."""
from linked_detection import KIT_ALWAYS_ON_BOOT

SCRFD_PRESET = KIT_ALWAYS_ON_BOOT
GLINTR100_PRESET = {"palette_ops": ("chan", "conv7", "stream", "conv14"), "sparse_ops": ("chan",)}
GLINTR100_ONNX = "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf"
GLINTR100_PROGRAM = "dba7e69d291024cdadbf9d65d6c8b2d416cd39321e8f1214584649c8f1a1a1ab"
