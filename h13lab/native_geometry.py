"""Independently encode the supported spatial geometry fields of an H13 conv.

This is a component, not a complete task descriptor. Only the bits selected
by the returned mask have meaning here. Other pipeline configuration,
weight packing, tensor strides, tiling and linking require separate lowering.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ConvGeometry:
    output_hw: tuple[int, int]
    mask: int
    value: int


def lower_geometry(input_hw, kernel_hw, stride_hw=(1, 1), pads=(0, 0, 0, 0)):
    """MIL pad order: top, bottom, left, right. Unit dilation only."""
    height, width = input_hw
    kh, kw = kernel_hw
    sy, sx = stride_hw
    top, bottom, left, right = pads
    if any(type(v) is not int for v in (*input_hw, *kernel_hw, *stride_hw, *pads)):
        raise ValueError("expected integer geometry")
    if not (1 <= height <= 65535 and 1 <= width <= 65535):
        raise ValueError("input extent outside supported field")
    if kh not in (1, 3) or kw not in (1, 3) or sy not in (1, 2) or sx not in (1, 2):
        raise ValueError("unqualified kernel or stride")
    if any(v not in (0, 1) for v in pads):
        raise ValueError("unqualified zero padding")
    oh = (height + top + bottom - kh) // sy + 1
    ow = (width + left + right - kw) // sx + 1
    if not (1 <= oh <= 65535 and 1 <= ow <= 65535):
        raise ValueError("invalid output extent")
    # Select just the low dimension/stride bits tested with independent
    # X/Y changes. Trailing pad affects the output extent, not the origin.
    mask = (3 << 0) | (3 << 5) | (3 << 13) | (3 << 15) | (1 << 17) | (1 << 22)
    value = kw | (kh << 5) | (sx << 13) | (sy << 15) | (left << 17) | (top << 22)
    return ConvGeometry((oh, ow), mask, value)
