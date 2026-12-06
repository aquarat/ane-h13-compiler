"""Tile height and strip shape for one generated convolution task.

The engine works through an output tile in strips of 2**shape rows (common
configuration word 0x15c, three equal 3-bit fields at bits 8, 12 and 16). A
tile shorter than a strip still costs a whole strip, and one-row strips on
wide surfaces run at about half the rate of taller ones (2026-12-05, T6001).

``choose`` returns the measured best (rows, shape) for a geometry when the
sweep in ``tiling_t6001.json`` covered it, otherwise a rule fitted to that
sweep. ``legacy`` uses the original width rule (shape 4 up to 32 columns,
shape 0 above, one-row tiles on wide surfaces).
"""
import json
from pathlib import Path

from native_conv import align

TABLE = Path(__file__).with_name("tiling_t6001.json")
STAGING = 1 << 20


def staging_bytes(hw, stride, rows, cin, cout, kernel=3):
    """Local staging bytes as laid out by ``native_conv.spatial_program``."""
    h, w = hw
    ow = (w - 1) // stride + 1
    source_pitch = cin * 2 * align(w, 8) + 3 * 16
    result_pitch = cout * 2 * align(ow, 8) + 2 * 16
    buffered = min(h, (rows - 1) * stride + 3)
    base = source_pitch * buffered
    if w > 32:
        base = align(2 * base, 64)
    return base + result_pitch * rows


def key(hw, stride, kernel, cin, cout):
    return f"{hw[0]}x{hw[1]} k{kernel} s{stride} {cin}-{cout}"


def tallest(hw, stride, kernel, cin, cout, shape, staging=STAGING):
    """Tallest tile that fits staging: the full output if possible, else a
    multiple of the strip height (never shorter than one strip)."""
    oh = (hw[0] - 1) // stride + 1
    if staging_bytes(hw, stride, oh, cin, cout, kernel) <= staging:
        return oh
    strip = 1 << shape
    rows = oh - oh % strip
    while rows >= strip and staging_bytes(hw, stride, rows, cin, cout, kernel) > staging:
        rows -= strip
    return rows if rows >= strip else None


def legacy(hw, stride, kernel, cin, cout):
    oh = (hw[0] - 1) // stride + 1
    rows = oh if hw[1] <= 32 and staging_bytes(hw, 1, hw[0], cin, cout) <= STAGING else 1
    return rows, None


class Tiler:
    def __init__(self, policy="measured", table=TABLE, staging=STAGING):
        if policy not in ("measured", "rule", "legacy"):
            raise ValueError("unknown tiling policy")
        self.policy = policy
        # Local staging budget in bytes (1 MiB unless a caller measured more).
        self.staging = staging
        self.table = json.loads(Path(table).read_text()) if policy == "measured" else {}

    def rule(self, hw, stride, kernel, cin, cout):
        w = hw[1]
        if w > 32:
            order = (2, 1, 3, 0)
        elif w >= 20:
            order = (2, 3, 4)
        else:
            order = (3, 4, 2)
        for shape in order:
            rows = tallest(hw, stride, kernel, cin, cout, shape, self.staging)
            if rows:
                return rows, shape
        return legacy(hw, stride, kernel, cin, cout)

    def choose(self, hw, stride, kernel, cin, cout):
        hw = tuple(hw)
        if self.policy == "legacy":
            return legacy(hw, stride, kernel, cin, cout)
        hit = self.table.get(key(hw, stride, kernel, cin, cout))
        if hit:
            rows, shape = hit
            if staging_bytes(hw, stride, rows, cin, cout, kernel) <= self.staging:
                return rows, shape
        return self.rule(hw, stride, kernel, cin, cout)
