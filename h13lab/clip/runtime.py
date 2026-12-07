"""Batch-one visual inference with qualified H13 programs and mixed NEON attention."""
from contextlib import contextmanager
from pathlib import Path
import re

from .attention2 import Attention2Model
from .model import Replay, attention
from .resident import Resident
from .session import VisualSession


class CompletionGuard:
    """Count each synchronous submission and check its task-manager completion."""
    device = Path("/sys/class/accel/accel0/device")

    def __init__(self):
        from face_runtime import check_device
        board = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
        if b"apple,j274" in board and b"apple,t8103" in board:
            self.irq = re.compile(r"\bAIC\s+65953\s+Level\b.*apple-dart")
        else:
            check_device()
            self.irq = re.compile(r"\bAIC2\s+66307\s+Level\b.*apple-dart")
        self.jobs = self.count()
        self.production = (self.device/"scratch_intact").is_file()
        if not self.production:
            self.sentinel = (self.device/"lab_page").read_bytes()
            if self.sentinel not in (bytes(16384), b"\xa5"*16384):
                raise RuntimeError("unexpected device scratch sentinel")

    def count(self):
        stats = dict(line.split() for line in (self.device/"ane_stats").read_text().splitlines())
        return int(stats["jobs"])

    def health(self):
        if Path("/sys/module/ane/parameters/tm_timeout_ms").read_text().strip() != "1000":
            raise RuntimeError("expected a one-second device deadline")
        line, = [s for s in Path("/proc/interrupts").read_text().splitlines() if self.irq.search(s)]
        counts = line.partition(":")[2].split("AIC")[0].split()
        if not counts or any(int(n) for n in counts) or self.jobs != self.count():
            raise RuntimeError("unexpected DART fault or device completion")
        if self.production and ((self.device/"scratch_intact").read_text().strip() != "1"
                                or (self.device/"wedged").read_text().strip() != "0"):
            raise RuntimeError("device health check failed")
        if not self.production and (self.device/"lab_page").read_bytes() != self.sentinel:
            raise RuntimeError("device scratch sentinel changed")

    def before(self, name, tasks):
        self.health()
        return self.jobs

    def after(self, name, tasks, previous):
        self.jobs += 1
        self.health()
        with Path("/sys/kernel/debug/ane/ane_timeline").open() as timeline:
            if not timeline.readline().startswith("# ane_timeline:"):
                raise RuntimeError("unexpected task timeline")
            seq, submit, start, end, count, rc, _ = map(int, timeline.readline().split())
        if (previous + 1 != self.jobs or seq != 2*self.jobs or count != tasks or rc != 0
                or not 0 < submit <= start < end or end-start >= 1_000_000_000):
            raise RuntimeError(f"{name}: unexpected task-manager completion")


@contextmanager
def open_visual(package, lib_dir, *, replay=False, threads=4, shared_owner=None):
    """Yield an image -> normalized embedding session. Close before backend handoff."""
    lib_dir = Path(lib_dir).resolve()
    if replay:
        backend = Replay(package)
    else:
        backend = Resident(package, lib_dir/"libclip-resident.so", guard=CompletionGuard(),
                           fast_io=lib_dir/"libclip-io.so", max_resident=130, shared_owner=shared_owner)
    try:
        model = Attention2Model(package, backend, library=lib_dir/"libclip-math.so", threads=threads,
                                level="mixed", attention_fn=attention)
        yield VisualSession(model)
    finally:
        if not replay:
            backend.close()
