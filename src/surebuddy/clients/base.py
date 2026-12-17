import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Result:
    data: dict
    tokens_in: int
    tokens_out: int  # includes reasoning tokens
    latency_ms: float
    reasoning_tokens: int = 0


@dataclass
class Usage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, r: Result) -> None:
        with self._lock:
            self.calls += 1
            self.tokens_in += r.tokens_in
            self.tokens_out += r.tokens_out
            self.reasoning_tokens += r.reasoning_tokens
            self.latency_ms += r.latency_ms

    def snapshot(self) -> dict:
        fields = ("calls", "tokens_in", "tokens_out", "reasoning_tokens", "latency_ms")
        return {k: getattr(self, k) for k in fields}


@contextmanager
def query_cost(qid: str, docs: int, usage: Usage | None):
    row = {"qid": qid, "docs": docs}
    before = usage.snapshot() if usage else {}
    start = time.perf_counter()
    yield row
    row["seconds"] = time.perf_counter() - start
    if usage:
        row.update({k: v - before[k] for k, v in usage.snapshot().items()})
