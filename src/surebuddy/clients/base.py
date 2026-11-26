"""What every API call returns, and a per-client meter of calls, tokens and latency."""

import threading
from dataclasses import dataclass, field


@dataclass
class Result:
    data: dict
    tokens_in: int
    tokens_out: int  # includes reasoning tokens
    latency_ms: float
    reasoning_tokens: int = 0
    text: str = ""


@dataclass
class Usage:
    """Running totals for one client. The rerank loop reads these to get cost per query."""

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
