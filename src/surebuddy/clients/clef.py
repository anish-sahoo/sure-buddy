"""Cloudflare's Clef Flash decision model. It returns probabilities per answer, not text."""

import time

from ..config import CFG, SECRETS, ClefConfig, Secrets
from .base import Result, Usage
from .cloudflare import CloudflareAI, token_counts


class ClefClient:
    def __init__(self, cfg: ClefConfig | None = None, secrets: Secrets | None = None):
        self.cfg = cfg or CFG.clef
        self.cloudflare = CloudflareAI(secrets or SECRETS)
        self.usage = Usage()

    def ask(self, state: str, questions: dict) -> Result:
        """`data["answers"]` holds one answer per question id."""
        start = time.perf_counter()
        body = self.cloudflare.run(self.cfg.model, {"state": state, "questions": questions})
        tokens_in, tokens_out = token_counts(body.get("usage"))
        result = Result(
            data=body,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        self.usage.add(result)
        return result
