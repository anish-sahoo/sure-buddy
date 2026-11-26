"""The reranker contract and the shared loop that turns a reranker into a TREC run.

Each method lives in its own module, surebuddy/rerank/<method>.py, and defines
`make_reranker() -> Reranker`. `scripts/rerank.py --method <method>` finds it by name.
"""

import time
from typing import Protocol

import pandas as pd

from ..schema import PoolEntry, Query, RunDict


class Reranker(Protocol):
    def score(self, query: Query, docs: list[PoolEntry]) -> list[float]:
        """One score per doc, higher = stronger contradiction of query.thesis."""
        ...


def rerank(
    reranker: Reranker, queries: list[Query], pools: dict[str, list[PoolEntry]]
) -> tuple[RunDict, pd.DataFrame]:
    """Score every pool and return the run plus a per-query cost table.

    If the reranker has a `client` with a `usage` meter (LLMClient, ClefClient), its
    tokens and call counts are recorded per query.
    """
    usage = getattr(getattr(reranker, "client", None), "usage", None)
    run: RunDict = {}
    rows = []
    for q in queries:
        docs = pools.get(q.qid)
        if not docs:
            continue
        before = usage.snapshot() if usage else {}
        start = time.perf_counter()
        scores = reranker.score(q, docs)
        seconds = time.perf_counter() - start
        run[q.qid] = sorted(
            ((d.doc_id, float(s)) for d, s in zip(docs, scores, strict=True)), key=lambda p: -p[1]
        )
        row = {"qid": q.qid, "docs": len(docs), "seconds": seconds}
        if usage:
            after = usage.snapshot()
            row |= {k: after[k] - before[k] for k in after}
        rows.append(row)
    return run, pd.DataFrame(rows)
