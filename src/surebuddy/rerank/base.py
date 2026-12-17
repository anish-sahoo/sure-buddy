from typing import Protocol

import pandas as pd

from ..clients.base import query_cost
from ..schema import PoolEntry, Query, RunDict


class Reranker(Protocol):
    def score(self, query: Query, docs: list[PoolEntry]) -> list[float]:
        """One score per doc, higher = stronger contradiction of query.thesis."""
        ...


def rerank(
    reranker: Reranker, queries: list[Query], pools: dict[str, list[PoolEntry]]
) -> tuple[RunDict, pd.DataFrame]:
    usage = getattr(getattr(reranker, "client", None), "usage", None)
    run: RunDict = {}
    rows = []
    for q in queries:
        docs = pools.get(q.qid)
        if not docs:
            continue
        with query_cost(q.qid, len(docs), usage) as row:
            scores = reranker.score(q, docs)
        run[q.qid] = sorted(
            ((d.doc_id, float(s)) for d, s in zip(docs, scores, strict=True)), key=lambda p: -p[1]
        )
        rows.append(row)
    return run, pd.DataFrame(rows)
