"""Rerank by Clef Flash's probability-weighted grade."""

from ..judging.clef import ClefJudge
from ..schema import PoolEntry, Query


class ClefReranker:
    def __init__(self):
        self.judge = ClefJudge()
        self.client = self.judge.client  # rerank() reads client.usage for per-query cost

    def score(self, query: Query, docs: list[PoolEntry]) -> list[float]:
        return [label.expected_grade for label in self.judge.label_all(query, docs)]


def make_reranker() -> ClefReranker:
    return ClefReranker()
