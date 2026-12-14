"""Rerank by an LLM judge's grade, with neutral papers above supporting ones.

The prompt variant and model come from SUREBUDDY_LLM_PROMPT and SUREBUDDY_LLM_MODEL (see
judging/llm.py). Name the run after both with --name, e.g. --name graded_narrative_haiku.
"""

from ..judging.llm import judge_from_env
from ..schema import PoolEntry, Query


class LLMReranker:
    def __init__(self):
        self.judge = judge_from_env()
        self.client = self.judge.client  # rerank() reads client.usage for per-query cost
        self.model_path = self.judge.model  # scripts/rerank.py records it in cost_summary.json

    def score(self, query: Query, docs: list[PoolEntry]) -> list[float]:
        return [label.score for label in self.judge.label_all(query, docs)]


def make_reranker() -> LLMReranker:
    return LLMReranker()
