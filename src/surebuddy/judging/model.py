from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tqdm import tqdm

from ..schema import Judgment, PoolEntry, Query

if TYPE_CHECKING:
    from ..clients.clef import ClefClient
    from ..clients.llm import LLMClient


@dataclass
class ModelLabel:
    judgment: Judgment
    score: float
    details: dict

    def to_row(self) -> dict:
        return self.judgment.model_dump(include={"qid", "doc_id", "grade", "stance"}) | self.details


class ModelJudge(ABC):
    client: "ClefClient | LLMClient"

    @abstractmethod
    def label(self, query: Query, doc: PoolEntry) -> ModelLabel: ...

    def label_all(self, query: Query, docs: list[PoolEntry]) -> list[ModelLabel]:
        with ThreadPoolExecutor(max_workers=self.client.cfg.max_workers) as pool:
            labels = pool.map(lambda d: self.label(query, d), docs)
            return list(tqdm(labels, total=len(docs), desc=query.qid, unit="doc"))

    def score(self, query: Query, docs: list[PoolEntry]) -> list[float]:
        return [label.score for label in self.label_all(query, docs)]
