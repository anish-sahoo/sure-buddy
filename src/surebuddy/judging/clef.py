"""Clef Flash as a judge. One call per (query, doc) answers both rubric questions with
probabilities, so the same call gives a label (for the labeling experiment) and a score
(for reranking)."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from tqdm import tqdm

from ..clients.clef import ClefClient
from ..config import CFG
from ..schema import Judgment, PoolEntry, Query
from .rubric import clef_questions, clef_state

ANNOTATOR = "clef"


@dataclass
class ClefLabel:
    qid: str
    doc_id: str
    grade: int  # most likely grade, forced to 0 when the stance isn't C (rubric rule)
    stance: str
    expected_grade: float  # Clef's score: probability-weighted grade, 0-3
    grade_probs: dict[str, float]
    stance_probs: dict[str, float]
    latency_ms: float
    tokens_in: int

    def to_judgment(self) -> Judgment:
        return Judgment(
            qid=self.qid, doc_id=self.doc_id, grade=self.grade, stance=self.stance, annotator=ANNOTATOR
        )

    def to_row(self) -> dict:
        row = {k: v for k, v in vars(self).items() if not k.endswith("_probs")}
        row |= {f"p_grade_{g}": p for g, p in self.grade_probs.items()}
        row |= {f"p_stance_{s}": p for s, p in self.stance_probs.items()}
        return row


class ClefJudge:
    def __init__(self, client: ClefClient | None = None):
        self.client = client or ClefClient()
        self.questions = clef_questions()

    def label(self, query: Query, doc: PoolEntry) -> ClefLabel:
        result = self.client.ask(clef_state(query.thesis, doc.title, doc.abstract), self.questions)
        grade, stance = result.data["answers"]["grade"], result.data["answers"]["stance"]
        top_grade = int(max(grade["probabilities"], key=grade["probabilities"].get))
        return ClefLabel(
            qid=query.qid,
            doc_id=doc.doc_id,
            grade=top_grade if stance["choice"] == "C" else 0,
            stance=stance["choice"],
            expected_grade=float(grade["score"]),
            grade_probs=grade["probabilities"],
            stance_probs=stance["probabilities"],
            latency_ms=result.latency_ms,
            tokens_in=result.tokens_in,
        )

    def label_all(self, query: Query, docs: list[PoolEntry]) -> list[ClefLabel]:
        """Label docs in parallel; results come back in the same order as docs."""
        with ThreadPoolExecutor(max_workers=CFG.clef.max_workers) as pool:
            labels = pool.map(lambda d: self.label(query, d), docs)
            return list(tqdm(labels, total=len(docs), desc=query.qid, unit="doc"))
