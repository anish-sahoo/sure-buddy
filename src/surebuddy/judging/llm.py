"""A prompted chat model as a judge. One call per (query, doc) returns a grade and stance under
the rubric, so the same call gives a label (for agreement with humans) and a score (for reranking).

Prompt variants:
  graded            the thesis and the rubric
  graded_narrative  also the query's narrative, which says what counts as contradicting

scripts/rerank.py and scripts/label.py build the judge with judge_from_env():
SUREBUDDY_LLM_PROMPT picks the variant (default "graded") and SUREBUDDY_LLM_MODEL overrides
CFG.llm.model. Environment variables, because make_reranker() takes no arguments.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from openai import APIConnectionError
from tqdm import tqdm

from ..clients.llm import LLMClient
from ..config import CFG
from ..schema import Judgment, PoolEntry, Query
from .rubric import GRADES, STANCES, prompt_block

SYSTEM = f"""You judge scientific papers for a search engine that looks for evidence against a claim.

{prompt_block()}

Judge only from the title and abstract, by what the paper itself reports.
Reply with a JSON object: {{"stance": "C" | "N" | "S", "grade": 0-3, "reason": "at most 15 words"}}"""

PROMPTS = {
    "graded": "THESIS: {thesis}\n\nPAPER TITLE: {title}\n\nPAPER ABSTRACT: {abstract}",
    "graded_narrative": (
        "THESIS: {thesis}\n\nWHAT COUNTS AS CONTRADICTING: {narrative}\n\n"
        "PAPER TITLE: {title}\n\nPAPER ABSTRACT: {abstract}"
    ),
}
STANCE_SCORE = {"N": 0.0, "S": -1.0}  # below every contradicting grade, supporting papers last


@dataclass
class LLMLabel:
    qid: str
    doc_id: str
    grade: int  # forced to 0 when the stance isn't C (rubric rule)
    stance: str
    reason: str
    annotator: str
    latency_ms: float
    tokens_in: int
    tokens_out: int

    @property
    def score(self) -> float:
        return float(self.grade) if self.stance == "C" else STANCE_SCORE[self.stance]

    def to_judgment(self) -> Judgment:
        return Judgment(
            qid=self.qid,
            doc_id=self.doc_id,
            grade=self.grade,
            stance=self.stance,
            annotator=self.annotator,
            rationale=self.reason,
        )

    def to_row(self) -> dict:
        return vars(self) | {"score": self.score}


class LLMJudge:
    def __init__(self, variant: str = "graded", client: LLMClient | None = None):
        if variant not in PROMPTS:
            raise ValueError(f"unknown prompt variant {variant!r}; choose from {sorted(PROMPTS)}")
        self.template = PROMPTS[variant]
        self.client = client or LLMClient()
        self.model = CFG.llm.model
        # One annotator name per prompt and model, so their labels sit side by side in model_labels.
        self.annotator = f"llm_{variant}_{self.model.split('/')[-1]}"

    def label(self, query: Query, doc: PoolEntry, attempts: int = 3) -> LLMLabel:
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": self.template.format(
                    thesis=query.thesis, narrative=query.narrative, title=doc.title, abstract=doc.abstract
                ),
            },
        ]
        for attempt in range(attempts):
            try:
                result = self.client.chat_json(messages)
                stance, grade = result.data["stance"], int(result.data["grade"])
                if stance not in STANCES or grade not in GRADES:
                    raise ValueError(f"bad label {result.data}")
                break
            # A malformed reply, or a stream the server dropped midway (the SDK only retries
            # failures before the stream starts): ask again.
            except (KeyError, TypeError, ValueError, APIConnectionError) as e:
                if attempt == attempts - 1:
                    raise
                tqdm.write(f"llm: {query.qid}/{doc.doc_id} {type(e).__name__}, retry {attempt + 1}")
        return LLMLabel(
            qid=query.qid,
            doc_id=doc.doc_id,
            grade=grade if stance == "C" else 0,
            stance=stance,
            reason=str(result.data.get("reason", "")),
            annotator=self.annotator,
            latency_ms=result.latency_ms,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
        )

    def label_all(self, query: Query, docs: list[PoolEntry]) -> list[LLMLabel]:
        """Label docs in parallel; results come back in the same order as docs."""
        with ThreadPoolExecutor(max_workers=CFG.llm.max_workers) as pool:
            labels = pool.map(lambda d: self.label(query, d), docs)
            return list(tqdm(labels, total=len(docs), desc=query.qid, unit="doc"))


def judge_from_env() -> LLMJudge:
    if model := os.environ.get("SUREBUDDY_LLM_MODEL"):
        CFG.llm.model = model
    return LLMJudge(os.environ.get("SUREBUDDY_LLM_PROMPT", "graded"))
