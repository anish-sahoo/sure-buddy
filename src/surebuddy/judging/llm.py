import os

from openai import APIConnectionError
from pydantic import BaseModel
from tqdm import tqdm

from ..clients.llm import LLMClient
from ..config import CFG
from ..schema import Grade, Judgment, PoolEntry, Query, Stance
from .model import ModelJudge, ModelLabel
from .rubric import guide_text

SYSTEM = f"""You judge scientific papers for a search engine that looks for evidence against a claim.

{guide_text()}

Judge only from the title and abstract, by what the paper itself reports.
Reply with a JSON object: {{"stance": "C" | "N" | "S", "grade": 0-3, "reason": "at most 15 words"}}"""

PROMPTS = {
    "graded": "THESIS: {thesis}\n\nPAPER TITLE: {title}\n\nPAPER ABSTRACT: {abstract}",
    "graded_narrative": (
        "THESIS: {thesis}\n\nWHAT COUNTS AS CONTRADICTING: {narrative}\n\n"
        "PAPER TITLE: {title}\n\nPAPER ABSTRACT: {abstract}"
    ),
}
STANCE_SCORE = {"N": 0.0, "S": -1.0}


class LLMReply(BaseModel):
    grade: Grade
    stance: Stance
    reason: str = ""


class LLMJudge(ModelJudge):
    def __init__(self, variant: str = "graded", client: LLMClient | None = None):
        if variant not in PROMPTS:
            raise ValueError(f"unknown prompt variant {variant!r}; choose from {sorted(PROMPTS)}")
        self.template = PROMPTS[variant]
        self.client = client or LLMClient()
        self.model_path = self.client.cfg.model
        self.annotator = f"llm_{variant}_{self.model_path.split('/')[-1]}"
        self.run_config = {"llm": self.client.cfg.model_dump(), "prompt": variant}

    def label(self, query: Query, doc: PoolEntry) -> ModelLabel:
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": self.template.format(
                    thesis=query.thesis, narrative=query.narrative, title=doc.title, abstract=doc.abstract
                ),
            },
        ]
        for attempt in range(3):
            try:
                result = self.client.chat_json(messages)
                reply = LLMReply.model_validate(result.data)
                break
            except (ValueError, APIConnectionError) as e:
                if attempt == 2:
                    raise
                tqdm.write(f"llm: {query.qid}/{doc.doc_id} {type(e).__name__}, retry {attempt + 1}")
        judgment = Judgment(
            qid=query.qid,
            doc_id=doc.doc_id,
            grade=reply.grade if reply.stance == "C" else 0,
            stance=reply.stance,
            rationale=reply.reason,
            annotator=self.annotator,
        )
        score = STANCE_SCORE.get(reply.stance, float(reply.grade))
        return ModelLabel(
            judgment,
            score,
            {
                "reason": judgment.rationale,
                "annotator": self.annotator,
                "latency_ms": result.latency_ms,
                "tokens_in": result.tokens_in,
                "tokens_out": result.tokens_out,
                "score": score,
            },
        )


def judge_from_env() -> LLMJudge:
    model = os.environ.get("SUREBUDDY_LLM_MODEL") or CFG.llm.model
    client = LLMClient(CFG.llm.model_copy(update={"model": model}))
    return LLMJudge(os.environ.get("SUREBUDDY_LLM_PROMPT", "graded"), client)
