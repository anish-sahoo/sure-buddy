"""Rerank by the fine-tuned NLI cross-encoder's P(contradiction) of each paper against the thesis.

By default this loads the newest training run's checkpoint,
outputs/latest/train_classifier/checkpoint. Set SUREBUDDY_CLASSIFIER_ZERO_SHOT=1 to use the
base model without fine-tuning (the ablation). make_reranker() takes no arguments, so an
environment variable is the only way to pick between the two without changing every reranker.

The score is the raw contradiction probability. Unlike Clef, the classifier has no 0-3 grade
head, so there is no expected grade to compute; supporting and neutral papers get their
probability mass on the other two labels and land low on their own.
"""

import os

from ..classifier.data import premise
from ..classifier.model import ContradictionClassifier
from ..config import CFG
from ..schema import PoolEntry, Query

CHECKPOINT = CFG.paths.outputs / "latest" / "train_classifier" / "checkpoint"


class ClassifierReranker:
    def __init__(self, model_path: str):
        self.classifier = ContradictionClassifier(model_path)
        self.model_path = model_path
        self.device = self.classifier.device  # scripts/rerank.py records it next to the latency
        # One throwaway pass so model warmup isn't counted in the first query's time.
        self.classifier.predict_proba(["warmup"], ["warmup"])

    def score(self, query: Query, docs: list[PoolEntry]) -> list[float]:
        premises = [premise(d.title, d.abstract) for d in docs]
        probs = self.classifier.predict_proba(premises, [query.thesis] * len(docs))
        return probs[:, self.classifier.contradiction_index].tolist()


def make_reranker() -> ClassifierReranker:
    if os.environ.get("SUREBUDDY_CLASSIFIER_ZERO_SHOT") == "1":
        return ClassifierReranker(CFG.classifier.base_model)
    if not CHECKPOINT.exists():
        raise SystemExit(
            f"no checkpoint at {CHECKPOINT}: run scripts/train_classifier.py first, "
            "or set SUREBUDDY_CLASSIFIER_ZERO_SHOT=1 for the base model"
        )
    return ClassifierReranker(str(CHECKPOINT.resolve()))
