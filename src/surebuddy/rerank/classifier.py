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
        self.device = self.classifier.device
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
