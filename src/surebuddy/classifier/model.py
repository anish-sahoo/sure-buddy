"""Load an NLI cross-encoder and turn (premise, hypothesis) pairs into label probabilities."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel

from ..config import CFG, resolve_device
from .data import LABELS


def check_labels(model: PreTrainedModel) -> None:
    """Fail if the checkpoint's label order differs from LABELS, instead of silently mixing them up."""
    id2label = model.config.id2label
    got = [str(id2label[i]).lower() for i in range(len(id2label))]
    if got != LABELS:
        raise ValueError(f"checkpoint labels are {got}, expected {LABELS}")


@torch.no_grad()
def predict_proba(
    model: PreTrainedModel,
    tokenizer,
    premises: list[str],
    hypotheses: list[str],
    device: str,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    """Softmax probabilities, shape (n, len(LABELS)). Long premises are truncated, never the hypothesis."""
    model.eval()
    out = []
    for i in range(0, len(premises), batch_size):
        batch = tokenizer(
            premises[i : i + batch_size],
            hypotheses[i : i + batch_size],
            truncation="only_first",
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        out.append(torch.softmax(model(**batch).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


class ContradictionClassifier:
    def __init__(self, model_path: str, device: str | None = None):
        self.model_path = model_path
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        check_labels(self.model)
        self.contradiction_index = LABELS.index("contradiction")

    def predict_proba(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        cfg = CFG.classifier
        return predict_proba(
            self.model, self.tokenizer, premises, hypotheses, self.device, cfg.max_length, cfg.batch_size
        )
