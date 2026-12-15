import io
import json
import tarfile
from functools import cache
from pathlib import Path

import pandas as pd
import requests

from ..config import CFG

SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
HEALTHVER_URL = "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_{split}.csv"

# Same order as the base checkpoint's id2label; model.check_labels() enforces it on load.
LABELS = ["contradiction", "entailment", "neutral"]
LABEL_IDS = {name: i for i, name in enumerate(LABELS)}
SOURCES = ["scifact", "healthver"]

SCIFACT_LABELS = {"SUPPORT": "entailment", "CONTRADICT": "contradiction"}
HEALTHVER_LABELS = {"Supports": "entailment", "Refutes": "contradiction", "Neutral": "neutral"}


def premise(title: str, abstract: str) -> str:
    return f"{title}\n\n{abstract}" if title else abstract


def download(raw: Path | None = None) -> None:
    raw = raw or CFG.paths.raw
    scifact = raw / "scifact"
    if not (scifact / "data" / "corpus.jsonl").exists():
        resp = requests.get(SCIFACT_URL, timeout=120)
        resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
            tar.extractall(scifact, filter="data")
    healthver = raw / "healthver"
    healthver.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        path = healthver / f"healthver_{split}.csv"
        if not path.exists():
            resp = requests.get(HEALTHVER_URL.format(split=split), timeout=120)
            resp.raise_for_status()
            path.write_bytes(resp.content)


@cache
def _scifact_corpus(path: Path) -> dict[int, str]:
    with path.open() as f:
        docs = [json.loads(line) for line in f]
    return {d["doc_id"]: premise(d["title"], " ".join(d["abstract"])) for d in docs}


def _scifact(split: str, raw: Path) -> pd.DataFrame:
    root = raw / "scifact" / "data"
    corpus = _scifact_corpus(root / "corpus.jsonl")
    rows = []
    with (root / f"claims_{split}.jsonl").open() as f:
        for line in f:
            claim = json.loads(line)
            for doc_id in claim["cited_doc_ids"]:
                evidence = claim["evidence"].get(str(doc_id))
                label = SCIFACT_LABELS[evidence[0]["label"]] if evidence else "neutral"
                rows.append({"premise": corpus[doc_id], "hypothesis": claim["claim"], "label": label})
    return pd.DataFrame(rows)


def _healthver(split: str, raw: Path) -> pd.DataFrame:
    df = pd.read_csv(raw / "healthver" / f"healthver_{split}.csv").dropna(subset=["evidence", "claim"])
    return pd.DataFrame(
        {
            "premise": df["evidence"].str.strip(),
            "hypothesis": df["claim"].str.strip(),
            "label": df["label"].map(HEALTHVER_LABELS),
        }
    )


def load_split(split: str, raw: Path | None = None) -> pd.DataFrame:
    raw = raw or CFG.paths.raw
    parts = [_scifact(split, raw).assign(source="scifact"), _healthver(split, raw).assign(source="healthver")]
    df = pd.concat(parts, ignore_index=True)
    df["label"] = df["label"].map(LABEL_IDS).astype(int)
    return df[["source", "premise", "hypothesis", "label"]]


def class_weights(labels: pd.Series) -> list[float]:
    """Inverse label frequency, scaled so the weights average to 1."""
    counts = labels.value_counts().reindex(range(len(LABELS)), fill_value=0)
    inverse = 1 / counts.clip(lower=1)
    return (inverse / inverse.mean()).tolist()
