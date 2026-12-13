"""Dense first-stage retrieval: a sentence-embedding model over title + abstract.

Documents are embedded once and saved next to the corpus (data/corpus/dense/). Search is exact
cosine similarity, a matrix product against every document, which is fast enough for 300k docs
and needs no ANN library. Needs the `dense` extra (`uv sync --extra dense`).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DenseConfig, resolve_device
from .bm25 import doc_text


def _load_model(cfg: DenseConfig, device: str | None = None):
    from sentence_transformers import SentenceTransformer  # heavy import, only when used

    model = SentenceTransformer(cfg.model, device=resolve_device(device))
    model.max_seq_length = cfg.max_length
    return model


class DenseRetriever:
    def __init__(self, cfg: DenseConfig, embeddings: np.ndarray, doc_ids: list[str], model=None):
        self.cfg = cfg
        self.embeddings = embeddings  # (n_docs, dim), L2-normalized, float16 on disk
        self.doc_ids = np.array(doc_ids)
        self._model = model

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model(self.cfg)
        return self._model

    @classmethod
    def build(cls, corpus: pd.DataFrame, cfg: DenseConfig) -> "DenseRetriever":
        """Embed a corpus DataFrame indexed by doc_id with title and abstract columns."""
        model = _load_model(cfg)
        texts = [doc_text(t, a) for t, a in zip(corpus["title"], corpus["abstract"], strict=True)]
        emb = model.encode(
            texts,
            batch_size=cfg.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        return cls(cfg, emb.astype(np.float16), list(corpus.index), model)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.embeddings)
        (index_dir / "doc_ids.json").write_text(json.dumps(self.doc_ids.tolist()))
        meta = {"model": self.cfg.model, "max_length": self.cfg.max_length, "n_docs": len(self.doc_ids)}
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, index_dir: Path, cfg: DenseConfig) -> "DenseRetriever":
        meta = json.loads((index_dir / "meta.json").read_text())
        if meta["model"] != cfg.model:
            raise SystemExit(
                f"{index_dir} was built with {meta['model']}, config says {cfg.model}: "
                "rerun with --rebuild-index"
            )
        embeddings = np.load(index_dir / "embeddings.npy")
        doc_ids = json.loads((index_dir / "doc_ids.json").read_text())
        return cls(cfg, embeddings, doc_ids)

    def search(self, texts: list[str], k: int) -> list[list[tuple[str, float]]]:
        """Top-k (doc_id, cosine similarity) for each text, best first."""
        queries = self.model.encode(
            [self.cfg.query_prefix + t for t in texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        scores = queries.astype(np.float32) @ self.embeddings.astype(np.float32).T
        k = min(k, scores.shape[1])
        results = []
        for row in scores:
            top = np.argpartition(-row, k - 1)[:k]
            top = top[np.argsort(-row[top])]
            results.append([(str(self.doc_ids[i]), float(row[i])) for i in top])
        return results
