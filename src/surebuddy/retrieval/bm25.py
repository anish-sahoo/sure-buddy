"""BM25 over title + abstract, with negators kept in the index."""

import json
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd
import Stemmer
from bm25s.tokenization import Tokenizer

from ..config import BM25Config

# bm25s's English stopword list drops "no" and "not", which would make a negated
# query tokenize almost the same as the original. Keep the negators.
NEGATORS = {"no", "not", "nor", "without", "none", "never", "neither", "cannot"}
STOPWORDS = sorted(set(bm25s.stopwords.STOPWORDS_EN) - NEGATORS)


def doc_text(title: str, abstract: str) -> str:
    return f"{title} {abstract}"


class BM25Retriever:
    def __init__(self, model: bm25s.BM25, tokenizer: Tokenizer, doc_ids: list[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.doc_ids = np.array(doc_ids)

    @staticmethod
    def _tokenizer() -> Tokenizer:
        return Tokenizer(stopwords=STOPWORDS, stemmer=Stemmer.Stemmer("english"))

    @classmethod
    def build(cls, corpus: pd.DataFrame, cfg: BM25Config) -> "BM25Retriever":
        """Index a corpus DataFrame indexed by doc_id with title and abstract columns."""
        tokenizer = cls._tokenizer()
        texts = [doc_text(t, a) for t, a in zip(corpus["title"], corpus["abstract"], strict=True)]
        tokens = tokenizer.tokenize(texts, return_as="tuple")
        model = bm25s.BM25(k1=cfg.k1, b=cfg.b)
        model.index(tokens)
        return cls(model, tokenizer, list(corpus.index))

    def save(self, index_dir: Path) -> None:
        self.model.save(index_dir)
        self.tokenizer.save_vocab(index_dir)
        self.tokenizer.save_stopwords(index_dir)
        (index_dir / "doc_ids.json").write_text(json.dumps(self.doc_ids.tolist()))

    @classmethod
    def load(cls, index_dir: Path) -> "BM25Retriever":
        model = bm25s.BM25.load(index_dir)
        tokenizer = cls._tokenizer()
        tokenizer.load_vocab(index_dir)
        tokenizer.load_stopwords(index_dir)
        doc_ids = json.loads((index_dir / "doc_ids.json").read_text())
        return cls(model, tokenizer, doc_ids)

    def search(self, texts: list[str], k: int) -> list[list[tuple[str, float]]]:
        tokens = self.tokenizer.tokenize(texts, update_vocab=False, return_as="ids", show_progress=False)
        idx, scores = self.model.retrieve(tokens, k=k, show_progress=False)
        return [
            [(self.doc_ids[i], float(s)) for i, s in zip(row_idx, row_scores, strict=True) if s > 0]
            for row_idx, row_scores in zip(idx, scores, strict=True)
        ]
