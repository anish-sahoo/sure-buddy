"""The retriever contract, plus helpers that turn a retriever into a run."""

from typing import Protocol

from ..schema import RunDict


class Retriever(Protocol):
    def search(self, texts: list[str], k: int) -> list[list[tuple[str, float]]]:
        """Top-k (doc_id, score) for each text, best first."""
        ...


def run_texts(retriever: Retriever, texts: dict[str, str], k: int) -> RunDict:
    """Search one text per qid."""
    qids = list(texts)
    results = retriever.search([texts[q] for q in qids], k)
    return dict(zip(qids, results, strict=True))


def run_multi(retriever: Retriever, texts: dict[str, list[str]], k: int, rrf_k: int = 60) -> RunDict:
    """Search several texts per qid (e.g. counter-claims) and fuse them with reciprocal rank fusion."""
    run: RunDict = {}
    for qid, variants in texts.items():
        fused: dict[str, float] = {}
        for ranked in retriever.search(variants, k):
            for rank, (doc_id, _) in enumerate(ranked, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        run[qid] = sorted(fused.items(), key=lambda p: -p[1])[:k]
    return run
