"""Merge first-stage runs into the judging pool."""

import pandas as pd

from ..schema import PoolEntry, RunDict


def build_pools(runs: dict[str, RunDict], corpus: pd.DataFrame, depth: int) -> list[PoolEntry]:
    """Union of the top `depth` docs from every run, per query, with the rank each run gave it."""
    found: dict[tuple[str, str], dict[str, int]] = {}
    for name, run in runs.items():
        for qid, ranked in run.items():
            for rank, (doc_id, _) in enumerate(ranked[:depth], start=1):
                found.setdefault((qid, doc_id), {})[name] = rank
    entries = []
    for (qid, doc_id), by_run in sorted(found.items()):
        doc = corpus.loc[doc_id]
        entries.append(
            PoolEntry(qid=qid, doc_id=doc_id, title=doc["title"], abstract=doc["abstract"], found_by=by_run)
        )
    return entries
