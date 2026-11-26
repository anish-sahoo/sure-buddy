"""Record types and read/write helpers for every file the pipeline passes around."""

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Stance = Literal["C", "N", "S"]
# A run maps qid -> [(doc_id, score), ...] sorted best first.
RunDict = dict[str, list[tuple[str, float]]]


class Query(BaseModel):
    qid: str
    thesis: str
    narrative: str
    negated: str = ""
    counterclaims: list[str] = []
    search: str = ""  # hand-written PubMed search string, used only to build the corpus
    split: Literal["dev", "test"] = "test"
    owner: str = ""  # annotator whose labels become the qrels for this query


class Doc(BaseModel):
    doc_id: str  # PMID
    title: str
    abstract: str
    year: int | None = None
    journal: str = ""
    pub_types: list[str] = []
    source: Literal["topic", "distractor"] = "topic"


class PoolEntry(BaseModel):
    qid: str
    doc_id: str
    title: str
    abstract: str
    found_by: dict[str, int] = {}  # run name -> rank (1-based)


class Judgment(BaseModel):
    qid: str
    doc_id: str
    grade: int = Field(ge=0, le=3)
    stance: Stance
    annotator: str
    rationale: str = ""


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    if not path.exists():
        return []
    with path.open() as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")


def read_queries(path: Path) -> list[Query]:
    return read_jsonl(path, Query)


def read_pools(path: Path) -> dict[str, list[PoolEntry]]:
    pools: dict[str, list[PoolEntry]] = defaultdict(list)
    for entry in read_jsonl(path, PoolEntry):
        pools[entry.qid].append(entry)
    return dict(pools)


def write_run(path: Path, run: RunDict, name: str) -> None:
    """Write a TREC run file: qid Q0 doc_id rank score name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for qid, ranked in run.items():
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {name}\n")


def read_run(path: Path) -> RunDict:
    run: RunDict = defaultdict(list)
    with path.open() as f:
        for line in f:
            qid, _, doc_id, _, score, _ = line.split()
            run[qid].append((doc_id, float(score)))
    for ranked in run.values():
        ranked.sort(key=lambda pair: -pair[1])
    return dict(run)


def write_qrels(path: Path, judgments: Iterable[Judgment]) -> None:
    """Write TREC qrels with the 0-3 grade as the relevance level."""
    with path.open("w") as f:
        for j in judgments:
            f.write(f"{j.qid} 0 {j.doc_id} {j.grade}\n")


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
