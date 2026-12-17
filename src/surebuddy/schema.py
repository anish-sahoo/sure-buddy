import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

Stance = Literal["C", "N", "S"]
Grade = Annotated[int, Field(ge=0, le=3)]
RunDict = dict[str, list[tuple[str, float]]]


class Query(BaseModel):
    qid: str
    thesis: str
    narrative: str
    negated: str = ""
    counterclaims: list[str] = []
    search: str = ""
    split: Literal["dev", "test"] = "test"
    owner: str = ""


class Doc(BaseModel):
    doc_id: str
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
    grade: Grade
    stance: Stance
    annotator: str
    rationale: str = ""

    @model_validator(mode="after")
    def check_stance(self) -> Self:
        if self.stance != "C" and self.grade:
            raise ValueError("supporting and neutral papers must have grade 0")
        return self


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
    with path.open("w") as f:
        for j in judgments:
            f.write(f"{j.qid} 0 {j.doc_id} {j.grade}\n")


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
