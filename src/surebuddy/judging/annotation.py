import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ValidationError

from ..schema import Judgment, PoolEntry, Query


class JudgingTime(BaseModel):
    qid: str
    doc_id: str
    annotator: str
    seconds: float


COLUMNS = ["qid", "doc_id", "thesis", "narrative", "title", "abstract", "grade", "stance", "rationale"]


def export_sheet(
    queries: list[Query],
    pools: dict[str, list[PoolEntry]],
    qids: list[str],
    out_path: Path,
    seed: int,
) -> int:
    by_qid = {q.qid: q for q in queries}
    rows = [
        {
            "qid": qid,
            "doc_id": e.doc_id,
            "thesis": by_qid[qid].thesis,
            "narrative": by_qid[qid].narrative,
            "title": e.title,
            "abstract": e.abstract,
            "grade": "",
            "stance": "",
            "rationale": "",
        }
        for qid in qids
        for e in pools.get(qid, [])
    ]
    random.Random(seed).shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out_path, index=False)
    return len(rows)


def import_sheet(path: Path, annotator: str, allow_partial: bool = False) -> list[Judgment]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    judgments, blank, errors = [], 0, []
    for i, row in enumerate(df.itertuples(index=False), start=2):
        if not row.grade.strip() and not row.stance.strip():
            blank += 1
            continue
        try:
            judgment = Judgment(
                qid=row.qid,
                doc_id=row.doc_id,
                grade=row.grade.strip(),
                stance=row.stance.strip().upper(),
                annotator=annotator,
                rationale=row.rationale.strip(),
            )
        except ValidationError as e:
            errors.append(f"row {i}: {e.errors()[0]['msg']}")
        else:
            judgments.append(judgment)
    if errors:
        raise ValueError(f"{path}: invalid rows\n" + "\n".join(errors))
    if blank and not allow_partial:
        raise ValueError(f"{path}: {blank} rows have no grade (pass --partial to import anyway)")
    return judgments


def merge(existing: list[Judgment], new: list[Judgment]) -> list[Judgment]:
    merged = {(j.qid, j.doc_id, j.annotator): j for j in existing + new}
    return [merged[key] for key in sorted(merged)]


def select_qrels(queries: list[Query], judgments: list[Judgment]) -> tuple[list[Judgment], list[str]]:
    """One label per (qid, doc_id): the query owner's if present, else the first annotator's."""
    owner = {q.qid: q.owner for q in queries}
    by_pair: dict[tuple[str, str], list[Judgment]] = defaultdict(list)
    for j in judgments:
        by_pair[(j.qid, j.doc_id)].append(j)
    chosen, fallback = [], Counter()
    for (qid, _), labels in sorted(by_pair.items()):
        mine = [j for j in labels if j.annotator == owner.get(qid)]
        if not mine and len(labels) > 1:
            fallback[qid] += 1
        chosen.append(mine[0] if mine else labels[0])
    warnings = [
        f"{qid}: {n} docs have several labels but none from the owner ({owner.get(qid) or 'unset'}); "
        "used the first annotator's"
        for qid, n in sorted(fallback.items())
    ]
    return chosen, warnings


def coverage(pools: dict[str, list[PoolEntry]], judgments: list[Judgment]) -> pd.DataFrame:
    docs = {qid: {e.doc_id for e in entries} for qid, entries in pools.items()}
    counts = defaultdict(Counter)
    for j in judgments:
        if j.doc_id in docs.get(j.qid, ()):
            counts[j.qid][j.annotator] += 1
    rows = [{"qid": qid, "pool": len(ids), **counts[qid]} for qid, ids in sorted(docs.items())]
    return pd.DataFrame(rows).fillna(0)
