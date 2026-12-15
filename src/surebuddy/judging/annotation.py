"""Blind judging sheets (CSV in, CSV out) and turning judgments into qrels."""

import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from ..schema import Judgment, PoolEntry, Query


class JudgingTime(BaseModel):
    """How long one human label took in scripts/judge.py."""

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
    """Write a shuffled sheet for the given queries. Run names and ranks are left out on purpose."""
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
    """Read a filled sheet. Blank rows fail unless allow_partial; bad values always fail."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    judgments, blank, errors = [], 0, []
    for i, row in df.iterrows():
        grade, stance = row["grade"].strip(), row["stance"].strip().upper()
        if not grade and not stance:
            blank += 1
            continue
        if grade not in {"0", "1", "2", "3"} or stance not in {"C", "N", "S"}:
            errors.append(f"row {i + 2}: grade={grade!r} stance={stance!r}")
            continue
        judgments.append(
            Judgment(
                qid=row["qid"],
                doc_id=row["doc_id"],
                grade=int(grade),
                stance=stance,
                annotator=annotator,
                rationale=row["rationale"].strip(),
            )
        )
    if errors:
        raise ValueError(f"{path}: invalid rows\n" + "\n".join(errors))
    if blank and not allow_partial:
        raise ValueError(f"{path}: {blank} rows have no grade (pass --partial to import anyway)")
    return judgments


def merge(existing: list[Judgment], new: list[Judgment]) -> list[Judgment]:
    """Add new judgments, replacing any earlier label by the same annotator for the same pair."""
    merged = {(j.qid, j.doc_id, j.annotator): j for j in existing}
    merged.update({(j.qid, j.doc_id, j.annotator): j for j in new})
    return sorted(merged.values(), key=lambda j: (j.qid, j.doc_id, j.annotator))


def select_qrels(queries: list[Query], judgments: list[Judgment]) -> tuple[list[Judgment], list[str]]:
    """One label per (qid, doc_id): the query owner's if present, else the first annotator's."""
    owner = {q.qid: q.owner for q in queries}
    by_pair: dict[tuple[str, str], list[Judgment]] = defaultdict(list)
    for j in judgments:
        by_pair[(j.qid, j.doc_id)].append(j)
    chosen, fallback = [], defaultdict(int)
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
    """Per query: pool size and how many pool docs each annotator has judged."""
    rows = []
    for qid, entries in sorted(pools.items()):
        pool_ids = {e.doc_id for e in entries}
        row = {"qid": qid, "pool": len(pool_ids)}
        for j in judgments:
            if j.qid == qid and j.doc_id in pool_ids:
                row[j.annotator] = row.get(j.annotator, 0) + 1
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)
