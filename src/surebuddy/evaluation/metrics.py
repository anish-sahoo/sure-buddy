from pathlib import Path

import ir_measures
import pandas as pd
from ir_measures import AP, Judged, P, nDCG

from ..judging.rubric import REL_THRESHOLD

MEASURES = [nDCG @ 10, P(rel=REL_THRESHOLD) @ 10, AP(rel=REL_THRESHOLD), Judged @ 10]


def evaluate(
    qrels_path: Path,
    runs: dict[str, Path],
    qids: set[str] | None = None,
    candidates: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    qrels = [q for q in ir_measures.read_trec_qrels(str(qrels_path)) if qids is None or q.query_id in qids]
    if not qrels:
        return pd.DataFrame()
    judged_qids = sorted({q.query_id for q in qrels})
    rows = []
    for name, path in runs.items():
        # Restrict what the system can return, keeping the same ideal ranking and recall denominator.
        run = [
            doc
            for doc in ir_measures.read_trec_run(str(path))
            if candidates is None or (doc.query_id, doc.doc_id) in candidates
        ]
        got = {(m.query_id, str(m.measure)): m.value for m in ir_measures.iter_calc(MEASURES, qrels, run)}
        for qid in judged_qids:
            for measure in map(str, MEASURES):
                rows.append(
                    {"run": name, "qid": qid, "measure": measure, "value": got.get((qid, measure), 0.0)}
                )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, digits: int = 3) -> str:
    header = ["run", *df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, row in df.iterrows():
        lines.append("| " + " | ".join([str(name), *(f"{v:.{digits}f}" for v in row)]) + " |")
    return "\n".join(lines)


def summarize(per_query: pd.DataFrame) -> pd.DataFrame:
    table = per_query.pivot_table(index="run", columns="measure", values="value", aggfunc="mean")
    return table[[str(m) for m in MEASURES]].sort_values(str(MEASURES[0]), ascending=False)
