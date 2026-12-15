"""Ranking metrics over TREC runs and qrels."""

from pathlib import Path

import ir_measures
import pandas as pd
from ir_measures import AP, Judged, P, nDCG

from ..judging.rubric import REL_THRESHOLD

# nDCG uses graded labels; P@10 and AP count grade >= REL_THRESHOLD as relevant.
# Judged@10 is the share of the top 10 that has a label; below 1.0 the other numbers are underestimates.
MEASURES = [nDCG @ 10, P(rel=REL_THRESHOLD) @ 10, AP(rel=REL_THRESHOLD), Judged @ 10]


def evaluate(
    qrels_path: Path,
    runs: dict[str, Path],
    qids: set[str] | None = None,
    candidates: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Per-query metrics, long format: run, qid, measure, value.

    A query in the qrels that a run returns nothing for scores 0 instead of being skipped.
    """
    qrels = [q for q in ir_measures.read_trec_qrels(str(qrels_path)) if not qids or q.query_id in qids]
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
    """Render a summary table as GitHub markdown, for the report and the terminal."""
    header = ["run", *df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, row in df.iterrows():
        lines.append("| " + " | ".join([str(name), *(f"{v:.{digits}f}" for v in row)]) + " |")
    return "\n".join(lines)


def summarize(per_query: pd.DataFrame) -> pd.DataFrame:
    """Mean of each measure per run."""
    table = per_query.pivot_table(index="run", columns="measure", values="value", aggfunc="mean")
    return table[[str(m) for m in MEASURES]].sort_values(str(MEASURES[0]), ascending=False)
