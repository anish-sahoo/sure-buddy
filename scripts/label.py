"""Label every pooled doc with a model judge, for comparing model labels with human ones.

    uv run scripts/label.py --labeler clef
    uv run scripts/label.py --labeler clef --qids q01 q02

Labels are merged into data/model_labels.jsonl (kept apart from the human judgments so
they never end up in the qrels). scripts/evaluate.py reports their agreement with each
human annotator. Per-doc probabilities and per-query time and tokens go to outputs/label/.
"""

import argparse

import pandas as pd

from surebuddy.config import CFG
from surebuddy.judging.annotation import merge
from surebuddy.judging.clef import ClefJudge
from surebuddy.reporting.run import Run
from surebuddy.schema import Judgment, read_jsonl, read_pools, read_queries, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--labeler", choices=["clef"], required=True)
    parser.add_argument("--qids", nargs="*", help="default: every query with a pool")
    args = parser.parse_args()

    pools = read_pools(CFG.paths.pools)
    queries = [q for q in read_queries(CFG.paths.queries) if q.qid in pools]
    if args.qids:
        queries = [q for q in queries if q.qid in args.qids]

    judge = ClefJudge()
    out = Run("label", args.labeler, extra_config={"labeler": args.labeler})
    labels, costs = [], []
    for q in queries:
        before = judge.client.usage.snapshot()
        start = pd.Timestamp.now()
        batch = judge.label_all(q, pools[q.qid])
        after = judge.client.usage.snapshot()
        labels += batch
        costs.append(
            {
                "qid": q.qid,
                "docs": len(batch),
                "seconds": (pd.Timestamp.now() - start).total_seconds(),
                **{k: after[k] - before[k] for k in after},
            }
        )
        grades = pd.Series([lab.grade for lab in batch]).value_counts().sort_index().to_dict()
        print(f"{q.qid}: {len(batch)} docs, grades {grades}")

    new = [lab.to_judgment() for lab in labels]
    write_jsonl(CFG.paths.model_labels, merge(read_jsonl(CFG.paths.model_labels, Judgment), new))
    out.save_table("labels", pd.DataFrame([lab.to_row() for lab in labels]).set_index(["qid", "doc_id"]))
    cost = pd.DataFrame(costs).set_index("qid")
    out.save_table("per_query_cost", cost)
    totals = cost.sum(numeric_only=True).to_dict()
    totals["seconds_per_doc"] = totals["seconds"] / max(totals["docs"], 1)
    out.save_json("cost_summary", totals)
    print(f"merged {len(new)} labels into {CFG.paths.model_labels}; details in {out.dir}")
    print(totals)


if __name__ == "__main__":
    main()
