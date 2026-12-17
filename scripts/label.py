import argparse
from collections import Counter

import pandas as pd

from surebuddy.clients.base import query_cost
from surebuddy.config import CFG
from surebuddy.judging.annotation import merge
from surebuddy.judging.clef import ClefJudge
from surebuddy.judging.llm import judge_from_env
from surebuddy.reporting.run import Run
from surebuddy.schema import Judgment, read_jsonl, read_pools, read_queries, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge model judgments into data/model_labels.jsonl. Set SUREBUDDY_LLM_PROMPT "
        "and SUREBUDDY_LLM_MODEL to override the LLM defaults."
    )
    parser.add_argument("--labeler", choices=["clef", "llm"], required=True)
    parser.add_argument("--qids", nargs="*", help="default: every query with a pool")
    args = parser.parse_args()

    pools = read_pools(CFG.paths.pools)
    queries = [q for q in read_queries(CFG.paths.queries) if q.qid in pools]
    if args.qids:
        if unknown := set(args.qids) - {q.qid for q in queries}:
            parser.error(f"no pooled queries for {sorted(unknown)}")
        queries = [q for q in queries if q.qid in args.qids]
    if not queries:
        parser.error("no pooled queries to label")

    judge = ClefJudge() if args.labeler == "clef" else judge_from_env()
    name = judge.annotator
    out = Run("label", name, extra_config={"labeler": args.labeler, "annotator": name, **judge.run_config})
    labels, costs = [], []
    for q in queries:
        docs = pools[q.qid]
        with query_cost(q.qid, len(docs), judge.client.usage) as row:
            batch = judge.label_all(q, docs)
        costs.append(row)
        labels += batch
        grades = Counter(lab.judgment.grade for lab in batch)
        print(f"{q.qid}: {len(batch)} docs, grades {dict(sorted(grades.items()))}")

    new = [lab.judgment for lab in labels]
    write_jsonl(CFG.paths.model_labels, merge(read_jsonl(CFG.paths.model_labels, Judgment), new))
    out.save_table("labels", pd.DataFrame([lab.to_row() for lab in labels]).set_index(["qid", "doc_id"]))
    cost = pd.DataFrame(costs).set_index("qid")
    out.save_table("per_query_cost", cost)
    totals = cost.sum(numeric_only=True).to_dict()
    totals["seconds_per_doc"] = totals["seconds"] / max(totals["docs"], 1)
    out.save_json("cost_summary", totals)
    out.link_latest()
    print(f"merged {len(new)} labels into {CFG.paths.model_labels}; details in {out.dir}")
    print(totals)


if __name__ == "__main__":
    main()
