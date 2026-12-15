"""Score every run against the qrels, plot the comparison, and report label agreement.

uv run scripts/evaluate.py                    # all runs/*.trec, all judged queries
uv run scripts/evaluate.py --split test
uv run scripts/evaluate.py --split test --bm25-only
uv run scripts/evaluate.py --runs runs/bm25_orig.trec runs/clef.trec
"""

import argparse
from pathlib import Path

from surebuddy.config import CFG
from surebuddy.evaluation.agreement import GRADE_LABELS, STANCE_LABELS, pairwise
from surebuddy.evaluation.metrics import evaluate, markdown_table, summarize
from surebuddy.reporting import viz
from surebuddy.reporting.run import Run
from surebuddy.schema import Judgment, PoolEntry, read_jsonl, read_queries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", nargs="*", type=Path)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Restrict rankings to the original and negated BM25 pool. Defaults to rerankers only.",
    )
    parser.add_argument("--baseline", default="bm25_orig", help="run the per-query plots compare against")
    args = parser.parse_args()

    run_paths = args.runs or sorted(CFG.paths.runs.glob("*.trec"))
    runs = {p.stem: p for p in run_paths}
    qids = {q.qid for q in read_queries(CFG.paths.queries) if args.split in ("all", q.split)}
    candidates = None
    if args.bm25_only:
        if not args.runs:
            runs = {k: v for k, v in runs.items() if k.startswith(("classifier_", "llm_")) or k == "clef"}
        candidates = {
            (entry.qid, entry.doc_id)
            for entry in read_jsonl(CFG.paths.pools, PoolEntry)
            if entry.qid in qids and ("bm25_orig" in entry.found_by or "bm25_neg" in entry.found_by)
        }
        if {qid for qid, _ in candidates} != qids:
            raise SystemExit("missing BM25 candidates for one or more queries")
        print(f"BM25 pool: {len(candidates)} candidates across {len(qids)} queries")
    per_query = evaluate(CFG.paths.qrels, runs, qids, candidates)
    if per_query.empty:
        raise SystemExit("no judged queries to evaluate yet")
    summary = summarize(per_query)

    name = f"{args.split}_bm25" if args.bm25_only else args.split
    out = Run(
        "evaluate", name, extra_config={"runs": list(runs), "split": args.split, "bm25_only": args.bm25_only}
    )
    out.save_table("per_query", per_query.set_index(["run", "qid", "measure"]))
    out.save_table("summary", summary)
    out.save_text("summary.md", markdown_table(summary))
    out.save_fig(viz.system_bars(summary), "system_comparison")
    if args.baseline in runs:
        for name in runs:
            if name != args.baseline:
                fig = viz.per_query_delta(per_query, args.baseline, name, "nDCG@10")
                out.save_fig(fig, f"delta_{name}")

    if not args.bm25_only:
        report_agreement(out)
    print(markdown_table(summary))
    print(f"\nsaved to {out.dir}")


def report_agreement(out: Run) -> None:
    labels = read_jsonl(CFG.paths.judgments, Judgment) + read_jsonl(CFG.paths.model_labels, Judgment)
    report = pairwise(labels)
    if report:
        out.save_json("agreement", {f"{a} vs {b}": r for (a, b), r in report.items()})
        for (a, b), r in report.items():
            out.save_fig(
                viz.confusion(r["grade_confusion"], GRADE_LABELS, b, a, "grade"), f"grade_{a}_vs_{b}"
            )
            out.save_fig(
                viz.confusion(r["stance_confusion"], STANCE_LABELS, b, a, "stance"), f"stance_{a}_vs_{b}"
            )
            print(
                f"{a} vs {b}: n={r['n']} grade QWK={r['grade_qwk']:.3f} stance kappa={r['stance_kappa']:.3f}"
            )


if __name__ == "__main__":
    main()
