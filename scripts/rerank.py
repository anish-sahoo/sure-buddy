import argparse
import importlib
import time

from surebuddy.config import CFG
from surebuddy.reporting.run import Run
from surebuddy.rerank.base import rerank
from surebuddy.schema import read_pools, read_queries, write_run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rerank pooled papers and write runs/<method>[_<name>].trec."
    )
    parser.add_argument("--method", required=True, help="module name in surebuddy/rerank/")
    parser.add_argument("--name", default="", help="suffix for the run name, e.g. a prompt variant")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    args = parser.parse_args()

    module_name = f"surebuddy.rerank.{args.method}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name != module_name:
            raise
        raise SystemExit(f"no reranker yet: create src/surebuddy/rerank/{args.method}.py") from e

    queries = [q for q in read_queries(CFG.paths.queries) if args.split in ("all", q.split)]
    run_name = f"{args.method}_{args.name}" if args.name else args.method
    start = time.perf_counter()
    reranker = module.make_reranker()
    load_seconds = time.perf_counter() - start
    run, costs = rerank(reranker, queries, read_pools(CFG.paths.pools))
    if not run:
        parser.error("no pooled queries to rerank")
    write_run(CFG.paths.runs / f"{run_name}.trec", run, run_name)

    config = {"method": args.method, "split": args.split, **getattr(reranker, "run_config", {})}
    out = Run("rerank", run_name, extra_config=config)
    out.save_table("per_query_cost", costs)
    totals = costs.sum(numeric_only=True).to_dict()
    totals["seconds_per_query"] = float(costs["seconds"].mean())
    totals["load_seconds"] = load_seconds
    for attr in ("device", "model_path"):
        if value := getattr(reranker, attr, None):
            totals[attr] = value
    out.save_json("cost_summary", totals)
    out.link_latest()
    print(f"wrote runs/{run_name}.trec ({len(run)} queries); cost details in {out.dir}")
    print(totals)


if __name__ == "__main__":
    main()
