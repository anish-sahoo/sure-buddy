import argparse
from collections import Counter

from surebuddy.config import CFG
from surebuddy.corpus.build import load_corpus
from surebuddy.retrieval.base import run_multi, run_texts
from surebuddy.retrieval.bm25 import BM25Retriever
from surebuddy.retrieval.pooling import build_pools
from surebuddy.schema import read_queries, read_run, write_jsonl, write_run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BM25 and pool the available rankings, including dense.trec if present."
    )
    parser.add_argument("--smoke", action="store_true", help="work in data/corpus_smoke/")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    corpus_dir = CFG.paths.data / "corpus_smoke" if args.smoke else CFG.paths.corpus_dir
    runs_dir = corpus_dir / "runs" if args.smoke else CFG.paths.runs
    pools_path = corpus_dir / "pools.jsonl" if args.smoke else CFG.paths.pools

    corpus = load_corpus(corpus_dir / "corpus.parquet")
    index_dir = corpus_dir / "bm25"
    if index_dir.exists() and not args.rebuild_index:
        bm25 = BM25Retriever.load(index_dir)
    else:
        bm25 = BM25Retriever.build(corpus, CFG.bm25)
        bm25.save(index_dir)

    queries = read_queries(CFG.paths.queries)
    depth = CFG.bm25.depth
    runs = {"bm25_orig": run_texts(bm25, {q.qid: q.thesis for q in queries}, depth)}
    if negated := {q.qid: q.negated for q in queries if q.negated}:
        runs["bm25_neg"] = run_texts(bm25, negated, depth)
    if claims := {q.qid: q.counterclaims for q in queries if q.counterclaims}:
        runs["counterclaim"] = run_multi(bm25, claims, depth)
    for name, run in runs.items():
        write_run(runs_dir / f"{name}.trec", run, name)
        print(f"wrote {runs_dir / name}.trec")

    available = {}
    for name in CFG.pool.runs:
        if name in runs:
            available[name] = runs[name]
        elif name not in {"bm25_neg", "counterclaim"} and (path := runs_dir / f"{name}.trec").exists():
            available[name] = read_run(path)
    missing = [n for n in CFG.pool.runs if n not in available]
    if missing:
        print(f"missing runs: {', '.join(missing)}")
    entries = build_pools(available, corpus, CFG.pool.depth)
    write_jsonl(pools_path, entries)

    sizes = Counter(e.qid for e in entries)
    print(f"wrote {len(entries)} pool entries to {pools_path} from runs: {', '.join(available)}")
    for qid, n in sorted(sizes.items()):
        print(f"  {qid}: {n} docs")


if __name__ == "__main__":
    main()
