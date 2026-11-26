"""Run first-stage retrieval and build the judging pool.

Writes runs/bm25_orig.trec (thesis), runs/bm25_neg.trec (negated thesis) and, once queries
have counterclaims, runs/counterclaim.trec. Then pools the top CFG.pool.depth docs from every
run in CFG.pool.runs that exists in runs/ (dense.trec comes from the dense retriever) into
data/pools.jsonl.

    uv run scripts/retrieve_and_pool.py
    uv run scripts/retrieve_and_pool.py --smoke      # use data/corpus_smoke/, write there too
"""

import argparse

from surebuddy.config import CFG
from surebuddy.corpus.build import load_corpus
from surebuddy.retrieval.base import run_multi, run_texts
from surebuddy.retrieval.bm25 import BM25Retriever
from surebuddy.retrieval.pooling import build_pools
from surebuddy.schema import read_queries, read_run, write_jsonl, write_run


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--smoke", action="store_true", help="work in data/corpus_smoke/")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    corpus_dir = CFG.paths.data / "corpus_smoke" if args.smoke else CFG.paths.corpus_dir
    runs_dir = corpus_dir / "runs" if args.smoke else CFG.paths.runs
    pools_path = corpus_dir / "pools.jsonl" if args.smoke else CFG.paths.pools

    corpus = load_corpus(corpus_dir / "corpus.parquet", ["doc_id", "title", "abstract"])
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

    available = {n: read_run(p) for n in CFG.pool.runs if (p := runs_dir / f"{n}.trec").exists()}
    missing = [n for n in CFG.pool.runs if n not in available]
    if missing:
        print(f"not in pool yet (no run file): {', '.join(missing)}")
    entries = build_pools(available, corpus, CFG.pool.depth)
    write_jsonl(pools_path, entries)

    sizes = {}
    for e in entries:
        sizes[e.qid] = sizes.get(e.qid, 0) + 1
    print(f"wrote {len(entries)} pool entries to {pools_path} from runs: {', '.join(available)}")
    for qid, n in sorted(sizes.items()):
        print(f"  {qid}: {n} docs")


if __name__ == "__main__":
    main()
