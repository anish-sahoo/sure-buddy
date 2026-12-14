"""Dense first-stage retrieval: embed the corpus once, then write runs/dense.trec.

runs/dense.trec searches with the thesis and is the run the pool uses (CFG.pool.runs).
runs/dense_neg.trec searches with the negated thesis, for comparison with bm25_neg; it is not
pooled unless you add "dense_neg" to CFG.pool.runs. Rerun scripts/retrieve_and_pool.py
afterwards to add the dense run to data/pools.jsonl.

    uv sync --extra dense
    uv run scripts/dense_retrieve.py
    uv run scripts/dense_retrieve.py --smoke            # data/corpus_smoke/, writes there too
    uv run scripts/dense_retrieve.py --rebuild-index    # after changing CFG.dense.model
"""

import argparse
import time

from surebuddy.config import CFG
from surebuddy.corpus.build import load_corpus
from surebuddy.retrieval.base import run_texts
from surebuddy.retrieval.dense import DenseRetriever
from surebuddy.schema import read_queries, write_run


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--smoke", action="store_true", help="work in data/corpus_smoke/")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args()

    corpus_dir = CFG.paths.data / "corpus_smoke" if args.smoke else CFG.paths.corpus_dir
    runs_dir = corpus_dir / "runs" if args.smoke else CFG.paths.runs
    index_dir = corpus_dir / "dense"

    if (index_dir / "meta.json").exists() and not args.rebuild_index:
        dense = DenseRetriever.load(index_dir, CFG.dense)
    else:
        corpus = load_corpus(corpus_dir / "corpus.parquet", ["doc_id", "title", "abstract"])
        start = time.perf_counter()
        dense = DenseRetriever.build(corpus, CFG.dense)
        dense.save(index_dir)
        print(f"embedded {len(corpus)} docs with {CFG.dense.model} in {time.perf_counter() - start:.0f}s")

    queries = read_queries(CFG.paths.queries)
    depth = CFG.dense.depth
    runs = {"dense": run_texts(dense, {q.qid: q.thesis for q in queries}, depth)}
    if negated := {q.qid: q.negated for q in queries if q.negated}:
        runs["dense_neg"] = run_texts(dense, negated, depth)
    for name, run in runs.items():
        write_run(runs_dir / f"{name}.trec", run, name)
        print(f"wrote {runs_dir / name}.trec")


if __name__ == "__main__":
    main()
