"""Build data/corpus/corpus.parquet from PubMed. Run once, after queries.jsonl is final.

uv run scripts/build_corpus.py            # full build (~300k docs)
uv run scripts/build_corpus.py --smoke    # ~5k docs into data/corpus_smoke/ as a quick check
"""

import argparse

from surebuddy.config import CFG, SECRETS
from surebuddy.corpus.build import build_corpus
from surebuddy.corpus.pubmed import EUtils
from surebuddy.schema import read_queries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--smoke", action="store_true", help="small build into data/corpus_smoke/")
    parser.add_argument("--refresh", action="store_true", help="ignore cached E-utilities responses")
    args = parser.parse_args()

    cfg, out_dir = CFG.corpus, CFG.paths.corpus_dir
    if args.smoke:
        cfg = cfg.model_copy(
            update={"target_size": 5_000, "pmids_per_term": 100, "baseline_files": cfg.baseline_files[-1:]}
        )
        out_dir = CFG.paths.data / "corpus_smoke"

    queries = read_queries(CFG.paths.queries)
    eutils = EUtils(CFG.paths.raw / "eutils", SECRETS.ncbi_api_key, refresh=args.refresh)
    df = build_corpus(queries, cfg, out_dir, CFG.paths.raw, eutils)
    print(df["source"].value_counts().to_string())
    print(f"wrote {len(df):,} docs to {out_dir / 'corpus.parquet'}")


if __name__ == "__main__":
    main()
