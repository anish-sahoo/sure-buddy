"""Judging: a local web page, or sheets.

    uv run scripts/annotation.py serve --annotator bart                  # judge in the browser
    uv run scripts/annotation.py export --annotator anish                # queries you own
    uv run scripts/annotation.py export --annotator anish --qids q04 q07 # second-judging
    uv run scripts/annotation.py import filled.csv --annotator anish
    uv run scripts/annotation.py status

The page (see JUDGING.md) saves each label as you go. Sheets go to outputs/annotation/.
Open them in Sheets or Excel, fill grade (0-3), stance (C/N/S) and optionally rationale,
export back to CSV and import. Both update data/judgments.jsonl and regenerate
data/qrels.txt from each query owner's labels.
"""

import argparse
import zlib
from datetime import datetime
from pathlib import Path

from surebuddy.config import CFG
from surebuddy.judging import annotation
from surebuddy.judging.app import JudgingStore, serve
from surebuddy.judging.rubric import guide_text
from surebuddy.schema import Judgment, read_jsonl, read_pools, read_queries, write_jsonl, write_qrels


def export(args) -> None:
    queries = read_queries(CFG.paths.queries)
    qids = args.qids or [q.qid for q in queries if q.owner == args.annotator]
    if not qids:
        raise SystemExit(f"{args.annotator} owns no queries; pass --qids")
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    out = CFG.paths.outputs / "annotation" / f"{args.annotator}_{stamp}.csv"
    seed = zlib.crc32(args.annotator.encode()) + CFG.seed
    n = annotation.export_sheet(queries, read_pools(CFG.paths.pools), qids, out, seed)
    print(guide_text())
    print(f"\nwrote {n} rows for {', '.join(qids)} to {out}")


def import_(args) -> None:
    new = annotation.import_sheet(Path(args.file), args.annotator, allow_partial=args.partial)
    judgments = annotation.merge(read_jsonl(CFG.paths.judgments, Judgment), new)
    write_jsonl(CFG.paths.judgments, judgments)
    qrels, warnings = annotation.select_qrels(read_queries(CFG.paths.queries), judgments)
    write_qrels(CFG.paths.qrels, qrels)
    for w in warnings:
        print("warning:", w)
    print(f"imported {len(new)} judgments; qrels now has {len(qrels)} labels")


def serve_(args) -> None:
    store = JudgingStore(
        args.annotator,
        read_queries(CFG.paths.queries),
        read_pools(CFG.paths.pools),
        CFG.paths.judgments,
        CFG.paths.qrels,
        seed=zlib.crc32(args.annotator.encode()) + CFG.seed,
    )
    serve(store, args.port)


def status(_args) -> None:
    judgments = read_jsonl(CFG.paths.judgments, Judgment)
    print(annotation.coverage(read_pools(CFG.paths.pools), judgments).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("export")
    p.add_argument("--annotator", required=True)
    p.add_argument("--qids", nargs="*")
    p.set_defaults(fn=export)

    p = sub.add_parser("import")
    p.add_argument("file")
    p.add_argument("--annotator", required=True)
    p.add_argument("--partial", action="store_true", help="skip rows with no grade yet")
    p.set_defaults(fn=import_)

    p = sub.add_parser("serve", help="judge in the browser at http://127.0.0.1:PORT")
    p.add_argument("--annotator", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=serve_)

    p = sub.add_parser("status")
    p.set_defaults(fn=status)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
