import argparse
import zlib
from datetime import datetime
from pathlib import Path

from surebuddy.config import CFG
from surebuddy.judging import annotation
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
    pools = read_pools(CFG.paths.pools)
    if unknown := set(qids) - {q.qid for q in queries if q.qid in pools}:
        raise SystemExit(f"no pooled queries for {sorted(unknown)}")
    n = annotation.export_sheet(queries, pools, qids, out, seed)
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


def status(_args) -> None:
    judgments = read_jsonl(CFG.paths.judgments, Judgment)
    print(annotation.coverage(read_pools(CFG.paths.pools), judgments).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export blind CSV sheets, import labels and rebuild qrels, or show coverage."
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

    p = sub.add_parser("status")
    p.set_defaults(fn=status)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
