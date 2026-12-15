"""Judge pooled papers one at a time in the terminal, blind, with each label's time recorded.

    uv run scripts/judge.py --annotator anish                 # 15 random papers from each of the 10 queries
    uv run scripts/judge.py --annotator anish --per-query 0   # every pooled paper of those queries
    uv run scripts/judge.py --annotator anish --qids q04 q07
    uv run scripts/judge.py --annotator anish --status

By default each query contributes a fixed random sample of 15 pooled papers (150 in total),
which is enough for a stable kappa. Papers come in a fixed shuffled order with no run names,
ranks, model labels or other judges' labels. Every answer is saved right away to
data/judgments.jsonl under your name, and the seconds it took go to data/judging_log.jsonl, so
you can quit (q or Ctrl-C) and run the same command again to pick up where you stopped. Quit
before a break so the time log doesn't count it.

Second-judge labels never go into the qrels (the query owner's do); scripts/evaluate.py
reports kappa between the two judges.
"""

import argparse
import random
import shutil
import textwrap
import time
import zlib

from surebuddy.config import CFG
from surebuddy.judging.annotation import JudgingTime, merge
from surebuddy.judging.review import parse_grade_stance
from surebuddy.judging.rubric import guide_text
from surebuddy.schema import Judgment, PoolEntry, read_jsonl, read_pools, read_queries, write_jsonl

# Picked once with random.Random(0).sample over q01-q30, then sorted: 5 dev and 5 test queries.
SECOND_JUDGE_QIDS = ["q02", "q09", "q10", "q13", "q14", "q16", "q17", "q25", "q28", "q29"]


def wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.fill(p, width) for p in text.splitlines() if p.strip())


def sample(entries: list[PoolEntry], k: int) -> list[PoolEntry]:
    """A fixed random sample of k pool entries (all of them when k is 0 or covers the pool).

    Seeded by CFG.seed alone, so every judge gets the same papers and the sample never changes.
    """
    if k <= 0 or k >= len(entries):
        return entries
    ordered = sorted(entries, key=lambda e: e.doc_id)
    return random.Random(f"{CFG.seed}-{ordered[0].qid}").sample(ordered, k)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--annotator", required=True, help="your name, as used in data/queries.jsonl")
    parser.add_argument("--qids", nargs="*", default=SECOND_JUDGE_QIDS)
    parser.add_argument(
        "--per-query", type=int, default=15, help="papers sampled per query; 0 judges the whole pool"
    )
    parser.add_argument("--status", action="store_true", help="show progress and time so far, then exit")
    args = parser.parse_args()

    queries = {q.qid: q for q in read_queries(CFG.paths.queries)}
    pools = read_pools(CFG.paths.pools)
    if unknown := [qid for qid in args.qids if qid not in pools]:
        raise SystemExit(f"no pool for {unknown}")
    if owned := [qid for qid in args.qids if queries[qid].owner == args.annotator]:
        print(f"warning: you own {owned}; your labels there replace the qrels, not second-judge them")

    judgments = read_jsonl(CFG.paths.judgments, Judgment)
    times = read_jsonl(CFG.paths.judging_log, JudgingTime)
    done = {(j.qid, j.doc_id) for j in judgments if j.annotator == args.annotator}
    items = [e for qid in args.qids for e in sample(pools[qid], args.per_query)]
    random.Random(zlib.crc32(args.annotator.encode()) + CFG.seed).shuffle(items)
    todo = [e for e in items if (e.qid, e.doc_id) not in done]
    mine = [t for t in times if t.annotator == args.annotator and t.qid in args.qids]
    spent = sum(t.seconds for t in mine)
    print(f"{len(items) - len(todo)}/{len(items)} judged, {spent / 60:.1f} minutes logged")
    if args.status or not todo:
        return

    width = min(shutil.get_terminal_size().columns, 100)
    print("\n" + guide_text())
    print("\nAnswer with a grade and stance like '2 C' or '0 N', add a rationale after '|' if you")
    print("want ('2 C | only adults studied'), or q to quit.")
    for i, entry in enumerate(todo, start=len(items) - len(todo) + 1):
        q = queries[entry.qid]
        print("\n" + "=" * width)
        print(f"[{i}/{len(items)}] {entry.qid}  THESIS: {q.thesis}")
        print(wrap(f"NARRATIVE: {q.narrative}", width))
        print("-" * width)
        print(wrap(entry.title, width) + "\n")
        print(wrap(entry.abstract or "(no abstract)", width))
        start = time.perf_counter()
        while True:
            try:
                answer = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                answer = "q"
            if answer.lower() == "q":
                print(f"\nstopped at {i - 1}/{len(items)}; run the same command to continue")
                return
            label, _, rationale = answer.partition("|")
            try:
                grade, stance = parse_grade_stance(label)
                break
            except ValueError as e:
                print(f"  {e}")
        seconds = time.perf_counter() - start
        new = Judgment(
            qid=entry.qid,
            doc_id=entry.doc_id,
            grade=grade,
            stance=stance,
            annotator=args.annotator,
            rationale=rationale.strip(),
        )
        judgments = merge(judgments, [new])
        write_jsonl(CFG.paths.judgments, judgments)
        times.append(
            JudgingTime(qid=entry.qid, doc_id=entry.doc_id, annotator=args.annotator, seconds=seconds)
        )
        write_jsonl(CFG.paths.judging_log, times)
    print(f"\nall {len(items)} judged")


if __name__ == "__main__":
    main()
