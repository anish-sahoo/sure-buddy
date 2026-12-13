"""How the thesis and negated-thesis BM25 runs differ, using no human labels.

Compares three BM25 queries per thesis: the thesis (bm25_orig), the negated thesis (bm25_neg) and,
as an ablation, the negated thesis with its negation words removed (neg_stripped), which tests
whether "no"/"not" matter or only the extra wording does. Evidence comes from three places:
  - the runs themselves: overlap, distractors, null-result wording, score from negation words
  - data/seed_labels.jsonl: known papers graded by hand when the queries were written (q01-q09)
  - data/model_labels.jsonl: Clef labels for q01-q09 (model labels, so provisional)

    .venv/bin/python scripts/analyze_bm25.py

Tables and summary.md go to outputs/analyze_bm25/<timestamp>/.
"""

import json
import re
from statistics import mean

import ir_measures
import pandas as pd
from ir_measures import AP, Judged, P, nDCG

from surebuddy.config import CFG
from surebuddy.corpus.build import load_corpus
from surebuddy.evaluation.metrics import markdown_table
from surebuddy.judging.rubric import REL_THRESHOLD
from surebuddy.reporting.run import Run
from surebuddy.retrieval.base import run_texts
from surebuddy.retrieval.bm25 import NEGATORS, BM25Retriever
from surebuddy.schema import read_queries, read_run

RUNS = ["bm25_orig", "bm25_neg", "neg_stripped"]
# Wording that reports a null or negative result. Matched on title + abstract.
NULL_WORDING = re.compile(
    r"\bno (significant |clear |consistent |reliable |meaningful )?(effect|association|evidence|difference|"
    r"relationship|link|benefit|impact)|\bnot (significantly )?(associated|related|linked|effective|improve|"
    r"increase|reduce|support)|\bdid not\b|\bdoes not\b|\bfail(ed|s)? to\b|\bno longer\b|\bnull\b|"
    r"\bunrelated\b|\bnot replicate|\bnon-?significant",
    re.I,
)


def strip_negators(text: str) -> str:
    return " ".join(w for w in text.split() if w.lower().strip(",.;") not in NEGATORS)


def rbo(a: list[str], b: list[str], p: float = 0.9) -> float:
    """Rank-biased overlap (Webber et al. 2010), truncated at len(a): 1 = same ranking, 0 = disjoint.
    With p=0.9 the top 10 carries ~65% of the weight."""
    seen_a, seen_b, total = set(), set(), 0.0
    for d, (x, y) in enumerate(zip(a, b, strict=False), start=1):
        seen_a.add(x)
        seen_b.add(y)
        total += p ** (d - 1) * len(seen_a & seen_b) / d
    return (1 - p) * total


def term_share(bm25: BM25Retriever, text: str, words: set[str], doc_rows: list[int]) -> float:
    """Share of the BM25 score of the given docs that comes from `words` in the query."""
    from_words = total = 0.0
    for w in text.split():
        ids = bm25.tokenizer.tokenize([w], update_vocab=False, return_as="ids", show_progress=False)[0]
        if not ids:
            continue
        s = bm25.model.get_scores(ids)[doc_rows].sum()
        total += s
        if w.lower().strip(",.;") in words:
            from_words += s
    return from_words / total if total else 0.0


def main() -> None:
    queries = read_queries(CFG.paths.queries)
    corpus = load_corpus(CFG.paths.corpus, ["doc_id", "title", "abstract", "source"])
    bm25 = BM25Retriever.load(CFG.paths.bm25_index)
    row_of = {d: i for i, d in enumerate(bm25.doc_ids)}
    runs = {name: read_run(CFG.paths.runs / f"{name}.trec") for name in RUNS[:2]}
    stripped = {q.qid: strip_negators(q.negated) for q in queries}
    runs["neg_stripped"] = run_texts(bm25, stripped, CFG.bm25.depth)
    top = {n: {q: [d for d, _ in r[q]] for q in r} for n, r in runs.items()}
    out = Run("analyze_bm25", extra_config={"runs": RUNS})

    # 1. Per-query differences between the runs (no labels needed)
    rows = []
    for q in queries:
        o, n = top["bm25_orig"][q.qid], top["bm25_neg"][q.qid]
        row = {
            "qid": q.qid,
            "thesis_terms": len(
                bm25.tokenizer.tokenize([q.thesis], update_vocab=False, show_progress=False)[0]
            ),
            "overlap@10": len(set(o[:10]) & set(n[:10])) / 10,
            "rbo": rbo(o, n),
            "same_top1": o[0] == n[0],
            "negator_score_share@10": term_share(bm25, q.negated, NEGATORS, [row_of[d] for d in n[:10]]),
        }
        for name in RUNS:
            docs = top[name][q.qid]
            text = (corpus.loc[docs[:10], "title"] + " " + corpus.loc[docs[:10], "abstract"]).tolist()
            row[f"null_wording@10:{name}"] = mean(bool(NULL_WORDING.search(t)) for t in text)
            row[f"distractors@15:{name}"] = int((corpus.loc[docs[:15], "source"] == "distractor").sum())
        rows.append(row)
    per_query = pd.DataFrame(rows).set_index("qid")
    out.save_table("per_query", per_query)

    # 2. Known papers from the query spec: where does each run rank them?
    seeds = pd.read_json(CFG.paths.data / "seed_labels.jsonl", lines=True)
    title_key = corpus["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True)
    seed_rows = []
    for s in seeds.itertuples():
        key = re.sub(r"[^a-z0-9]+", " ", s.title.lower()).strip()
        match = title_key[title_key.str.contains(key, regex=False)]
        doc = match.index[0] if len(match) else None
        ranks = {n: (top[n][s.qid].index(doc) + 1 if doc in top[n][s.qid] else None) for n in RUNS}
        seed_rows.append(
            {"qid": s.qid, "grade": s.grade, "stance": s.stance, "doc_id": doc, "title": s.title, **ranks}
        )
    seed_ranks = pd.DataFrame(seed_rows)
    out.save_table("seed_ranks", seed_ranks)
    in_corpus = seed_ranks[seed_ranks["doc_id"].notna()]
    contra, support = in_corpus[in_corpus["stance"] == "C"], in_corpus[in_corpus["stance"] == "S"]
    seed_summary = {}
    for n in RUNS:
        best = contra.groupby("qid")[n].min()  # best-ranked contradicting seed per query
        seed_summary[n] = {
            "contradicting_in_top15": int((contra[n] <= 15).sum()),
            "contradicting_in_top100": int(contra[n].notna().sum()),
            "contradicting_mrr": float((1 / best).fillna(0).mean()),
            "supporting_in_top15": int((support[n] <= 15).sum()),
        }
    seed_summary = pd.DataFrame(seed_summary).T
    out.save_table("seed_summary", seed_summary)

    # 3. Provisional scores against Clef's labels (q01-q09 only; model labels, not human)
    labels = [json.loads(line) for line in CFG.paths.model_labels.open()]
    clef_qids = sorted({j["qid"] for j in labels})
    qrels = [ir_measures.Qrel(j["qid"], j["doc_id"], j["grade"]) for j in labels]
    stance = {(j["qid"], j["doc_id"]): j["stance"] for j in labels}
    measures = [nDCG @ 10, P(rel=REL_THRESHOLD) @ 10, AP(rel=REL_THRESHOLD), Judged @ 10]
    clef_rows, clef_per_query = {}, []
    for n in RUNS:
        scored = [ir_measures.ScoredDoc(q, d, s) for q in clef_qids for d, s in runs[n][q]]
        agg = {str(m): v for m, v in ir_measures.calc_aggregate(measures, qrels, scored).items()}
        tags = [stance[(q, d)] for q in clef_qids for d in top[n][q][:10] if (q, d) in stance]
        agg |= {f"{s}@10": tags.count(s) / len(tags) for s in "CNS"}
        clef_rows[n] = agg
        for m in ir_measures.iter_calc([nDCG @ 10], qrels, scored):
            clef_per_query.append({"run": n, "qid": m.query_id, "nDCG@10": m.value})
    clef = pd.DataFrame(clef_rows).T
    out.save_table("clef_provisional", clef)
    clef_pq = pd.DataFrame(clef_per_query).pivot(index="qid", columns="run", values="nDCG@10")
    out.save_table("clef_per_query", clef_pq)

    # 4. Collection statistics for the negation words
    n_docs = len(bm25.doc_ids)
    df_neg = {
        w: float((bm25.model.get_scores(ids) > 0).sum() / n_docs)
        for w in sorted(NEGATORS)
        if (ids := bm25.tokenizer.tokenize([w], update_vocab=False, return_as="ids", show_progress=False)[0])
    }

    pq = per_query
    lines = [
        "# BM25 findings",
        "",
        f"{len(queries)} queries, {n_docs:,} docs. Runs: thesis (bm25_orig), negated thesis (bm25_neg), "
        "negated thesis without negation words (neg_stripped).",
        "",
        "## Run differences (all queries, no labels)",
        f"- top-10 overlap thesis vs negated: mean {pq['overlap@10'].mean():.0%}, "
        f"median {pq['overlap@10'].median():.0%}; RBO mean {pq['rbo'].mean():.2f}; "
        f"same #1 doc in {int(pq['same_top1'].sum())}/{len(pq)}",
        "- null-result wording in top 10: "
        + ", ".join(f"{n} {pq[f'null_wording@10:{n}'].mean():.0%}" for n in RUNS),
        "- distractors in top 15: " + ", ".join(f"{n} {int(pq[f'distractors@15:{n}'].sum())}" for n in RUNS),
        f"- thesis length vs thesis-run distractors: Spearman "
        f"{pq['thesis_terms'].corr(pq['distractors@15:bm25_orig'], method='spearman'):.2f}",
        f"- share of the negated run's top-10 score from negation words: mean "
        f"{pq['negator_score_share@10'].mean():.1%}",
        "- docs containing each negation word: " + ", ".join(f"{w} {v:.0%}" for w, v in df_neg.items()),
        "",
        "## Seed papers (q01-q09)",
        f"{len(in_corpus)}/{len(seeds)} seed papers are in the corpus.",
        "",
        markdown_table(seed_summary.astype(float), digits=2),
        "",
        "## Provisional scores, Clef labels (q01-q09)",
        markdown_table(clef),
    ]
    out.save_text("summary.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nstripped queries:", json.dumps(stripped, indent=1)[:600], "...")
    print(f"\ntables in {out.dir}")


if __name__ == "__main__":
    main()
