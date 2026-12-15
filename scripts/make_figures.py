"""Build the report's data figures from tracked files only (runs/, data/).

    uv run scripts/make_figures.py

Writes vector PDFs to report/figures/, which report/main.tex includes:

    paired_pool.pdf   Clef-flash test nDCG@10 per query, BM25-only pool vs full pool
    sources.pdf       which searches retrieved Clef-flash's top-10 test results
"""

from collections import defaultdict

import ir_measures
import matplotlib.pyplot as plt

from surebuddy.config import CFG, ROOT
from surebuddy.evaluation.metrics import evaluate
from surebuddy.schema import PoolEntry, read_jsonl, read_queries

OUT = ROOT / "report/figures"
RUN = "clef"
SEARCHES = {
    "bm25_orig": "BM25, original",
    "bm25_neg": "BM25, negated",
    "counterclaim": "BM25, counterclaims",
    "dense": "Dense, original",
}
WIDTH = 3.33  # inches, one ACM sigconf column
BLUE, LIGHT_BLUE, GRAY = "#2b6cb0", "#a9c6e8", "#9a9a9a"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def paired_pool(test: set[str], pool: list[PoolEntry]) -> None:
    """Sorted bars of the per-query nDCG@10 change from the BM25-only pool to the full pool."""
    bm25 = {(e.qid, e.doc_id) for e in pool if {"bm25_orig", "bm25_neg"} & e.found_by.keys()}
    runs = {RUN: CFG.paths.runs / f"{RUN}.trec"}
    scores = {}
    for name, candidates in (("bm25", bm25), ("full", None)):
        per_query = evaluate(CFG.paths.qrels, runs, test, candidates)
        ndcg = per_query[per_query["measure"] == "nDCG@10"]
        scores[name] = ndcg.set_index("qid")["value"]
    delta = (scores["full"] - scores["bm25"]).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(WIDTH, 1.7))
    colors = [BLUE if d >= 0 else GRAY for d in delta]
    ax.bar(range(len(delta)), delta.values, width=0.75, color=colors)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(delta.mean(), color="black", linewidth=0.8, linestyle="--")
    ax.text(len(delta) - 0.5, delta.mean() + 0.02, f"mean {delta.mean():.3f}", ha="right", va="bottom")
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(delta) - 0.4)
    ax.set_xlabel("Test queries, sorted by change")
    ax.set_ylabel("Change in nDCG@10")
    fig.savefig(OUT / "paired_pool.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"paired_pool: mean gain {delta.mean():.3f}, improved on {int((delta > 0).sum())}/{len(delta)}")


def sources(test: set[str], pool: list[PoolEntry]) -> None:
    """Stacked bars: top-10 results each search retrieved, split into unique and shared."""
    found_by = {(e.qid, e.doc_id): e.found_by.keys() for e in pool}
    ranked = defaultdict(list)
    for doc in ir_measures.read_trec_run(str(CFG.paths.runs / f"{RUN}.trec")):
        if doc.query_id in test:
            ranked[doc.query_id].append(doc)
    top = [(qid, d.doc_id) for qid, docs in ranked.items() for d in sorted(docs, key=lambda d: -d.score)[:10]]
    unique = dict.fromkeys(SEARCHES, 0)
    shared = dict.fromkeys(SEARCHES, 0)
    for key in top:
        hits = [s for s in SEARCHES if s in found_by[key]]
        for s in hits:
            (unique if len(hits) == 1 else shared)[s] += 1

    labels = [SEARCHES[s] for s in SEARCHES]
    u = [unique[s] for s in SEARCHES]
    sh = [shared[s] for s in SEARCHES]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.6))
    ax.barh(labels, u, height=0.6, color=BLUE, edgecolor="white", linewidth=1, label="Unique to this search")
    ax.barh(
        labels,
        sh,
        left=u,
        height=0.6,
        color=LIGHT_BLUE,
        edgecolor="white",
        linewidth=1,
        label="Also retrieved by another search",
    )
    for i, (a, b) in enumerate(zip(u, sh, strict=True)):
        ax.text(a + b + 1.5, i, str(a + b), va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel(f"Clef-flash top-10 results on test queries (of {len(top)})")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncols=2)
    fig.savefig(OUT / "sources.pdf", bbox_inches="tight")
    plt.close(fig)
    print("sources:", {s: (unique[s] + shared[s], unique[s]) for s in SEARCHES})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test = {q.qid for q in read_queries(CFG.paths.queries) if q.split == "test"}
    pool = [e for e in read_jsonl(CFG.paths.pools, PoolEntry) if e.qid in test]
    paired_pool(test, pool)
    sources(test, pool)


if __name__ == "__main__":
    main()
