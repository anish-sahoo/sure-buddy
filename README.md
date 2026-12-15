<img width="468" height="343" alt="image" src="https://github.com/user-attachments/assets/c9397442-93f9-4854-896d-218c242f1148" />

# Sure, Buddy

Given a thesis, find PubMed papers that contradict it and rank the strongest contradictions first.

**[Read the report](report/main.pdf)** · CS6200 Information Retrieval · Anish Sahoo, Jirath Lojanarungsiri, Rohan Parikh

We recommend **pooling four searches and reranking with Clef-flash**. Take the top 15 papers
from each search: BM25 on the thesis, its negation and generated counter-claims, plus dense
retrieval on the thesis. Remove duplicates before reranking.

| Method | Test nDCG@10 | P@10 | MAP |
|---|---:|---:|---:|
| Dense retrieval alone | 0.525 | 0.519 | 0.389 |
| Clef-flash on original and negated BM25 | 0.500 | 0.410 | 0.204 |
| Fine-tuned classifier on the full pool | 0.638 | 0.576 | 0.579 |
| LLM with narrative on the full pool | 0.703 | **0.652** | 0.643 |
| Clef-flash on the full pool | **0.723** | 0.638 | **0.659** |

## Reproduce the results

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/).
The saved rankings and judgments are enough. You don't need API keys, a GPU or the full corpus.

```sh
uv sync --locked
uv run scripts/evaluate.py --split test
uv run scripts/evaluate.py --split test --bm25-only
```

The first evaluation scores all runs on the 21 test queries and reports label agreement
across all shared judgments. The second restricts rerankers to the 516 test pairs from
original and negated BM25. Both use the same relevance judgments. Omit `--split test`
to include the nine development queries. Each command prints its output directory under
`outputs/evaluate/`, including per-query scores and plots.

## Data

- [Queries](data/queries.jsonl): 30 claims with narratives, reformulations and split assignments.
- [Judged pool](data/pools.jsonl): 1,241 query-paper pairs with titles, abstracts, PubMed IDs and source ranks.
- [Human judgments](data/judgments.jsonl): one complete set and 387 independent second judgments across ten queries. [Qrels](data/qrels.txt) use the first judge's grades.
- [Model labels](data/model_labels.jsonl): Clef-flash and two LLM prompts, each covering the full pool.
- [Rankings](runs/): TREC run files for retrieval and reranking.

Grades range from 0 (no contradiction) to 3 (direct contradiction). P@10 and MAP count
grades 2 and 3 as relevant. Stance distinguishes contradicting, neutral and supporting papers.

See [experiment notes](NOTES.md) to regenerate rankings or train the classifier.
To rebuild the report, run `latexmk -cd -pdf report/main.tex`.
