# Paper View: project notes

Notes for the team (and any agent working in this repo). The plan will change, so update this file when it does. For code details, read the code or run a script with `--help`.

## 1. Goal

Normal search ranks papers by how well they match what you typed. When you're writing a paper you often want the opposite (the papers that disagree with your thesis), and search engines are bad at finding those. So our task is:

> Given a thesis, return papers that contradict it, ranked by how strongly they contradict it.

```
  "Eating sugar makes children hyperactive."
                     │
                     ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 1. Wolraich 1995 meta-analysis: no effect on behavior     │  grade 3
  │ 2. Hoover & Milich 1994: it's the parents' expectations  │  grade 3
  │ 3. ... a study with mixed results                         │  grade 1
  │    (papers that support the claim, or are just on topic,  │
  │     should not be near the top)                           │
  └──────────────────────────────────────────────────────────┘
```


It's our CS6200 (Information Retrieval) final project. The main deliverable is an evaluation set for this task (queries, narratives and judged results), plus experiments comparing different ways of solving it. We're going for the A tier of the grade contract.

## 2. Inputs and outputs

The input is a query: a claim in one or two sentences, written the way an author would state a paper's main argument, plus a narrative that says what counts as contradicting it.

| Field | Example |
|---|---|
| thesis | Cracking your knuckles gives you arthritis. |
| narrative | Relevant documents find no link between knuckle cracking and arthritis. |
| negated | Knuckle cracking is not associated with arthritis of the hand. |
| search | `"knuckle cracking" OR (knuckle AND crack*)` (only used to build the corpus) |

The output is a ranked list of PubMed papers (title and abstract), strongest contradiction first.

We judge each retrieved paper by hand:

| Grade | Meaning | Stance |
|---|---|---|
| 3 | Directly refutes the thesis | C |
| 2 | Contradicts a major part of it | C |
| 1 | Mixed results, or contradicts a minor part | C |
| 0 | Supports it, is neutral, or is off topic | S or N |

Testing a system means running it on our queries and comparing its ranking with those grades (section 4).

## 3. How we get there

```mermaid
flowchart LR
    Q[30 queries] --> C[(PubMed corpus<br/>~300k abstracts)]
    C --> R1[BM25<br/>thesis]
    C --> R2[BM25<br/>negated thesis]
    C --> R3[BM25<br/>LLM counter-claims]
    C --> R4[Dense<br/>embeddings]
    R1 & R2 & R3 & R4 --> P[Pool<br/>top 15 of each run]
    P --> H[Human judging<br/>grade 0-3 + stance]
    P --> M1[LLM judge]
    P --> M2[Clef Flash<br/>decision model]
    P --> M3[Fine-tuned<br/>classifier]
    M1 & M2 & M3 --> E[Reranked lists]
    H --> V{Evaluate}
    E --> V
    R1 & R2 & R3 & R4 --> V
```


The corpus is PubMed only. Each query's search pulls in papers on its topic, and we mix in random PubMed abstracts as distractors so retrieval isn't too easy.

The first stage finds candidates. Plain BM25 on the thesis is the baseline, and we expect it to do badly because it finds papers that agree. The negated thesis, the LLM-written counter-claims and dense embeddings are each an attempt to pull up papers that disagree.

The pool is the union of every first-stage run's top results. We judge everything in the pool, so every system gets scored on papers that have labels.

Three rerankers then reorder the pool by how strongly they think each paper contradicts the thesis. The LLM judge is a prompted chat model that returns a grade. Clef Flash is Cloudflare's decision model; it answers typed questions (grade, stance) with probabilities, which makes it fast and cheap. The classifier is a pretrained NLI cross-encoder fine-tuned on outside claim/contradiction data.

## 4. How we check quality

```
                    ┌───────────────────────────────┐
                    │  Human judgments  (qrels)     │ ◄── ground truth
                    └──────────────┬────────────────┘
          ┌────────────────────────┼─────────────────────────┐
          ▼                        ▼                         ▼
  ┌───────────────┐      ┌───────────────────┐      ┌────────────────────┐
  │ Ranking       │      │ Label agreement   │      │ Cost               │
  │ quality       │      │                   │      │                    │
  │ nDCG@10       │      │ human vs human    │      │ $ per query        │
  │ P@10, MAP     │      │ human vs LLM      │      │ seconds per query  │
  │ Judged@10     │      │ human vs Clef     │      │ human minutes      │
  └───────────────┘      │ LLM vs Clef       │      └────────────────────┘
                         └───────────────────┘
```


nDCG@10 uses the graded labels and is the main number we report. P@10 and MAP count grade 2 or higher as relevant. Judged@10 should be 1.0; anything lower means a system returned papers nobody judged, so its scores are too low.

We also need to know if our own labels hold up. Two people judge the same ten queries, and we report weighted kappa for grades and plain kappa for stance.

To see whether a model could replace a human judge, we compare LLM and Clef labels with ours and with each other, and look at what each one costs in money and time.

We only tune prompts, thresholds and calibration on the dev queries. The numbers in the report come from the test queries, and nothing trains on a test query.

For the error analysis we take at least 10 queries, look at where each method goes wrong, and sort the failures into groups: supporting papers ranked high, partial contradictions missed, getting fooled by negation words, vocabulary mismatch ("willpower" vs "ego depletion"), and whatever else shows up.

## 5. What to run, in order

```mermaid
flowchart TD
    A["Write queries<br/>data/queries.jsonl"] --> B["scripts/build_corpus.py<br/>once, then freeze"]
    B --> D["scripts/dense_retrieve.py<br/>runs/dense.trec, dense_neg.trec"]
    B --> C["scripts/retrieve_and_pool.py<br/>BM25 + counter-claim runs, merges dense.trec"]
    D --> C
    C --> F["scripts/annotation.py export / import<br/>spreadsheet judging"]
    C --> R["scripts/judge.py<br/>terminal judging, timed"]
    F --> H["data/judgments.jsonl<br/>data/qrels.txt"]
    R --> H
    R --> T["data/judging_log.jsonl<br/>seconds per label"]
    C --> I["scripts/rerank.py --method clef / llm / classifier"]
    C --> L["scripts/label.py --labeler clef / llm<br/>data/model_labels.jsonl"]
    J["scripts/train_classifier.py"] --> I
    H --> K["scripts/evaluate.py<br/>metrics, agreement, plots"]
    L --> K
    I --> K
```

How the package is laid out. Scripts are thin wrappers; the logic lives in `src/surebuddy/`.

```mermaid
flowchart LR
    subgraph scripts
      S1[build_corpus]
      S2[dense_retrieve]
      S3[retrieve_and_pool]
      S4[annotation / judge]
      S5[label / rerank]
      S6[train_classifier]
      S7[evaluate]
    end
    subgraph surebuddy
      corpus[corpus/<br/>PubMed fetch, build]
      retrieval[retrieval/<br/>bm25, dense, pooling]
      judging[judging/<br/>rubric, annotation, review,<br/>llm judge, clef judge]
      rerank[rerank/<br/>base loop + clef, llm,<br/>classifier]
      classifier[classifier/<br/>data, model, plots]
      clients[clients/<br/>LLMClient, ClefClient, Usage]
      evaluation[evaluation/<br/>metrics, agreement]
      reporting[reporting/<br/>Run output folders, viz]
      schema[schema.py + config.py]
    end
    S1 --> corpus
    S2 & S3 --> retrieval
    S4 --> judging
    S5 --> rerank & judging
    S6 --> classifier
    S7 --> evaluation & reporting
    rerank --> judging & classifier
    judging --> clients
```


- `--smoke` on the first two scripts runs everything on a 5k-doc corpus in a couple of minutes.
- Settings are in `src/surebuddy/config.py` and API keys go in `.env` (see `.env.example`).
- Each script run writes to `outputs/<script>/<timestamp>_<name>/`, which isn't in git. Copy any figure you want for the report.
- `scripts/label.py` writes model labels to `data/model_labels.jsonl`, and `scripts/evaluate.py` reports their agreement with each human judge. Per-doc probabilities, time and tokens go to `outputs/label/`.
- A new reranker is one file, `src/surebuddy/rerank/<method>.py`, with a `make_reranker()` function.
- The classifier needs the `train` extra (`uv sync --extra train`). `scripts/train_classifier.py --name <run>` trains it; `--limit 500 --epochs 1` is a quick smoke run, and `--replot <run dir>` redraws an old run's figures without retraining. Each run keeps per-step and per-epoch logs, validation predictions for every epoch, and every figure as `.png` and `.pdf` under `plots/`.
- `scripts/rerank.py --method classifier --name finetuned` reranks with the newest training run's checkpoint. `SUREBUDDY_CLASSIFIER_ZERO_SHOT=1 ... --name zeroshot` uses the base model for the ablation.
- LLM calls use the Chat Completions API, because it's the one that works on both Cloudflare (including Workers AI models) and OpenRouter.

## 6. Team

| Who | Owns |
|---|---|
| Anish | Shared code, corpus, BM25 runs, pooling, Clef Flash (reranker + labeling experiment) |
| Bart / Rohan (teammate 1) | LLM judge and its prompt variants, negated + counter-claim queries |
| Bart / Rohan (teammate 2) | Dense retrieval, fine-tuned classifier |
| Everyone | 10 queries each, judging own queries, second-judging, error analysis on own method, report sections |


(Fill in which teammate is which.)

## 7. Grade contract

| Tier | Adds |
|---|---|
| B | 20 queries, BM25 + negated BM25 pools, all pooled docs judged, LLM-judge reranker, nDCG/P@10/MAP, report |
| B+ | 30 queries, 10 double-judged with kappa, LLM vs human agreement, 2+ prompt variants, dense retrieval |
| A- | Fine-tuned classifier as a reranker, compared with the LLM judge on quality, cost and latency |
| A | Clef labeling experiment (agreement + time + cost), LLM counter-claim queries vs negation, error analysis on 10+ queries |

## 8. What's left

```
 DONE   ✔ repo, config, corpus builder, BM25, dense, pooling, annotation
          tools, evaluation, plots
        ✔ 30 queries, frozen corpus (Drive link in README), pool of 1,241
          docs from BM25, counter-claim and dense runs, all labeled
        ✔ Clef, LLM judge (2 prompts) and classifier (zero-shot + fine-tuned)
          reranked and labeled on the full pool; report results updated
        ✔ error analysis for BM25, dense and the rerankers

 TODO
 ┌ Judging ───────────────────────────────────────────────────────────┐
 │ □ second judge: 150 sampled papers with scripts/judge.py (kappa +  │
 │   timed human cost), then rerun scripts/evaluate.py and fill the   │
 │   report TODOs                                                     │
 └────────────────────────────────────────────────────────────────────┘
 ┌ Write-up ──────────────────────────────────────────────────────────┐
 │ □ presentation slide                                               │
 │ □ final report pass; publish data                                  │
 └────────────────────────────────────────────────────────────────────┘
```

## 9. Decisions so far

- We keep reviews and meta-analyses.
- PubMed doesn't need an API key.
- Model labels (Clef, LLM) live in `data/model_labels.jsonl` and never go into the qrels.
- Clef's label is its most likely grade, set to 0 when its stance isn't C (the rubric rule). The Clef reranker sorts by Clef's probability-weighted grade (its `score`), which breaks ties within a grade.
- The qrels use each query owner's labels. Second-judge labels are only for measuring agreement.
- The classifier is `cross-encoder/nli-deberta-v3-base` fine-tuned on outside data only: SciFact and HealthVer train splits, validated on their dev splits. Labels map SUPPORT/Supports to entailment, CONTRADICT/Refutes to contradiction, and SciFact NEI/HealthVer Neutral to neutral. It never sees our queries.
- The classifier reranker scores by P(contradiction). It has no 0-3 grade head, so there is no expected grade like Clef's.
- Epoch 0 of every training run is the zero-shot base model, and the kept checkpoint is the epoch with the best validation macro F1.
- The zero-shot toggle is an environment variable because `make_reranker()` takes no arguments.
- Classifier cost is local compute only ($0). `cost_summary.json` records the device, model path and load time next to seconds per query, so its latency can be compared with the API rerankers.
- HealthVer is all COVID-19 claims, and our theses are general health claims. Mention this domain shift in the report.
- A limitation to mention in the report: the corpus only has papers our PubMed searches found, so those searches put a ceiling on recall.
- The LLM judge runs `@cf/openai/gpt-oss-120b` on Cloudflare Workers AI (unified billing), with low reasoning effort. We use a non-Claude model because Claude wrote the counter-claims. `SUREBUDDY_LLM_PROMPT` picks `graded` or `graded_narrative`.
- Workers AI rate-limits unified billing per account. Run one API job at a time; Clef needed 2 workers and the LLM judge 4 (now the defaults in `config.py`). Retries print to the terminal, so a throttled run is visible.
- The second judge uses `scripts/judge.py` on a fixed random sample of 15 pooled papers from each of 10 random queries (`q02 q09 q10 q13 q14 q16 q17 q25 q28 q29`, 5 dev and 5 test), 150 papers in all. 150 pairs is enough for a stable kappa. Its per-label seconds are the human cost figure. The judge sees no model suggestions, so the kappa stays independent.
