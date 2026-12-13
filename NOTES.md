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
    B --> C["scripts/retrieve_and_pool.py<br/>BM25 + counter-claim runs, merges dense.trec"]
    D["dense run<br/>runs/dense.trec"] --> C
    C --> F["scripts/annotation.py export<br/>one sheet per judge"]
    F --> G["judge in a spreadsheet"]
    G --> H["scripts/annotation.py import<br/>judgments.jsonl to qrels.txt"]
    C --> I["scripts/rerank.py --method clef / llm / classifier"]
    C --> L["scripts/label.py --labeler clef / llm<br/>data/model_labels.jsonl"]
    L --> K
    J["scripts/train_classifier.py"] --> I
    H --> K["scripts/evaluate.py<br/>metrics, agreement, plots"]
    I --> K
```


- `--smoke` on the first two scripts runs everything on a 5k-doc corpus in a couple of minutes.
- Settings are in `src/surebuddy/config.py` and API keys go in `.env` (see `.env.example`).
- Each script run writes to `outputs/<script>/<timestamp>_<name>/`, which isn't in git. Copy any figure you want for the report.
- `scripts/label.py` writes model labels to `data/model_labels.jsonl`, and `scripts/evaluate.py` reports their agreement with each human judge. Per-doc probabilities, time and tokens go to `outputs/label/`.
- A new reranker is one file, `src/surebuddy/rerank/<method>.py`, with a `make_reranker()` function.
- The classifier needs the `train` extra (`uv sync --extra train`). `scripts/train_classifier.py --name <run>` trains it; `--limit 500 --epochs 1` is a quick smoke run, and `--replot <run dir>` redraws an old run's figures without retraining. Each run keeps per-step and per-epoch logs, validation predictions for every epoch, and every figure as `.png` and `.pdf` under `plots/`.
- `scripts/rerank.py --method classifier --name finetuned` reranks with the newest training run's checkpoint. `SUREBUDDY_CLASSIFIER_ZERO_SHOT=1 ... --name zeroshot` uses the base model for the ablation.
- The LLM judge runs the same way: `SUREBUDDY_LLM_PROMPT=graded_narrative scripts/rerank.py --method llm --name graded_narrative_haiku` reranks, and `scripts/label.py --labeler llm` with the same variables writes its labels for the agreement numbers. Prompts are `graded` (thesis + rubric) and `graded_narrative` (adds the narrative), in `src/surebuddy/judging/llm.py`. `SUREBUDDY_LLM_MODEL` overrides `CFG.llm.model` (default `anthropic/claude-haiku-5.5` on OpenRouter, which needs `OPENROUTER_API_KEY` in `.env`).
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
 DONE   ✔ repo, config, corpus builder, BM25, pooling, annotation tools,
          evaluation, plots
        ✔ LLM and Clef clients, tested against Cloudflare and OpenRouter
        ✔ 9 sample queries, first 300k corpus, first BM25 pool

 TODO
 ┌ Queries ───────────────────────────────────────────────────────────┐
 │ □ assign owners; write 30 queries (replace Q10)                    │
 │ □ set owners, dev/test split, and the 10 double-judged queries     │
 │ □ everyone records minutes spent judging (needed for tier A)       │
 └────────────────────────────────────────────────────────────────────┘
 ┌ Data ──────────────────────────────────────────────────────────────┐
 │ □ rebuild corpus with all queries, freeze it, share it (R2)        │
 │ □ counter-claims + dense run in, then re-pool and freeze the pool  │
 │ □ check known contradicting papers made it into the pool           │
 └────────────────────────────────────────────────────────────────────┘
 ┌ Judging ───────────────────────────────────────────────────────────┐
 │ □ export sheets, judge, import (owners + second judges)            │
 └────────────────────────────────────────────────────────────────────┘
 ┌ Methods ───────────────────────────────────────────────────────────┐
 │ ✔ Clef reranker + Clef labels (Anish); rerun once the pool freezes │
 │ □ LLM judge code in (2 prompts); run it, rerank + labels (Bart)    │
 │ □ classifier code in; train it, rerank once the pool freezes       │
 └────────────────────────────────────────────────────────────────────┘
 ┌ Results + write-up ────────────────────────────────────────────────┐
 │ □ evaluate all runs on test queries; agreement; cost table         │
 │ □ counter-claims vs negation comparison                            │
 │ □ error analysis, 10+ queries, per method                          │
 │ □ presentation slide                                               │
 │ □ final report: task, eval set, methods, results; publish data     │
 └────────────────────────────────────────────────────────────────────┘
```

## 9. Decisions so far

- We keep reviews and meta-analyses.
- PubMed doesn't need an API key.
- Model labels (Clef, LLM) live in `data/model_labels.jsonl` and never go into the qrels.
- Clef's label is its most likely grade, set to 0 when its stance isn't C (the rubric rule). The Clef reranker sorts by Clef's probability-weighted grade (its `score`), which breaks ties within a grade.
- The qrels use each query owner's labels. Second-judge labels are only for measuring agreement.
- The classifier is `cross-encoder/nli-deberta-v3-base` fine-tuned on outside data only: SciFact and HealthVer train splits, validated on their dev splits. Labels map SUPPORT/Supports to entailment, CONTRADICT/Refutes to contradiction, and SciFact NEI/HealthVer Neutral to neutral. It never sees our queries.
- The LLM judge's label follows the rubric rule like Clef's (grade 0 unless the stance is C). Its reranker sorts by grade, then neutral above supporting papers; ties keep the pool order. Each prompt and model gets its own annotator name (`llm_<prompt>_<model>`) in `data/model_labels.jsonl`.
- The classifier reranker scores by P(contradiction). It has no 0-3 grade head, so there is no expected grade like Clef's.
- Epoch 0 of every training run is the zero-shot base model, and the kept checkpoint is the epoch with the best validation macro F1.
- The zero-shot toggle is an environment variable because `make_reranker()` takes no arguments.
- Classifier cost is local compute only ($0). `cost_summary.json` records the device, model path and load time next to seconds per query, so its latency can be compared with the API rerankers.
- HealthVer is all COVID-19 claims, and our theses are general health claims. Mention this domain shift in the report.
- A limitation to mention in the report: the corpus only has papers our PubMed searches found, so those searches put a ceiling on recall.
