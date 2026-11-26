# Paper View: project notes

Working notes for the team and for any agent picking this up. Plans change; when they do, update this file. Code details live in the code and in each script's `--help`.

## 1. Goal

Search engines rank papers by how well they match a query. Someone writing a paper often needs the opposite: the work that **disagrees** with their thesis. We are building and evaluating a retrieval system for that.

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

This is a CS6200 (Information Retrieval) final project. The core deliverable is an **evaluation set** for this task (queries, narratives, judged results) plus experiments comparing ways to solve it. We're aiming for the A tier of our grade contract.

## 2. Inputs and outputs

**Input: a query.** One or two sentences stating a claim, the way an author would state a paper's main argument, plus a narrative saying what counts as a contradiction.

| Field | Example |
|---|---|
| thesis | Cracking your knuckles gives you arthritis. |
| narrative | Relevant documents find no link between knuckle cracking and arthritis. |
| negated | Knuckle cracking is not associated with arthritis of the hand. |
| search | `"knuckle cracking" OR (knuckle AND crack*)` (only used to build the corpus) |

**Output: a ranked list** of PubMed papers (title + abstract), best contradiction first.

**What a good answer looks like.** Humans grade each retrieved paper:

| Grade | Meaning | Stance |
|---|---|---|
| 3 | Directly refutes the thesis | C |
| 2 | Contradicts a major part of it | C |
| 1 | Mixed results, or contradicts a minor part | C |
| 0 | Supports it, is neutral, or is off topic | S or N |

To test the system: run it on our queries and compare its ranking to the human grades (section 4).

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

- **Corpus.** PubMed only. Each query's search pulls in its topic, and random PubMed abstracts are added as distractors so retrieval isn't trivial.
- **First stage** finds candidates. BM25 on the thesis is the baseline we expect to fail, since it finds papers that *agree*. The negated thesis, LLM-written counter-claims and dense embeddings are attempts to surface disagreement instead.
- **Pool.** The union of every first-stage run's top results. Humans judge every pooled paper, so every system is scored on fully judged documents.
- **Rerankers** reorder the pool by predicted contradiction strength:
  - **LLM judge:** a prompted chat model returns a grade.
  - **Clef Flash:** Cloudflare's decision model answers typed questions (grade, stance) with probabilities, so it's fast and cheap.
  - **Classifier:** a pretrained NLI cross-encoder fine-tuned on outside claim/contradiction data.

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

- **Ranking quality.** nDCG@10 uses the graded labels and is the headline number. P@10 and MAP count grade ≥ 2 as relevant. Judged@10 should be 1.0. If it's lower, a system returned papers nobody judged and its scores are underestimates.
- **Are the human labels trustworthy?** Ten queries are judged by two people. Agreement uses weighted kappa for grades and plain kappa for stance.
- **Can a model replace a human judge?** Compare LLM and Clef labels against human labels, and against each other, alongside what each costs in money and time.
- **Fair tuning.** Prompts, thresholds and calibration are tuned on the **dev** queries only. Reported numbers come from the **test** queries, and nothing is ever trained on test queries.
- **Error analysis.** For 10+ queries, look at where each method fails and group the failures: ranks supporting papers high, misses partial contradictions, fooled by negation words, vocabulary mismatch ("willpower" vs "ego depletion"), and so on.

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
    J["scripts/train_classifier.py"] --> I
    H --> K["scripts/evaluate.py<br/>metrics, agreement, plots"]
    I --> K
```

- `--smoke` on the first two scripts runs everything on a 5k-doc corpus in a couple of minutes.
- Settings live in `src/surebuddy/config.py` and keys in `.env` (see `.env.example`).
- Every script run writes to `outputs/<script>/<timestamp>_<name>/` (gitignored). Copy figures you want into the report.
- A new reranker is one file, `src/surebuddy/rerank/<method>.py`, with a `make_reranker()` function.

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
          evaluation, plots, API clients (not yet tested live)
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
 │ □ first live calls through Cloudflare AI Gateway (LLM + Clef)      │
 │ □ Clef reranker + Clef labels          (Anish)                     │
 │ □ LLM judge, 2+ prompt variants, labels (teammate 1)               │
 │ □ classifier trained on outside data    (teammate 2)               │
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
- Reviews and meta-analyses are kept.
- No API key is needed for PubMed.
- The judged qrels come from each query's owner. Second-judge labels are used only for agreement.
- Known limitation for the report: the corpus can only hold papers that our PubMed searches found, so those searches cap recall.
