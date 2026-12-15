# Regenerating the runs

For scoring saved runs, see the [README](README.md). The commands below regenerate data
and can overwrite the tracked pool, model labels or rankings. Run them from the repository root.

## Retrieval

Download the [frozen 300,000-abstract corpus](https://drive.google.com/file/d/1hDYZgCstldPyDV2veW7oOqgPyRQvscOW)
to `data/corpus/corpus.parquet`. Run dense retrieval first so pooling includes its results.

```sh
uv run --extra dense scripts/dense_retrieve.py
uv run scripts/retrieve_and_pool.py
```

`src/surebuddy/config.py` sets the retrieval depth (100) and pooling depth (15).
`dense_neg` is an extra comparison. It didn't contribute to the pool, so some of its
top results have no judgment.

## Reranking and labeling

Set Cloudflare credentials in `.env` using `.env.example`. Run one job at a time to
stay within the account rate limit. Reranking writes `runs/*.trec`. Labeling writes
`data/model_labels.jsonl`. Both record timing and token counts under `outputs/`.

```sh
uv run scripts/rerank.py --method clef
uv run scripts/label.py --labeler clef
for prompt in graded graded_narrative; do
  SUREBUDDY_LLM_PROMPT=$prompt uv run scripts/rerank.py --method llm --name "$prompt"
  SUREBUDDY_LLM_PROMPT=$prompt uv run scripts/label.py --labeler llm
done
```

Clef-flash ranks by expected grade. For label agreement it uses the most likely grade,
with grade 0 for neutral or supporting papers. Both LLM prompts use `gpt-oss-120b`.
Only `graded_narrative` includes the query narrative.

## Classifier

Train on SciFact and HealthVer using `modal run modal_train.py` with an authenticated
Modal CLI, or run `uv run --extra train scripts/train_classifier.py --name deberta_scifact_healthver`
locally. Both save the checkpoint with the highest validation macro F1 under
`outputs/latest/train_classifier/checkpoint`.

```sh
uv run --extra train scripts/rerank.py --method classifier --name finetuned
SUREBUDDY_CLASSIFIER_ZERO_SHOT=1 uv run --extra train scripts/rerank.py --method classifier --name zeroshot
```

## Human judgments

The first judge labeled 1,012 pairs in a spreadsheet and reviewed model suggestions for
the 229 pairs added by dense retrieval. `data/review_log.jsonl` records those decisions.
The second judge saw no suggestions and labeled every pooled pair for ten randomly selected
queries. `data/judging_log.jsonl` records time per decision.

```sh
uv run scripts/judge.py --annotator anish --per-query 0 --status
```

## State across runs

An implicit state machine is a workflow where earlier actions change what happens next.
Here, the state usually lives in files. The main risks are reusing stale rankings and
scoring judgments that have changed since the last qrels export.

| Workflow | What changes the next step | Main code |
|---|---|---|
| PubMed downloads | A cache hit skips the request. `--refresh` bypasses E-utilities cache entries. Baseline downloads become reusable after the `.part` file is renamed. | [pubmed.py](src/surebuddy/corpus/pubmed.py) |
| Corpus assembly | Topic hits take priority. Unique distractors fill the remaining slots until the target or the last baseline file. Check `n_total` in `build_meta.json` for a short build. | [build.py](src/surebuddy/corpus/build.py) |
| Retrieval indexes | An existing index skips the build. Dense checks the model, token limit and document counts. Neither index checks the corpus contents. After replacing the corpus, run both retrieval commands with `--rebuild-index`. | [dense_retrieve.py](scripts/dense_retrieve.py), [retrieve_and_pool.py](scripts/retrieve_and_pool.py) |
| Pool membership | Pooling combines the current BM25 runs with available external rankings. After editing queries, regenerate dense rankings first. An old `dense.trec` can still enter a new pool. | [retrieve_and_pool.py](scripts/retrieve_and_pool.py), [pooling.py](src/surebuddy/retrieval/pooling.py) |
| Blind judging | Invalid answers repeat the prompt. Quit leaves the paper pending. A saved judgment removes it from that annotator's queue, even if the separate timing write fails. | [judge.py](scripts/judge.py) |
| Qrels | An import replaces labels by query, paper and annotator. It then rebuilds qrels, preferring the owner and falling back to the first stored label. Terminal judging alone leaves qrels unchanged. | [annotation.py](src/surebuddy/judging/annotation.py), [import command](scripts/annotation.py) |
| Model calls | Clef retries selected HTTP errors. The LLM retries dropped connections or invalid replies. Per-query costs come from the change in client totals across the batch. | [clef.py](src/surebuddy/clients/clef.py), [llm.py](src/surebuddy/judging/llm.py), [base.py](src/surebuddy/clients/base.py) |
| Model outputs | Labeling merges results after all selected queries finish. An interrupted batch must run again. Reranking replaces the named TREC file, so use a distinct `--name` for each split. | [label.py](scripts/label.py), [rerank.py](scripts/rerank.py) |
| Training | Cached SciFact and HealthVer files skip downloads. Epoch 0 sets the baseline. Each trained epoch switches from training to validation. A strictly better macro F1 replaces the checkpoint, so the first tie wins. | [data.py](src/surebuddy/classifier/data.py), [train_classifier.py](scripts/train_classifier.py) |
| Checkpoint selection | A completed run moves `outputs/latest/<script>`. Modal moves the local link after download. Fine-tuned reranking follows that link. A completed smoke run can replace the default model. | [run.py](src/surebuddy/reporting/run.py), [modal_train.py](modal_train.py), [classifier.py](src/surebuddy/rerank/classifier.py) |
