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
