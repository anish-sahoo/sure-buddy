"""Fine-tune an NLI cross-encoder to tell when a paper contradicts a claim.

    uv sync --extra train
    uv run scripts/train_classifier.py --name deberta_scifact_healthver
    uv run scripts/train_classifier.py --name smoke --epochs 1 --limit 500
    uv run scripts/train_classifier.py --replot outputs/train_classifier/<run>

Trains on outside data only: the SciFact and HealthVer train splits, validated on their dev
splits. It never reads our queries. Epoch 0 is the base model before any training, so every
curve starts at the zero-shot score. Everything goes to outputs/train_classifier/<run>/:

    checkpoint/                    best epoch by val macro F1; rerank/classifier.py loads it
    history.csv, steps.csv         per-epoch and per-step logs
    val_predictions_epoch<N>.csv   probabilities for every validation pair, every epoch
    data_summary.json              label counts, pair counts and truncation per source and split
    token_lengths.csv, metrics.json
    plots/                         every figure as .png and .pdf (surebuddy/classifier/plots.py)
"""

import argparse
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from surebuddy.classifier.data import LABELS, SOURCES, class_weights, download, load_split
from surebuddy.classifier.model import check_labels, predict_proba
from surebuddy.classifier.plots import PROB_COLS, make_training_plots, predictions_path
from surebuddy.config import CFG, resolve_device
from surebuddy.reporting.run import Run

LABEL_IDS = list(range(len(LABELS)))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def memory_mb(device: str) -> float:
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return float("nan")


def summarize_data(run: Run, tokenizer, splits: dict[str, pd.DataFrame], max_length: int) -> None:
    """Label counts and untruncated token lengths per source and split, for the data section."""
    counts, truncated, lengths = {}, {}, []
    for split, df in splits.items():
        ids = tokenizer(df["premise"].tolist(), df["hypothesis"].tolist(), truncation=False)["input_ids"]
        part = pd.DataFrame(
            {"split": split, "source": df["source"].to_numpy(), "length": [len(i) for i in ids]}
        )
        lengths.append(part)
        for source, group in df.groupby("source"):
            key = f"{source}/{split}"
            n = group["label"].value_counts().reindex(LABEL_IDS, fill_value=0)
            counts[key] = {LABELS[i]: int(c) for i, c in n.items()}
            truncated[key] = float((part.loc[part["source"] == source, "length"] > max_length).mean())
    pd.concat(lengths, ignore_index=True).to_csv(run.dir / "token_lengths.csv", index=False)
    run.save_json(
        "data_summary",
        {
            "max_length": max_length,
            "pairs": {split: len(df) for split, df in splits.items()},
            "label_counts": counts,
            "truncated_share": truncated,
        },
    )


def collate(batch: list[tuple[str, str, int]], tokenizer, max_length: int):
    """Tokenize (premise, hypothesis, label) triples; only the premise is truncated."""
    premises, hypotheses, labels = zip(*batch, strict=True)
    enc = tokenizer(
        list(premises),
        list(hypotheses),
        truncation="only_first",
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    enc["labels"] = torch.tensor(labels)
    return enc


def evaluate(
    model,
    tokenizer,
    val: pd.DataFrame,
    weights: list[float],
    device: str,
    max_length: int,
    batch_size: int,
) -> tuple[dict, pd.DataFrame]:
    """Validation metrics plus per-pair probabilities. val_loss uses the same class weights as training."""
    probs = predict_proba(
        model,
        tokenizer,
        val["premise"].tolist(),
        val["hypothesis"].tolist(),
        device,
        max_length,
        batch_size,
    )
    preds = val[["source", "label"]].reset_index(drop=True)
    preds[PROB_COLS] = probs
    truth, pred = preds["label"].to_numpy(), probs.argmax(axis=1)
    w = np.asarray(weights)[truth]
    nll = -np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-12, None))
    metrics = {
        "val_loss": float((w * nll).sum() / w.sum()),
        "val_accuracy": float(accuracy_score(truth, pred)),
        "val_macro_f1": float(f1_score(truth, pred, labels=LABEL_IDS, average="macro", zero_division=0)),
    }
    per_class = f1_score(truth, pred, labels=LABEL_IDS, average=None, zero_division=0)
    metrics |= {f"val_f1_{name}": float(f) for name, f in zip(LABELS, per_class, strict=True)}
    for source in SOURCES:
        mask = (preds["source"] == source).to_numpy()
        if mask.any():
            f1 = f1_score(truth[mask], pred[mask], labels=LABEL_IDS, average="macro", zero_division=0)
            metrics[f"val_macro_f1_{source}"] = float(f1)
    return metrics, preds


def record_epoch(run: Run, epoch: int, train_loss: float, metrics: dict, preds: pd.DataFrame) -> None:
    """Save the epoch's predictions and metrics, redraw every plot, and print a one-line summary."""
    preds.to_csv(predictions_path(run.dir, epoch), index=False)
    run.log(epoch=epoch, train_loss=train_loss, **metrics)
    make_training_plots(run.dir)
    shown = ("val_loss", "val_accuracy", "val_macro_f1", "val_f1_contradiction")
    print(f"epoch {epoch}: " + ", ".join(f"{k}={metrics[k]:.4f}" for k in shown))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", default="", help="run name, e.g. deberta_scifact_healthver")
    parser.add_argument("--base-model", default=CFG.classifier.base_model)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=CFG.classifier.batch_size)
    parser.add_argument("--max-length", type=int, default=CFG.classifier.max_length)
    parser.add_argument("--warmup", type=float, default=0.06, help="share of steps spent warming up the lr")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-every", type=int, default=25, help="steps between rows in steps.csv")
    parser.add_argument("--limit", type=int, default=0, help="sample this many pairs per split (smoke runs)")
    parser.add_argument("--replot", type=Path, help="redraw the plots of an existing run dir and exit")
    args = parser.parse_args()
    if not args.replot and not args.name:
        parser.error("--name is required unless --replot is given")
    return args


def main() -> None:
    args = parse_args()
    if args.replot:
        make_training_plots(args.replot)
        print(f"redrew plots in {args.replot / 'plots'}")
        return

    seed_everything(CFG.seed)
    device = resolve_device()
    download()
    train, val = load_split("train"), load_split("dev")
    if args.limit:
        train = train.sample(min(args.limit, len(train)), random_state=CFG.seed)
        val = val.sample(min(args.limit, len(val)), random_state=CFG.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model).to(device)
    check_labels(model)
    weights = class_weights(train["label"])

    run = Run("train_classifier", args.name, extra_config={"train_args": vars(args), "device": device})
    summarize_data(run, tokenizer, {"train": train, "dev": val}, args.max_length)

    loader = DataLoader(
        list(zip(train["premise"], train["hypothesis"], train["label"], strict=True)),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(CFG.seed),
        collate_fn=partial(collate, tokenizer=tokenizer, max_length=args.max_length),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    def validate() -> tuple[dict, pd.DataFrame]:
        return evaluate(model, tokenizer, val, weights, device, args.max_length, args.eval_batch_size)

    print(f"{len(train)} train / {len(val)} val pairs on {device}; epoch 0 is the zero-shot base model")
    zero_shot, preds = validate()
    record_epoch(run, 0, float("nan"), zero_shot, preds)
    best, best_epoch, step, epoch_minutes = None, None, 0, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start, epoch_losses, window, seen = time.perf_counter(), [], [], 0
        bar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for i, batch in enumerate(bar, start=1):
            batch = batch.to(device)
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            optimizer.step()
            scheduler.step()
            step += 1
            seen += len(labels)
            epoch_losses.append(loss.item())
            window.append((loss.item(), grad_norm))
            lr = scheduler.get_last_lr()[0]
            bar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")
            if step % args.log_every == 0:
                losses, norms = zip(*window, strict=True)
                run.log(
                    "steps",
                    step=step,
                    epoch=epoch - 1 + i / len(loader),
                    train_loss=float(np.mean(losses)),
                    grad_norm=float(np.mean(norms)),
                    lr=lr,
                    samples_per_sec=seen / (time.perf_counter() - epoch_start),
                    elapsed_min=(time.perf_counter() - start) / 60,
                    memory_mb=memory_mb(device),
                )
                window = []
        epoch_minutes.append((time.perf_counter() - epoch_start) / 60)

        metrics, preds = validate()
        record_epoch(run, epoch, float(np.mean(epoch_losses)), metrics, preds)
        if best is None or metrics["val_macro_f1"] > best["val_macro_f1"]:
            best, best_epoch = metrics, epoch
            model.save_pretrained(run.dir / "checkpoint")
            tokenizer.save_pretrained(run.dir / "checkpoint")

    run.save_json(
        "metrics",
        {
            "base_model": args.base_model,
            "device": device,
            "best_epoch": best_epoch,
            "best": best,
            "zero_shot": zero_shot,
            "train_pairs": len(train),
            "val_pairs": len(val),
            "class_weights": dict(zip(LABELS, weights, strict=True)),
            "steps": step,
            "train_minutes": (time.perf_counter() - start) / 60,
            "minutes_per_epoch": epoch_minutes,
            "peak_memory_mb": memory_mb(device),
        },
    )
    print(f"best epoch {best_epoch}; checkpoint and plots in {run.dir}")


if __name__ == "__main__":
    main()
