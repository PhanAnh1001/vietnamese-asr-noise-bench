"""Fine-tune FacebookAI/xlm-roberta-base (MIT) as the "stronger" intent classifier (MPS if available, else CPU).

Ported from train_strong.py of an internal lab.
Changes: imports resolve against this repository's root (wer); comments no longer name lab weeks or machines.

Train on 90 % of MASSIVE 1.1 vi-VN train (CC BY 4.0), pick the epoch with the best accuracy on a held-out,
intent-stratified 10 % of train (MASSIVE validation overlaps Speech-MASSIVE validation, so it is not used) and save that
checkpoint plus `train_info.json` (hyper-parameters, per-epoch dev accuracy, time). No Speech-MASSIVE data is
touched here. `load_classifier` is used by intent_bench.py to score gold and ASR text.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

MODEL_ID = "FacebookAI/xlm-roberta-base"
MODEL_LICENSE = "MIT (model card, checked 2026-12-11)"
MAX_EPOCHS = 8  # a 3-epoch run was still improving on dev accuracy
MAX_LEN = 64  # MASSIVE utterances are short; 64 sub-word tokens covers them
LEARNING_RATE = 3e-5
BATCH_SIZE = 32
WARMUP_FRACTION = 0.06  # common RoBERTa fine-tuning warm-up
TRAIN_SEED = 20261211
TRAIN_CAP_S = 100 * 60  # 100-minute ceiling; stop after the epoch that crosses it
EARLY_STOP_PATIENCE = 2  # stop when dev accuracy has not improved for 2 epochs in a row
DEV_FRACTION = 0.10  # share of train held out per intent for epoch selection
PREDICT_BATCH = 64
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # wer lives at the repository root
from wer import normalize_text  # noqa: E402  same text normalisation as the TF-IDF classifier


def _rows(path: Path) -> tuple[list[str], list[int], list[str]]:
    import pyarrow.parquet as pq
    meta = json.loads(pq.read_schema(path).metadata[b"huggingface"])
    names = meta["info"]["features"]["intent"]["names"]
    table = pq.read_table(path, columns=["utt", "intent"]).to_pylist()
    return [normalize_text(r["utt"]) for r in table], [r["intent"] for r in table], names


def split_dev(labels: Sequence[int], fraction: float = DEV_FRACTION, seed: int = TRAIN_SEED) -> tuple[list[int], list[int]]:
    """(train indices, dev indices): per intent, a seeded shuffle holds out round(fraction * n), at least 1 if n > 1."""
    by_label: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        by_label.setdefault(label, []).append(i)
    rng = random.Random(seed)
    train_idx: list[int] = []
    dev_idx: list[int] = []
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        n_dev = max(1, round(fraction * len(group))) if len(group) > 1 else 0
        dev_idx.extend(group[:n_dev])
        train_idx.extend(group[n_dev:])
    return sorted(train_idx), sorted(dev_idx)


def pick_device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _predict_ids(model, tokenizer, texts: Sequence[str]) -> list[int]:
    import torch
    model.eval()
    out: list[int] = []
    with torch.no_grad():
        for start in range(0, len(texts), PREDICT_BATCH):
            batch = tokenizer(list(texts[start:start + PREDICT_BATCH]), truncation=True, max_length=MAX_LEN,
                              padding=True, return_tensors="pt").to(model.device)
            out.extend(model(**batch).logits.argmax(-1).tolist())
    return out


def train(train_path: Path, out_dir: Path, threads: int) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    started = time.time()
    torch.set_num_threads(threads)
    torch.manual_seed(TRAIN_SEED)
    all_texts, all_labels, names = _rows(train_path)
    train_idx, dev_idx = split_dev(all_labels)
    texts, labels = [all_texts[i] for i in train_idx], [all_labels[i] for i in train_idx]
    dev_texts, dev_labels = [all_texts[i] for i in dev_idx], [all_labels[i] for i in dev_idx]
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=len(names), id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)}).to(device)
    steps_per_epoch = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRACTION * steps_per_epoch * MAX_EPOCHS),
                                                steps_per_epoch * MAX_EPOCHS)
    rng = random.Random(TRAIN_SEED)
    order = list(range(len(texts)))
    dev_acc: list[float] = []
    best = -1.0
    stop_reason = "max_epochs"
    for epoch in range(MAX_EPOCHS):
        model.train()
        rng.shuffle(order)
        for step in range(steps_per_epoch):
            idx = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            batch = tokenizer([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True,
                              return_tensors="pt").to(device)
            loss = model(**batch, labels=torch.tensor([labels[i] for i in idx], device=device)).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps_per_epoch} loss {loss.item():.3f} "
                      f"{time.time() - started:.0f}s", flush=True)
        preds = _predict_ids(model, tokenizer, dev_texts)
        dev_acc.append(round(sum(p == t for p, t in zip(preds, dev_labels)) / len(dev_labels), 4))
        print(f"epoch {epoch + 1} dev_acc {dev_acc[-1]} {time.time() - started:.0f}s", flush=True)
        if dev_acc[-1] > best:
            best = dev_acc[-1]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        if len(dev_acc) - 1 - dev_acc.index(best) >= EARLY_STOP_PATIENCE:
            stop_reason = "early_stop_no_gain_2_epochs"
            break
        if time.time() - started > TRAIN_CAP_S and epoch + 1 < MAX_EPOCHS:
            stop_reason = "time_cap_100_min"
            break
    info = {"kind": "xlm-roberta-base fine-tuned", "model": MODEL_ID, "license": MODEL_LICENSE,
            "train": "MASSIVE 1.1 vi-VN train 90 % (CC BY 4.0)",
            "dev": f"held-out {DEV_FRACTION:.0%} of MASSIVE vi-VN train, stratified by intent, seed {TRAIN_SEED}",
            "n_train": len(texts), "n_dev": len(dev_texts), "max_epochs": MAX_EPOCHS, "max_len": MAX_LEN,
            "lr": LEARNING_RATE, "batch": BATCH_SIZE, "warmup_fraction": WARMUP_FRACTION, "seed": TRAIN_SEED,
            "threads": threads, "device": device, "dev_acc_per_epoch": dev_acc, "stop_reason": stop_reason,
            "early_stop_patience": EARLY_STOP_PATIENCE, "train_cap_s": TRAIN_CAP_S,
            "best_epoch": dev_acc.index(max(dev_acc)) + 1, "train_s": round(time.time() - started)}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def load_classifier(model_dir: Path) -> Callable[[Sequence[str]], list[str]]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    names = model.config.id2label
    return lambda texts: [names[i] for i in _predict_ids(model, tokenizer, [normalize_text(t) for t in texts])]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(train(args.train, args.out, args.threads)))


if __name__ == "__main__":
    main()
