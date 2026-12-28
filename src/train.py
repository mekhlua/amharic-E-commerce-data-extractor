"""Fine-tune a transformer on the labelled messages and score it on unseen ones.

    python -m src.train --model rasyosef/bert-tiny-amharic --lr 3e-4 --epochs 30
    python -m src.train --model Davlan/afro-xlmr-base --holdout-channel @gebeyaadama
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from seqeval.metrics import classification_report
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .labeling import CONLL, read_conll

LABELS = ["O", "B-PRODUCT", "I-PRODUCT", "B-PRICE", "I-PRICE", "B-LOC", "I-LOC"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
MAX_LENGTH = 256


def channel_of(message):
    return message["name"].split("/")[0]


def split_messages(messages, holdout_channel=None, test_size=0.2, seed=42):
    """Split into train/test: one whole channel, or an equal share of each channel."""
    if holdout_channel:
        test = [m for m in messages if channel_of(m) == holdout_channel]
        if not test:
            raise ValueError(f"no messages from {holdout_channel}")
        return [m for m in messages if channel_of(m) != holdout_channel], test
    groups = defaultdict(list)
    for message in messages:
        groups[channel_of(message)].append(message)
    train, test = [], []
    for group in groups.values():
        random.Random(seed).shuffle(group)
        cut = round(len(group) * test_size)
        test += group[:cut]
        train += group[cut:]
    return train, test


def encode(message, tokenizer):
    """Tokenize one message; only the first piece of each word carries a label."""
    encoded = dict(tokenizer(message["tokens"], is_split_into_words=True, truncation=True, max_length=MAX_LENGTH))
    word_ids = tokenizer(
        message["tokens"], is_split_into_words=True, truncation=True, max_length=MAX_LENGTH
    ).word_ids()
    labels, previous = [], None
    for word in word_ids:
        labels.append(-100 if word is None or word == previous else LABEL2ID[message["labels"][word]])
        previous = word
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"], "labels": labels}


def decode(logits, label_ids):
    """Turn model output into lists of gold and predicted tags."""
    gold, predicted = [], []
    for scores, labels in zip(np.argmax(logits, axis=2), label_ids):
        keep = labels != -100
        gold.append([LABELS[i] for i in labels[keep]])
        predicted.append([LABELS[i] for i in scores[keep]])
    return gold, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Davlan/afro-xlmr-base")
    parser.add_argument("--data", default=str(CONLL))
    parser.add_argument("--output", help="folder for the trained model; not saved if omitted")
    parser.add_argument("--metrics", default="results/metrics.jsonl")
    parser.add_argument("--holdout-channel", help="test on this whole channel, e.g. @gebeyaadama")
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    train, test = split_messages(read_conll(args.data), args.holdout_channel)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    words = [w for m in test for w in m["tokens"]]
    unknown = sum(tokenizer.unk_token_id in tokenizer(w, add_special_tokens=False)["input_ids"] for w in words)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="models/checkpoints",
            save_strategy="no",
            report_to="none",
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=16,
            weight_decay=0.01,
            logging_steps=20,
            seed=args.seed,
        ),
        train_dataset=[encode(m, tokenizer) for m in train],
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )
    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    start = time.time()
    output = trainer.predict([encode(m, tokenizer) for m in test])
    predict_seconds = time.time() - start
    gold, predicted = decode(output.predictions, output.label_ids)
    print(classification_report(gold, predicted, digits=3, zero_division=0))
    report = classification_report(gold, predicted, output_dict=True, zero_division=0)

    result = {
        "model": args.model,
        "test": args.holdout_channel or "random 20%",
        "seed": args.seed,
        "train_messages": len(train),
        "test_messages": len(test),
        "f1": report["micro avg"]["f1-score"],
        "precision": report["micro avg"]["precision"],
        "recall": report["micro avg"]["recall"],
        **{f"f1_{e.lower()}": report[e]["f1-score"] for e in ("PRODUCT", "PRICE", "LOC") if e in report},
        "unknown_words": unknown / len(words),
        "parameters_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        "train_seconds": train_seconds,
        "ms_per_message": 1000 * predict_seconds / len(test),
    }
    result = {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in result.items()}
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metrics, "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    if args.output:
        trainer.save_model(args.output)
        tokenizer.save_pretrained(args.output)
        print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
