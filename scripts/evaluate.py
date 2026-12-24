"""Measure the model on a random sample of the TweetEval sentiment test set."""

import random
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parents[1]))
from app.model import LABELS, classify

DATA = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment"
SAMPLE = 400


def fetch(name: str) -> list[str]:
    return httpx.get(f"{DATA}/{name}", timeout=60).raise_for_status().text.strip().split("\n")


texts, gold = fetch("test_text.txt"), [int(x) for x in fetch("test_labels.txt")]
assert len(texts) == len(gold)
sample = random.Random(0).sample(range(len(gold)), SAMPLE)
probs = classify([texts[i] for i in sample])
truth = [LABELS[gold[i]] for i in sample]


def report(title: str, labels: tuple[str, ...]) -> None:
    pairs = [(t, max(labels, key=p.get)) for t, p in zip(truth, probs, strict=True) if t in labels]
    recalls = {}
    for label in labels:
        predicted = [p for t, p in pairs if t == label]
        recalls[label] = predicted.count(label) / len(predicted)
    accuracy = sum(t == p for t, p in pairs) / len(pairs)
    detail = ", ".join(f"{k} {v:.1%}" for k, v in recalls.items())
    print(f"{title}: n={len(pairs)}, accuracy {accuracy:.1%}, ", end="")
    print(f"macro recall {sum(recalls.values()) / len(labels):.1%} ({detail})")


report("Three classes", LABELS)
report("Positive vs negative only", ("negative", "positive"))
