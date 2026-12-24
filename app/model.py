"""Three-class sentiment model for social posts, run with ONNX Runtime (no PyTorch needed)."""

import re
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import CompiledTokenizer, Tokenizer, Truncation

REPO = "Xenova/twitter-roberta-base-sentiment-latest"
REVISION = "f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445"
LABELS = ("negative", "neutral", "positive")
TRUNCATION = Truncation(max_length=512)


@lru_cache(maxsize=1)
def load() -> tuple[CompiledTokenizer, ort.InferenceSession]:
    """Load the model, downloading about 130 MB to the Hugging Face cache on first use."""
    tokenizer = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REVISION))
    weights = hf_hub_download(REPO, "onnx/model_quantized.onnx", revision=REVISION)
    return tokenizer.compile(), ort.InferenceSession(weights, providers=["CPUExecutionProvider"])


def clean(text: str) -> str:
    """Mask mentions and links the way the model's training data did."""
    text = re.sub(r"(?<!\S)@\S+", "@user", text)
    return re.sub(r"(?<!\S)http\S+", "http", text)


def classify(texts: list[str]) -> list[dict[str, float]]:
    """Return negative, neutral and positive probabilities for each text."""
    tokenizer, session = load()
    results = []
    # One at a time: on CPU, padding made batches slower (145 ms a post at 16, 116 ms at 1).
    for text in texts:
        ids = np.array([tokenizer.encode(clean(text), truncation=TRUNCATION).ids], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        logits = session.run(None, inputs)[0][0]
        exp = np.exp(logits - logits.max())
        results.append(dict(zip(LABELS, (exp / exp.sum()).tolist(), strict=True)))
    return results
