"""Task 3 passage relevance model: a small cross-encoder that scores (question, passage).

Base model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M parameters, CPU friendly).
Training objective: for each relevant passage, softmax cross-entropy against the
irrelevant passages of the same question, so the model learns to order passages
rather than to label them one at a time (Gao et al., 2021, arXiv:2101.08751).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

from . import config
from .errors import StepError

BASE_MODEL = os.environ.get("VAIDHAI_RERANK_BASE", "cross-encoder/ms-marco-MiniLM-L-6-v2")
MAX_LENGTH = 512
MODELS = config.ROOT / "models"
FROZEN = MODELS / "reranker.json"  # which checkpoints are frozen, and which one was preferred
PAIRS = config.ROOT / "training_data" / "relevance_pairs.csv"
CONFIGS = {"hard": "hard negatives (misleading matches)", "easy": "easy negatives (random unrelated passages)"}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weights_file(folder: Path) -> Path:
    return next(p for p in (folder / "model.safetensors", folder / "pytorch_model.bin") if p.exists())


def load_pairs(path=PAIRS) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["offset_start"], r["offset_end"] = int(r["offset_start"]), int(r["offset_end"])
    return rows


def load_model(name_or_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1, dtype=torch.float32)
    return tok, model


def encode(tok, question: str, passages: list[str], max_length: int = MAX_LENGTH):
    # only the passage is ever cut; the question always stays whole
    return tok([question] * len(passages), passages, truncation="only_second", max_length=max_length,
               padding=True, return_tensors="pt")


class Reranker:
    """batching="sorted" groups passages of similar length, so short passages are not padded
    to the longest one. It gives the same scores as batching="padded", only faster."""

    def __init__(self, path, batching: str = "sorted", batch_size: int = 4):
        try:
            self.tok, self.model = load_model(path)
        except Exception as e:
            raise StepError("load reranker", "The trained reranker is not available, so results stay in "
                            "Hybrid order. Run scripts/train_reranker.py to create it.", f"{type(e).__name__}: {e}")
        self.model.eval()
        self.path, self.batching, self.batch_size = str(path), batching, batch_size

    def score(self, question: str, passages: list[str]) -> list[float]:
        import torch
        order = list(range(len(passages)))
        size = len(passages) or 1
        if self.batching == "sorted":
            order.sort(key=lambda i: len(passages[i]))
            size = self.batch_size
        scores = [0.0] * len(passages)
        with torch.inference_mode():
            for s in range(0, len(order), size):
                idx = order[s:s + size]
                logits = self.model(**encode(self.tok, question, [passages[i] for i in idx])).logits[:, 0]
                for i, v in zip(idx, logits.tolist()):
                    scores[i] = v
        return scores

    def order(self, question: str, passages: list[str]) -> list[tuple[int, float]]:
        sc = self.score(question, passages)
        return sorted(enumerate(sc), key=lambda x: -x[1])


def frozen() -> dict:
    if not FROZEN.exists():
        raise StepError("load reranker", "The trained reranker is not available, so results stay in Hybrid "
                        "order. Run scripts/train_reranker.py to create it.", f"missing file {FROZEN}")
    return json.load(open(FROZEN))


def load_frozen(which: str = "preferred", verify: bool = True, **kw) -> Reranker:
    info = frozen()
    name = info["preferred"] if which == "preferred" else which
    folder = MODELS / info["checkpoints"][name]["folder"]
    if not folder.exists():
        raise StepError("load reranker", "The trained reranker files are missing, so results stay in Hybrid "
                        "order.", f"missing folder {folder}")
    if verify and sha256_file(weights_file(folder)) != info["checkpoints"][name]["weights_sha256"]:
        raise StepError("load reranker", "The reranker file changed after it was frozen. Retrain it before use.",
                        f"hash mismatch in {folder}")
    return Reranker(folder, **kw)
