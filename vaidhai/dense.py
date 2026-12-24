"""Dense retrieval with bge-base-en-v1.5 and exact inner-product search in numpy.

Two modes, both scoring the SAME passages so results stay comparable:
- "passage" (default): one embedding per passage.
- "window" (ablation): each passage is cut into overlapping windows of WINDOW_WORDS
  words; a passage's score is its best window (MaxP, Dai and Callan, SIGIR 2019).
  Measured on the public queries it did not beat "passage" and doubles embedding
  time, so it is kept only as an ablation.

Embeddings are computed in batches and checkpointed to disk every few hundred
passages, so a crash or a sleeping laptop resumes where it stopped.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import config

import re

CHECKPOINT_EVERY = 256
WINDOW_WORDS = 128
WINDOW_STRIDE = 96
_WORD = re.compile(r"\S+")


def windows(text: str, size: int = WINDOW_WORDS, stride: int = WINDOW_STRIDE):
    """(start, end) character spans of overlapping word windows within text."""
    spans = [m.span() for m in _WORD.finditer(text)]
    if len(spans) <= size:
        return [(0, len(text))]
    out = []
    for i in range(0, len(spans), stride):
        j = min(i + size, len(spans))
        out.append((spans[i][0], spans[j - 1][1]))
        if j == len(spans):
            break
    return out


def passage_header(doc: dict, p) -> str:
    """Context header used for embedding only; offsets stay on the raw text."""
    bits = [doc.get("title") or doc["document_id"]]
    if doc.get("decision_date"):
        bits.append(doc["decision_date"])
    return " | ".join(bits) + "\n"


def _load_model(model_name):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "4")))
    return SentenceTransformer(model_name, device="cpu")


class DenseIndex:
    def __init__(self, passages, docs_by_id, cache_dir: Path = config.ARTIFACTS,
                 model_name=config.DENSE_MODEL, batch_size: int = 8, mode: str = "passage"):
        self.passages = passages
        self.doc_of = np.array([p.document_id for p in passages])
        self.model = _load_model(model_name)
        self.mode = mode
        units, owner = [], []  # text units to embed, and the passage each belongs to
        for pi, p in enumerate(passages):
            head = passage_header(docs_by_id[p.document_id], p)
            spans = windows(p.text) if mode == "window" else [(0, len(p.text))]
            for a, b in spans:
                units.append(head + p.text[a:b])
                owner.append(pi)
        self.owner = np.array(owner)
        tok = self.model.tokenizer
        lengths = [len(tok(u, add_special_tokens=True)["input_ids"]) for u in units]
        limit = self.model.max_seq_length
        self.truncated = sum(n > limit for n in lengths)
        print(f"dense mode={mode}: {len(units)} units, median {int(np.median(lengths))} tokens, "
              f"{self.truncated} truncated at {limit}")
        tag = model_name.replace("/", "__") + ("" if mode == "passage" else f"_w{WINDOW_WORDS}s{WINDOW_STRIDE}")
        cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
        final = cache_dir / f"emb_{tag}_{len(units)}.npy"
        partial = cache_dir / f"emb_{tag}_{len(units)}.partial.npy"
        self.build_seconds = 0.0
        if final.exists():
            emb = np.load(final)
        else:
            texts = units
            done = np.load(partial) if partial.exists() else np.zeros((0, 0), dtype="float32")
            parts = [done] if len(done) else []
            start = len(done)
            if start:
                print(f"resuming embeddings at passage {start}/{len(texts)}")
            t = time.perf_counter()
            for s in range(start, len(texts), CHECKPOINT_EVERY):
                block = texts[s:s + CHECKPOINT_EVERY]
                e = self.model.encode(block, batch_size=batch_size, normalize_embeddings=True,
                                      show_progress_bar=False, convert_to_numpy=True).astype("float32")
                parts.append(e)
                np.save(partial, np.vstack(parts))
                done_n = s + len(block)
                rate = (done_n - start) / (time.perf_counter() - t)
                print(f"  embedded {done_n}/{len(texts)} {mode} units "
                      f"({rate:.1f}/s, about {(len(texts) - done_n) / rate / 60:.1f} min left)", flush=True)
            self.build_seconds = time.perf_counter() - t
            emb = np.vstack(parts)
            np.save(final, emb)
            partial.unlink(missing_ok=True)
        self.emb = emb

    def search(self, query: str, allowed_docs: set | None, k: int):
        q = self.model.encode([config.BGE_QUERY_PREFIX + query], normalize_embeddings=True,
                              convert_to_numpy=True).astype("float32")[0]
        unit_scores = self.emb @ q  # cosine similarity, exact search
        scores = np.full(len(self.passages), -np.inf, dtype="float32")
        np.maximum.at(scores, self.owner, unit_scores)  # passage score = best unit
        out = []
        for i in np.argsort(-scores):
            if allowed_docs is None or self.doc_of[i] in allowed_docs:
                out.append((int(i), float(scores[i])))
                if len(out) == k:
                    break
        return out
