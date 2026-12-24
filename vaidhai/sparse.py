"""BM25 sparse retrieval (bm25s) over legal-normalised passages."""
from __future__ import annotations

import numpy as np
import bm25s
import Stemmer

from .normalize import normalize_legal

_stemmer = Stemmer.Stemmer("english")


def _tok(texts):
    return bm25s.tokenize([normalize_legal(t) for t in texts], stopwords="en",
                          stemmer=_stemmer, show_progress=False)


class SparseIndex:
    def __init__(self, passages):
        self.passages = passages
        self.doc_of = np.array([p.document_id for p in passages])
        self.retriever = bm25s.BM25()
        self.retriever.index(_tok([p.text for p in passages]), show_progress=False)

    def search(self, query: str, allowed_docs: set | None, k: int):
        """Top-k passage indices among allowed documents, with scores."""
        q = _tok([query])
        n = len(self.passages)
        res, scores = self.retriever.retrieve(q, k=n, show_progress=False)
        out = []
        for i, s in zip(res[0], scores[0]):
            if s <= 0:
                break
            if allowed_docs is None or self.doc_of[i] in allowed_docs:
                out.append((int(i), float(s)))
                if len(out) == k:
                    break
        return out
