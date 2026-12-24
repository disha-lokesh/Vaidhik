"""One search entry point shared by the app: sparse, dense or hybrid, with filters."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import config, corpus, filters, hybrid
from .answer import Answerer
from .sparse import SparseIndex


@dataclass
class Result:
    rank: int
    passage: corpus.Passage
    doc: dict
    score: float
    sparse_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    path: list | None = None        # graph path that led here, if any
    support: list | None = None     # the text behind each link of that path


@dataclass
class SearchResponse:
    method: str
    results: list
    allowed_docs: int
    excluded: dict = field(default_factory=dict)  # document_id -> reasons
    seconds: float = 0.0
    note: str = ""
    filters_set: bool = False


class SearchEngine:
    def __init__(self, use_dense: bool = True):
        self.docs = corpus.load_documents()
        self.docs_by_id = {d["document_id"]: d for d in self.docs}
        self.passages = corpus.build_passages(self.docs)
        self.sparse = SparseIndex(self.passages)
        self.by_passage_id = {p.passage_id: p for p in self.passages}
        self.index_of = {p.passage_id: i for i, p in enumerate(self.passages)}
        self.answerer = Answerer(self.passages)
        self.dense = None
        self.dense_error = ""
        if use_dense:
            try:
                from .dense import DenseIndex
                self.dense = DenseIndex(self.passages, self.docs_by_id, mode="passage")
            except Exception as e:  # missing model or cache: fall back, and say so
                self.dense_error = f"{type(e).__name__}: {e}"

    def search(self, text: str, query_filters: dict | None = None, method: str = "hybrid",
               k: int = 10, reranker=None, graph=None) -> SearchResponse:
        """With `reranker`, the Hybrid top 20 is reordered. With `graph`, linked passages are added."""
        t = time.perf_counter()
        allowed, excluded = filters.allowed_documents(self.docs, query_filters or {})
        note = ""
        if method in ("dense", "hybrid") and self.dense is None:
            note = f"Dense search unavailable ({self.dense_error or 'not loaded'}); showing sparse results."
            method = "sparse"
        sp = self.sparse.search(text, allowed, config.POOL_SIZE)
        de = self.dense.search(text, allowed, config.POOL_SIZE) if method != "sparse" else []
        ranked = {"sparse": sp, "dense": de}.get(method) or hybrid.rrf(sp, de)
        sp_rank = {i: r for r, (i, _) in enumerate(sp, 1)}
        de_rank = {i: r for r, (i, _) in enumerate(de, 1)}
        re_score, links = {}, {}
        if reranker is not None and ranked:
            pool = ranked[:config.POOL_SIZE]
            order = reranker.order(text, [self.passages[i].text for i, _ in pool])
            ranked = [(pool[j][0], sc) for j, sc in order]
            re_score = dict(ranked)
        if graph is not None:
            from . import graph as graphlib
            qt = self.answerer.question_terms(text)
            top_docs = list(dict.fromkeys(self.passages[i].document_id for i, _ in ranked[:5]))
            found = graphlib.expand(graph, text, top_docs, allowed, self.by_passage_id,
                                    lambda t: self.answerer.coverage(qt, t))
            links = {self.index_of[f["passage_id"]]: f for f in found}
            base = dict(ranked)
            ranked = [(i, base.get(i, 0.0)) for i in graphlib.combine([i for i, _ in ranked], list(links))]
        results = [Result(r, self.passages[i], self.docs_by_id[self.passages[i].document_id], s,
                          sp_rank.get(i), de_rank.get(i), re_score.get(i),
                          links[i]["path"] if i in links else None, links[i]["support"] if i in links else None)
                   for r, (i, s) in enumerate(ranked[:k], 1)]
        is_set = any((query_filters or {}).get(f) for f in filters.FIELDS)
        return SearchResponse(method, results, len(allowed), excluded, time.perf_counter() - t, note, is_set)
