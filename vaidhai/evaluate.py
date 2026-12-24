"""Recall@5 and MRR@5 with a declared passage-matching rule.

Match rule: a retrieved passage matches a reference span when both have the same
document_id and the character overlap is at least MATCH_MIN_FRACTION of the
shorter of the two spans. Each reference is counted once (at its best rank).
"""
from __future__ import annotations

from . import config


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def matches(passage, ref, frac=config.MATCH_MIN_FRACTION):
    if passage.document_id != ref["document_id"]:
        return False
    ov = overlap(passage.start, passage.end, ref["offset_start"], ref["offset_end"])
    shorter = min(passage.end - passage.start, ref["offset_end"] - ref["offset_start"])
    return ov >= frac * shorter


def score_ranking(ranked_passages, refs, k=5):
    top = ranked_passages[:k]
    found_ranks = {}
    for r_i, ref in enumerate(refs):
        for rank, p in enumerate(top, start=1):
            if matches(p, ref):
                found_ranks[r_i] = rank
                break
    recall = len(found_ranks) / len(refs) if refs else 0.0
    mrr = 1.0 / min(found_ranks.values()) if found_ranks else 0.0
    return {"recall@5": recall, "mrr@5": mrr, "ranks": found_ranks}


def first_rank_any(ranked_passages, refs, k=20):
    """Diagnostic: rank (1-based) of the first matching passage in the top k, else None."""
    for rank, p in enumerate(ranked_passages[:k], start=1):
        if any(matches(p, r) for r in refs):
            return rank
    return None
