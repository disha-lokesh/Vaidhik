"""Exact-span entity scoring: an entity counts only if start, end AND label all match."""
from __future__ import annotations

from collections import Counter


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "predicted": n_pred, "gold": n_gold}


def score(pred: list[tuple], gold: list[tuple], labels: list[str]) -> dict:
    """pred/gold: (page_key, start, end, label) tuples."""
    P, G = set(pred), set(gold)
    out = {"overall": prf(len(P & G), len(P), len(G)), "per_label": {}}
    for lab in labels:
        p = {x for x in P if x[3] == lab}
        g = {x for x in G if x[3] == lab}
        out["per_label"][lab] = prf(len(p & g), len(p), len(g))
    # diagnostics: same label and overlapping but not exact (boundary errors)
    boundary = [(p, g) for p in P - G for g in G - P
                if p[0] == g[0] and p[3] == g[3] and p[1] < g[2] and g[1] < p[2]]
    out["boundary_errors"] = len(boundary)
    out["false_positives_by_label"] = dict(Counter(x[3] for x in P - G))
    out["missed_by_label"] = dict(Counter(x[3] for x in G - P))
    return out
