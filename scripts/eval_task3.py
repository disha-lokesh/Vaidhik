"""Task 3: score Hybrid and both frozen rerankers on the ten public cases.

  python scripts/eval_task3.py

Each question's Hybrid pool (up to 20 passages) is built once and given unchanged to
both rerankers. A reference passage missing from the pool stays missing.
Writes reports/rerank_eval.csv, rerank_runs.jsonl and rerank_summary.md.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()

from vaidhai import config, rerank  # noqa: E402
from vaidhai.evaluate import first_rank_any, score_ranking  # noqa: E402
from vaidhai.search import SearchEngine  # noqa: E402
from eval_task2 import load_jsonl, query_text  # noqa: E402


def main():
    info = rerank.frozen()
    eng = SearchEngine(use_dense=True)
    if eng.dense is None:
        sys.exit(f"The dense index is needed for the Hybrid pool: {eng.dense_error}")
    models = {k: rerank.load_frozen(k) for k in rerank.CONFIGS}
    base = rerank.Reranker(info["base_model"])  # reference row only: the same model before training
    refs = {r["query_id"]: r["relevant_passages"] for r in load_jsonl(config.REFERENCES)}
    manifest = json.load(open(config.MANIFEST))

    rows, runs = [], []
    for q in load_jsonl(config.QUERIES):
        text = query_text(q, manifest)
        pool = [r.passage for r in eng.search(text, q, "hybrid", k=config.POOL_SIZE).results]
        orders = {"hybrid": [(i, None) for i in range(len(pool))]}
        texts = [p.text for p in pool]
        for name, m in {**models, "untrained": base}.items():
            orders[f"hybrid + {name}"] = m.order(text, texts)
        ref = refs[q["query_id"]]
        for method, order in orders.items():
            ranked = [pool[i] for i, _ in order]
            s = score_ranking(ranked, ref)
            rows.append({"query_id": q["query_id"], "method": method, "recall@5": round(s["recall@5"], 4),
                         "mrr@5": round(s["mrr@5"], 4), "first_match_rank": first_rank_any(ranked, ref),
                         "pool_size": len(pool), "reference_in_pool": first_rank_any(pool, ref) is not None})
            runs.append({"query_id": q["query_id"], "method": method, "query_text": text,
                         "ranking": [{"rank": k, "passage_id": pool[i].passage_id, "hybrid_rank": i + 1,
                                      "score": None if sc is None else round(sc, 4)}
                                     for k, (i, sc) in enumerate(order, 1)]})
    methods = list(orders)
    summary = []
    for m in methods:
        mr = [r for r in rows if r["method"] == m]
        summary.append({"query_id": "MEAN", "method": m,
                        "recall@5": round(sum(r["recall@5"] for r in mr) / len(mr), 4),
                        "mrr@5": round(sum(r["mrr@5"] for r in mr) / len(mr), 4)})
    with open(config.REPORTS / "rerank_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows + summary)
    with open(config.REPORTS / "rerank_runs.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in runs)
    with open(config.REPORTS / "rerank_summary.md", "w") as f:
        f.write("| Order | Recall@5 | MRR@5 |\n|---|---|---|\n")
        for s in summary:
            mark = " (preferred on validation)" if s["method"] == f"hybrid + {info['preferred']}" else ""
            f.write(f"| {s['method']}{mark} | {s['recall@5']:.2f} | {s['mrr@5']:.2f} |\n")
    for r in rows + summary:
        print(f"{r['query_id']:5} {r['method']:20} R@5={r['recall@5']:.2f} MRR@5={r['mrr@5']:.2f}  "
              f"first={r.get('first_match_rank')}")


if __name__ == "__main__":
    main()
