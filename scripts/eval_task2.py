"""Task 2: compare Sparse, Dense and Hybrid on Q01-Q10.

Usage: python scripts/eval_task2.py [--no-dense]
Writes reports/retrieval_eval.csv and reports/retrieval_runs.jsonl.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()  # must run before torch is imported

from vaidhai import config, corpus, filters, hybrid, petition  # noqa: E402
from vaidhai.evaluate import score_ranking, first_rank_any  # noqa: E402
from vaidhai.sparse import SparseIndex  # noqa: E402


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def query_text(q, manifest):
    if q["input_type"] != "petition":
        return q["question"]
    doc = next(d for d in manifest["private_matter_documents"]
               if d["document_id"] == q["input_document_id"])
    assert doc["matter_id"] == q["matter_id"]  # access check: petition belongs to the query's matter
    return petition.derive_question(petition.pdf_text(config.PACK / doc["path"]), q["question"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dense-modes", default="passage,window",
                    help="comma list; 'passage' is the configured system, 'window' (MaxP) an ablation")
    args = ap.parse_args()

    docs = corpus.load_documents()
    docs_by_id = {d["document_id"]: d for d in docs}
    passages = corpus.build_passages(docs)
    print(f"{len(docs)} records, {sum(d['word_count'] for d in docs):,} words, {len(passages)} passages")

    t = time.perf_counter(); sparse = SparseIndex(passages)
    print(f"bm25s index: {time.perf_counter()-t:.1f}s")
    dense = {}
    if not args.no_dense:
        from vaidhai.dense import DenseIndex
        for mode in args.dense_modes.split(","):
            t = time.perf_counter()
            dense[mode] = DenseIndex(passages, docs_by_id, batch_size=args.batch_size, mode=mode)
            print(f"dense[{mode}] ready: {time.perf_counter()-t:.1f}s "
                  f"(embedding {dense[mode].build_seconds:.1f}s)")

    queries = load_jsonl(config.QUERIES)
    refs = {r["query_id"]: r["relevant_passages"] for r in load_jsonl(config.REFERENCES)}
    manifest = json.load(open(config.MANIFEST))

    rows, runs = [], []
    for q in queries:
        text = query_text(q, manifest)
        allowed, excluded = filters.allowed_documents(docs, q)
        lists = {"sparse": sparse.search(text, allowed, config.POOL_SIZE)}
        for mode, idx in dense.items():
            suffix = "" if mode == "passage" else f"_{mode}"
            lists["dense" + suffix] = idx.search(text, allowed, config.POOL_SIZE)
            lists["hybrid" + suffix] = hybrid.rrf(lists["sparse"], lists["dense" + suffix])
        for method, lst in lists.items():
            ranked = [passages[i] for i, _ in lst]
            s = score_ranking(ranked, refs[q["query_id"]])
            rows.append({"query_id": q["query_id"], "method": method,
                         "recall@5": round(s["recall@5"], 4), "mrr@5": round(s["mrr@5"], 4),
                         "first_match_rank@20": first_rank_any(ranked, refs[q["query_id"]]),
                         "allowed_docs": len(allowed), "excluded_docs": len(excluded)})
            runs.append({"query_id": q["query_id"], "method": method, "query_text": text,
                         "top5": [{"passage_id": p.passage_id, "start": p.start, "end": p.end,
                                   "snippet": p.text[:200]} for p in ranked[:5]]})

    order = ["sparse", "dense", "hybrid", "dense_window", "hybrid_window"]
    methods = sorted({r["method"] for r in rows}, key=order.index)
    for m in methods:
        mr = [r for r in rows if r["method"] == m]
        rows.append({"query_id": "MEAN", "method": m,
                     "recall@5": round(sum(r["recall@5"] for r in mr) / len(mr), 4),
                     "mrr@5": round(sum(r["mrr@5"] for r in mr) / len(mr), 4)})

    config.REPORTS.mkdir(exist_ok=True)
    with open(config.REPORTS / "retrieval_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id", "method", "recall@5", "mrr@5",
                                          "first_match_rank@20", "allowed_docs", "excluded_docs"])
        w.writeheader(); w.writerows(rows)
    with open(config.REPORTS / "retrieval_runs.jsonl", "w") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(config.REPORTS / "retrieval_summary.md", "w") as f:
        f.write("| Method | Recall@5 | MRR@5 |\n|---|---|---|\n")
        for r in rows:
            if r["query_id"] == "MEAN":
                f.write(f"| {r['method']} | {r['recall@5']:.2f} | {r['mrr@5']:.2f} |\n")

    for r in rows:
        print(f"{r['query_id']:5} {r['method']:15} R@5={r['recall@5']:.2f} MRR@5={r['mrr@5']:.2f}"
              f"  first@20={r.get('first_match_rank@20')}")


if __name__ == "__main__":
    main()
