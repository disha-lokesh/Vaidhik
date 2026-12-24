"""Task 2, part 2: build one small graph and compare search with links off and on.

  python scripts/eval_graph.py [--method hybrid|sparse]

Tests: Q01, Q03 and Q09, which all turn on Section 74 of the Contract Act. The graph's
records are the three tests' reference records plus their top Sparse results, chosen once.
Writes artifacts/graph.json, reports/graph.json, graph_eval.csv and graph_paths.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()

from vaidhai import config, graph  # noqa: E402
from vaidhai.evaluate import first_rank_any, score_ranking  # noqa: E402
from vaidhai.search import SearchEngine  # noqa: E402
from eval_task2 import load_jsonl  # noqa: E402

TESTS = ["Q01", "Q03", "Q09"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="hybrid", choices=["hybrid", "sparse"])
    args = ap.parse_args()
    eng = SearchEngine(use_dense=args.method == "hybrid")
    if args.method == "hybrid" and eng.dense is None:
        sys.exit(f"Hybrid needs the dense index ({eng.dense_error}). Use --method sparse to run without it.")
    queries = {q["query_id"]: q for q in load_jsonl(config.QUERIES)}
    refs = {r["query_id"]: r["relevant_passages"] for r in load_jsonl(config.REFERENCES)}

    ref_docs = [p["document_id"] for q in TESTS for p in refs[q]]
    # filters are left off here on purpose: the graph may hold a later judgment, and the search must still hide it
    ranked = [list(dict.fromkeys(eng.passages[i].document_id for i, _ in
                                 eng.sparse.search(queries[q]["question"], None, 200))) for q in TESTS]
    ids = graph.choose_records(ref_docs, ranked)
    g = graph.build([eng.docs_by_id[i] for i in ids], eng.passages)
    for folder in (config.ARTIFACTS, config.REPORTS):
        folder.mkdir(exist_ok=True)
        graph.save(g, folder / "graph.json", {"tests": TESTS, "records": ids})
    kinds = {}
    for _, k in g.nodes(data="kind"):
        kinds[k] = kinds.get(k, 0) + 1
    rels = {}
    for _, _, r in g.edges(data="relation"):
        rels[r] = rels.get(r, 0) + 1
    print(f"{len(ids)} records; nodes {kinds}; links {rels}")

    rows, paths = [], []
    for q in TESTS:
        for on in (False, True):
            resp = eng.search(queries[q]["question"], queries[q], args.method, k=20, graph=g if on else None)
            ps = [r.passage for r in resp.results]
            s = score_ranking(ps, refs[q])
            rows.append({"query_id": q, "method": args.method, "graph": "on" if on else "off",
                         "recall@5": s["recall@5"], "mrr@5": round(s["mrr@5"], 4),
                         "first_match_rank": first_rank_any(ps, refs[q]),
                         "graph_passages_in_top5": sum(bool(r.path) for r in resp.results[:5])})
            if on:
                paths += [{"query_id": q, "rank": r.rank, "passage_id": r.passage.passage_id, "path": r.path,
                           "support": r.support} for r in resp.results if r.path]
    for on in ("off", "on"):
        mr = [r for r in rows if r["graph"] == on]
        rows.append({"query_id": "MEAN", "method": args.method, "graph": on,
                     **{m: round(sum(r[m] for r in mr) / len(mr), 4) for m in ("recall@5", "mrr@5")}})
    with open(config.REPORTS / "graph_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(paths, open(config.REPORTS / "graph_paths.json", "w"), indent=2, ensure_ascii=False)
    for r in rows:
        print(f"{r['query_id']:5} graph {r['graph']:3} R@5={r['recall@5']:.2f} MRR@5={r['mrr@5']:.2f} "
              f"first={r.get('first_match_rank')} from graph in top 5: {r.get('graph_passages_in_top5')}")
    for p in paths:
        print(f"{p['query_id']} rank {p['rank']}: {' -> '.join(p['path'])}  [{p['passage_id']}]")


if __name__ == "__main__":
    main()
