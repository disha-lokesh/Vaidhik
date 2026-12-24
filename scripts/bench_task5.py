"""Task 5: time one search configuration before and after one change.

  python scripts/bench_task5.py

Configuration: Hybrid top 20 plus the preferred reranker, ten public cases, all 244 records.
Before: the 20 passages are scored in one batch, padded to the longest passage.
After:  they are sorted by length and scored in batches of 4, so short ones are not padded.
Each version runs in its own process so peak RAM is measured separately: one warm-up
question, then every question 3 times. Nothing is cached between requests.
Writes reports/task5_benchmark.json and task5_benchmark.md.
"""
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPEATS = 3
VERSIONS = {"before": "padded", "after": "sorted"}


def rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def worker(batching: str) -> dict:
    from vaidhai import runtime
    runtime.configure()
    from eval_task2 import load_jsonl, query_text
    from vaidhai import config, rerank
    from vaidhai.evaluate import score_ranking
    from vaidhai.search import SearchEngine
    eng = SearchEngine(use_dense=True)
    if eng.dense is None:
        sys.exit(f"dense index unavailable: {eng.dense_error}")
    model = rerank.load_frozen("preferred", batching=batching)
    manifest = json.load(open(config.MANIFEST))
    refs = {r["query_id"]: r["relevant_passages"] for r in load_jsonl(config.REFERENCES)}
    qs = [(q, query_text(q, manifest)) for q in load_jsonl(config.QUERIES)]
    eng.search(qs[0][1], qs[0][0], "hybrid", reranker=model)  # warm-up, not timed
    total, search_only, quality, ranks = [], [], [], {}
    for rep in range(REPEATS):
        for q, text in qs:
            t = time.perf_counter()
            eng.search(text, q, "hybrid", k=20)
            search_only.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            resp = eng.search(text, q, "hybrid", k=20, reranker=model)
            total.append((time.perf_counter() - t) * 1000)
            if rep == 0:
                ps = [r.passage for r in resp.results]
                quality.append(score_ranking(ps, refs[q["query_id"]]))
                ranks[q["query_id"]] = [p.passage_id for p in ps]
    return {"ms": total, "hybrid_only_ms": search_only, "peak_rss_mib": rss_mib(), "ranks": ranks,
            "recall@5": sum(s["recall@5"] for s in quality) / len(quality),
            "mrr@5": sum(s["mrr@5"] for s in quality) / len(quality)}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print("RESULT " + json.dumps(worker(sys.argv[2])))
        return
    res = {}
    for name, batching in VERSIONS.items():
        print(f"measuring {name} ({batching}) ...", flush=True)
        p = subprocess.run([sys.executable, __file__, "--worker", batching], capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            sys.exit(p.stderr[-1500:] or "the measuring process failed")
        res[name] = json.loads(line[7:])
    b, a = res["before"], res["after"]
    same = sum(b["ranks"][q] == a["ranks"][q] for q in b["ranks"])
    table = [{"version": n, "recall@5": round(r["recall@5"], 2), "mrr@5": round(r["mrr@5"], 2),
              "median_ms": round(statistics.median(r["ms"])), "mean_ms": round(statistics.mean(r["ms"])),
              "max_ms": round(max(r["ms"])), "hybrid_only_median_ms": round(statistics.median(r["hybrid_only_ms"])),
              "peak_rss_mib": round(r["peak_rss_mib"])} for n, r in res.items()]
    saved = 1 - statistics.median(a["ms"]) / statistics.median(b["ms"])
    keep = saved > 0 and a["mrr@5"] >= b["mrr@5"] and a["recall@5"] >= b["recall@5"]
    out = {"configuration": "Hybrid top 20 + preferred reranker, 10 public cases, 244 records, 1,000,000 words",
           "machine": f"{platform.machine()} {platform.system()}, {os.cpu_count()} cores, CPU only",
           "repeats": REPEATS, "requests_per_version": len(b["ms"]), "cache": "none between requests",
           "table": table, "median_time_saved": round(saved, 3), "same_order": f"{same} of {len(b['ranks'])} questions",
           "decision": "keep the change" if keep else "reject the change"}
    from vaidhai import config
    json.dump(out, open(config.REPORTS / "task5_benchmark.json", "w"), indent=2)
    with open(config.REPORTS / "task5_benchmark.md", "w") as f:
        f.write("| " + " | ".join(table[0]) + " |\n" + "|---" * len(table[0]) + "|\n")
        f.writelines("| " + " | ".join(map(str, r.values())) + " |\n" for r in table)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
