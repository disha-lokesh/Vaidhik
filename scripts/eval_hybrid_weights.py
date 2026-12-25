"""Extra experiment: does Hybrid improve if keyword search counts more than meaning search?

  python scripts/eval_hybrid_weights.py 2 3 5      # the keyword weights to try

Meaning (dense) search always has weight 1. Keyword weight 1 is today's Hybrid and is always included.

Rule, fixed before any result was seen:
  1. Score every weight on the 15 training questions only.
  2. Choose the highest mean MRR@5. If tied, the highest Recall@5. If still tied, the smallest weight.
  3. Score only weight 1 and the chosen weight on the 10 public questions. They never affect the choice.

The app, the trained models and the existing reports are not changed.
Writes reports/hybrid_weight_test.json and adds each run to it, so no run is hidden.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()  # must run before torch is imported

from eval_task2 import load_jsonl, query_text  # noqa: E402
from vaidhai import config, corpus, filters, hybrid, rerank  # noqa: E402
from vaidhai.evaluate import first_rank_any, score_ranking  # noqa: E402
from vaidhai.sparse import SparseIndex  # noqa: E402

OUT = config.REPORTS / "hybrid_weight_test.json"


def weighted_rrf(sparse_list, dense_list, sparse_weight, k=config.RRF_K, top=config.POOL_SIZE):
    """Same as hybrid.rrf, but each keyword vote is multiplied by sparse_weight."""
    score = {}
    for weight, lst in ((sparse_weight, sparse_list), (1.0, dense_list)):
        for rank, (i, _) in enumerate(lst, start=1):
            score[i] = score.get(i, 0.0) + weight / (k + rank)
    return sorted(score.items(), key=lambda x: -x[1])[:top]


def training_questions():
    """The 15 questions with the passages marked relevant (label 1) in the checked pairs."""
    out = {}
    for r in rerank.load_pairs():
        if r["checked"].strip().lower() != "yes":
            sys.exit(f"{r['pair_id']} is not checked yet")
        q = out.setdefault(r["question_id"], {"id": r["question_id"], "text": r["question"], "refs": []})
        if r["label"] == 1:
            q["refs"].append({k: r[k] for k in ("document_id", "offset_start", "offset_end")})
    return list(out.values())


def public_questions():
    refs = {r["query_id"]: r["relevant_passages"] for r in load_jsonl(config.REFERENCES)}
    manifest = json.load(open(config.MANIFEST, encoding="utf-8"))
    return [{"id": q["query_id"], "text": query_text(q, manifest), "refs": refs[q["query_id"]], "filters": q}
            for q in load_jsonl(config.QUERIES)]


def measure(ranked, refs):
    s = score_ranking(ranked, refs)
    return {"recall@5": s["recall@5"], "mrr@5": s["mrr@5"], "first_rank": first_rank_any(ranked, refs, config.POOL_SIZE)}


def evaluate(questions, weights, docs, passages, sparse, dense):
    """{setting: {question id: scores}} for each weight, plus each search on its own."""
    out = {name: {} for name in ("keyword only", "meaning only", *weights)}
    for q in questions:
        allowed, _ = filters.allowed_documents(docs, q.get("filters", {}))
        sp = sparse.search(q["text"], allowed, config.POOL_SIZE)
        de = dense.search(q["text"], allowed, config.POOL_SIZE)
        if weighted_rrf(sp, de, 1.0) != hybrid.rrf(sp, de):
            sys.exit("weight 1 does not match the app's Hybrid, so the comparison would be wrong")
        lists = {"keyword only": sp, "meaning only": de, **{w: weighted_rrf(sp, de, w) for w in weights}}
        for name, lst in lists.items():
            out[name][q["id"]] = measure([passages[i] for i, _ in lst], q["refs"])
    return out


def mean(scores, metric):
    return sum(s[metric] for s in scores.values()) / len(scores)


def choose(train, weights):
    return max(weights, key=lambda w: (round(mean(train[w], "mrr@5"), 9), round(mean(train[w], "recall@5"), 9), -w))


def place(rank):
    return f"rank {rank}" if rank else f"not in the top {config.POOL_SIZE}"


def moved(a, b):
    """Question ids whose first relevant passage changed rank, biggest move first."""
    r = {q: (a[q]["first_rank"] or config.POOL_SIZE + 1, b[q]["first_rank"] or config.POOL_SIZE + 1) for q in a}
    return sorted((q for q in r if r[q][0] != r[q][1]), key=lambda q: -abs(r[q][0] - r[q][1]))


def table(title, scores, names, chosen=None):
    print(f"\n{title}\n  {'Setting':22} Recall@5   MRR@5")
    for n in names:
        label = n if isinstance(n, str) else f"keyword weight {n:g}"
        print(f"  {label:22} {mean(scores[n], 'recall@5'):8.3f} {mean(scores[n], 'mrr@5'):7.3f}"
              + ("   chosen" if n == chosen else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="+", type=float, help="keyword weights to try, such as 2 3 5")
    args = ap.parse_args()
    if not all(0 < w < float("inf") for w in args.weights):
        sys.exit("weights must be numbers above 0")
    weights = sorted({1.0, *args.weights})

    docs = corpus.load_documents()
    passages = corpus.build_passages(docs)
    cache = config.ARTIFACTS / f"emb_{config.DENSE_MODEL.replace('/', '__')}_{len(passages)}.npy"
    if not cache.exists():
        sys.exit(f"Saved embeddings not found: {cache}\nStopped, so that nothing is embedded again.")

    history = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    if history:
        print(f"Note: this is run {len(history) + 1}. You have already seen public scores from an earlier run, "
              "so say that in your write-up.")
    prediction = input("Type your prediction, then press Enter:\n> ").strip()
    if not prediction:
        sys.exit("Write a prediction first. Nothing was run.")
    predicted_at = datetime.now().astimezone().isoformat(timespec="seconds")

    from vaidhai.dense import DenseIndex
    sparse = SparseIndex(passages)
    dense = DenseIndex(passages, {d["document_id"]: d for d in docs})

    questions = training_questions()
    train = evaluate(questions, weights, docs, passages, sparse, dense)
    best = choose(train, weights)
    compared = sorted({1.0, best})
    public = evaluate(public_questions(), compared, docs, passages, sparse, dense)

    table(f"TRAINING QUESTIONS ({len(questions)}), used to choose the weight", train,
          ["keyword only", "meaning only", *weights], best)
    table(f"PUBLIC QUESTIONS ({len(public[1.0])}), scored after the choice", public, compared, best)
    if best == 1.0:
        print("  The rule kept equal weights, so there is no second setting to compare.")

    other = best if best != 1.0 else weights[-1]
    ids = moved(train[1.0], train[other])
    print(f"\nTraining questions whose first relevant passage moved, weight 1 against {other:g}: "
          f"{len(ids)} of {len(questions)}")
    if ids:
        q = next(q for q in questions if q["id"] == ids[0])
        print(f"  Biggest move: {q['id']}. {q['text']}")
        for n in ("keyword only", "meaning only", 1.0, other):
            print(f"    {n if isinstance(n, str) else f'keyword weight {n:g}'}: {place(train[n][q['id']]['first_rank'])}")
    pub_ids = moved(public[1.0], public[best])
    if best != 1.0:
        print(f"Public questions that moved: {len(pub_ids)} of {len(public[1.0])}")
        for i in sorted(pub_ids):
            print(f"  {i}: {place(public[1.0][i]['first_rank'])} before, {place(public[best][i]['first_rank'])} after")

    old = config.REPORTS / "retrieval_eval.csv"
    if old.exists():
        row = next(r for r in csv.DictReader(open(old, encoding="utf-8"))
                   if r["query_id"] == "MEAN" and r["method"] == "hybrid")
        same = all(abs(float(row[m]) - mean(public[1.0], m)) < 0.001 for m in ("recall@5", "mrr@5"))
        print("\nCheck: weight 1 " + ("gives the same public scores as your existing report." if same else
              f"does NOT match your existing report ({row['recall@5']} / {row['mrr@5']}). Tell Claude before you write."))

    def pack(scores):
        return {str(n): {"mean_recall@5": round(mean(s, "recall@5"), 4), "mean_mrr@5": round(mean(s, "mrr@5"), 4),
                         "questions": s} for n, s in scores.items()}
    history.append({"run": len(history) + 1, "prediction": prediction, "prediction_written_at": predicted_at,
                    "weights_tried": weights, "rule": "highest training MRR@5, then Recall@5, then smallest weight",
                    "chosen_keyword_weight": best, "training": pack(train), "public": pack(public)})
    OUT.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved to reports/{OUT.name}")


if __name__ == "__main__":
    main()
