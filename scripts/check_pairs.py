"""Task 3: check the relevance pairs, by rule and by hand.

  python scripts/check_pairs.py            # rule checks only
  python scripts/check_pairs.py --review   # read each unchecked pair and confirm its label

Rules: every passage is the exact source text at its offsets, comes from a train case,
shares no 8-word run with a public reference passage, and no case family appears in both
training and validation. In review, press Enter to accept the label, f to flip it,
d to delete the pair, s to skip, q to stop. Progress is saved after every answer.
"""
import argparse
import csv
import json
import re
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import config, corpus, rerank  # noqa: E402

NGRAM = 8


def ngrams(text, n=NGRAM):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def rule_problems(rows) -> list[str]:
    docs = {d["document_id"]: d for d in corpus.load_documents()}
    split = {}
    for l in open(config.DATA / "clean_corpus" / "splits.jsonl"):
        r = json.loads(l)
        split[r["document_id"]] = r["split"]
    public = set()
    for l in open(config.REFERENCES):
        for p in json.loads(l)["relevant_passages"]:
            public |= ngrams(p["exact_text"])
    public_questions = {json.loads(l)["question"].strip().lower() for l in open(config.QUERIES)}

    bad, seen, fams, per_q = [], set(), defaultdict(set), defaultdict(Counter)
    for r in rows:
        where = r["pair_id"]
        if docs[r["document_id"]]["text"][r["offset_start"]:r["offset_end"]] != r["passage"]:
            bad.append(f"{where}: passage is not the source text at its offsets")
        if split[r["document_id"]] != "train":
            bad.append(f"{where}: {r['document_id']} is a {split[r['document_id']]} case, not a train case")
        if ngrams(r["passage"]) & public:
            bad.append(f"{where}: shares {NGRAM} words in a row with a public reference passage")
        if r["question"].strip().lower() in public_questions:
            bad.append(f"{where}: uses a public evaluation question")
        if (r["question_id"], r["passage_id"]) in seen:
            bad.append(f"{where}: duplicate pair")
        seen.add((r["question_id"], r["passage_id"]))
        fams[r["split"]] |= {r["case_family_id"], r["question_family_id"]}
        per_q[(r["split"], r["question_id"])][(r["label"], r["pair_type"])] += 1
    if fams["train"] & fams["val"]:
        bad.append(f"families in both training and validation: {fams['train'] & fams['val']}")
    for (_, q), c in per_q.items():
        if not any(k[0] == 1 for k in c) or not c[(0, "hard")] or not c[(0, "easy")]:
            bad.append(f"{q}: needs at least one relevant, one hard and one easy passage")
    val = [k for k in per_q if k[0] == "val"]
    if len(rows) < 60 or len(per_q) < 10 or len(val) < 3:
        bad.append("needs 60+ pairs, 10+ questions and 3+ validation questions")
    return bad


def save(rows):
    with open(rerank.PAIRS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def review(rows):
    todo = [r for r in rows if r["checked"].strip().lower() != "yes"]
    print(f"{len(todo)} pairs to check. Enter = label is right, f = flip, d = delete, s = skip, q = stop.\n")
    for n, r in enumerate(todo, 1):
        print("=" * 90)
        print(f"[{n}/{len(todo)}] {r['pair_id']}  QUESTION: {r['question']}")
        print(textwrap.fill(re.sub(r"\s+", " ", r["passage"]), 90))
        print(f"\nLABEL {r['label']} ({'relevant' if r['label'] else 'irrelevant'}, {r['pair_type']}). {r['reason']}")
        a = input("> ").strip().lower()
        if a == "q":
            break
        if a == "s":
            continue
        if a == "d":
            rows.remove(r)
        else:
            if a == "f":
                r["label"] = 1 - r["label"]
                r["pair_type"] = "positive" if r["label"] else "hard"
                r["reason"] = input("reason for the new label: ").strip() or "label changed on review"
            r["checked"] = "yes"
        save(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true")
    args = ap.parse_args()
    rows = rerank.load_pairs()
    if args.review:
        review(rows)
        rows = rerank.load_pairs()
    bad = rule_problems(rows)
    by = Counter((r["split"], r["pair_type"]) for r in rows)
    print(f"{len(rows)} pairs, {len({r['question_id'] for r in rows})} questions, "
          f"{len({r['question_family_id'] for r in rows})} question case families")
    print("  " + ", ".join(f"{s} {t}: {n}" for (s, t), n in sorted(by.items())))
    print(f"  checked by hand: {sum(r['checked'].strip().lower() == 'yes' for r in rows)} of {len(rows)}")
    for b in bad:
        print("PROBLEM", b)
    print("rule checks passed" if not bad else f"{len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
