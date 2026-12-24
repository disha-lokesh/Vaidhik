"""Task 3 preparation: pull label candidates for YOUR questions about train cases.

  python scripts/relevance_candidates.py data_work/relevance_questions.jsonl

Input: one JSON object per line, written by you:
  {"question_id": "T01", "question": "...", "case_family_id": "family-..."}
The family must be a train family (see data/clean_corpus/splits.jsonl).

Output: data_work/relevance_candidates.csv with the hybrid top 20 for each question
(sparse only when the dense model is unavailable), ready for you to label 1 or 0 with
a reason. A leakage check drops any passage that shares an 8-word run with a public
reference passage, and refuses questions from non-train families.
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import runtime  # noqa: E402
runtime.configure()

from vaidhai import config  # noqa: E402
from vaidhai.search import SearchEngine  # noqa: E402

NGRAM = 8


def ngrams(text, n=NGRAM):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main(path):
    splits = {json.loads(l)["case_family_id"]: json.loads(l)["split"]
              for l in open(config.DATA / "clean_corpus" / "splits.jsonl")}
    public = set()
    for l in open(config.REFERENCES):
        for p in json.loads(l)["relevant_passages"]:
            public |= ngrams(p["exact_text"])
    questions = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    bad = [q for q in questions if splits.get(q["case_family_id"]) != "train"]
    if bad:
        sys.exit(f"not train families: {[q['question_id'] for q in bad]}")
    eng = SearchEngine(use_dense=True)
    if eng.dense is None:
        print(f"dense unavailable, using sparse only: {eng.dense_error}")
    out = config.ROOT / "data_work" / "relevance_candidates.csv"
    out.parent.mkdir(exist_ok=True)
    dropped = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question", "case_family_id", "rank", "passage_id", "document_id",
                    "doc_family", "offset_start", "offset_end", "passage", "label", "reason"])
        for q in questions:
            resp = eng.search(q["question"], {}, "hybrid" if eng.dense else "sparse", k=20)
            for r in resp.results:
                if ngrams(r.passage.text) & public:
                    dropped += 1
                    continue
                w.writerow([q["question_id"], q["question"], q["case_family_id"], r.rank,
                            r.passage.passage_id, r.doc["document_id"], r.doc["case_family_id"],
                            r.passage.start, r.passage.end, r.passage.text, "", ""])
    print(f"{len(questions)} questions -> {out} ({dropped} candidates dropped by the leakage check)")


if __name__ == "__main__":
    main(sys.argv[1])
