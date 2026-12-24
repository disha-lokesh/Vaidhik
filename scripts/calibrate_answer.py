"""Task 2: set the "sources cannot answer this" threshold without touching the public questions.

  python scripts/calibrate_answer.py

Compares how much of the question the best passage covers for the 15 train-case questions
(answerable) and for questions this library cannot answer.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import rerank  # noqa: E402
from vaidhai.answer import MIN_COVERAGE  # noqa: E402
from vaidhai.search import SearchEngine  # noqa: E402

UNANSWERABLE = [
    "What GST rate applies to exported cloud software subscriptions?",
    "How many days of paternity leave does a private sector employee receive?",
    "What is the penalty for flying a drone near an airport?",
    "Can a cryptocurrency exchange freeze a customer's wallet?",
    "What helmet standard must an electric scooter rider follow?",
    "How is carbon credit income taxed for a solar farm?",
    "What data breach notice must a mobile app send to its users?",
    "Which documents are needed to register a trademark in Japan?",
    "What is the speed limit for school buses in Karnataka?",
    "Can a podcast host be sued for playing copyrighted music?",
]


def main():
    eng = SearchEngine(use_dense=False)
    yes = list(dict.fromkeys(r["question"] for r in rerank.load_pairs()))
    result = {}
    for name, qs in (("answerable", yes), ("unanswerable", UNANSWERABLE)):
        cov = [eng.answerer.answer(q, eng.search(q, {}, "sparse").results).coverage for q in qs]
        result[name] = cov
        for q, c in sorted(zip(qs, cov), key=lambda x: x[1]):
            print(f"{name:12} {c:.2f}  {q}")
    kept = sum(c >= MIN_COVERAGE for c in result["answerable"])
    refused = sum(c < MIN_COVERAGE for c in result["unanswerable"])
    print(f"threshold {MIN_COVERAGE}: answers {kept} of {len(yes)} answerable, "
          f"refuses {refused} of {len(UNANSWERABLE)} unanswerable")


if __name__ == "__main__":
    main()
