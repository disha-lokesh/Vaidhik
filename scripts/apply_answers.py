"""Task 3: save the answers from the pair-check page into the training pairs.

  python scripts/apply_answers.py P007=1 P008=1 P009=0 ...

1 = the passage helps answer the question, 0 = it does not. Each answered pair is marked
checked. Pairs missing from the file (deleted by mistake, or dropped) come back from
training_data/pairs_draft_90.csv as unchecked. Earlier checks are kept. Safe to run again.
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import rerank  # noqa: E402

DRAFT = rerank.PAIRS.with_name("pairs_draft_90.csv")


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["pair_id"]: r for r in csv.DictReader(f)}


def main():
    draft = read(DRAFT)
    answers = {}
    for a in sys.argv[1:]:
        m = re.fullmatch(r"(P\d{3})=([01])", a)
        if not m or m[1] not in draft:
            sys.exit(f"Cannot read '{a}'. Nothing was saved. Use answers like P007=1.")
        answers[m[1]] = m[2]
    if not answers:
        sys.exit("No answers given. Copy the command from the pair-check page.")
    rows = {**draft, **read(rerank.PAIRS)}
    changed = []
    for pid, label in answers.items():
        r = dict(draft[pid])
        if label != r["label"]:
            changed.append(pid)
            r.update(label=label, pair_type="positive" if label == "1" else "hard",
                     reason="Label changed from the AI draft during the hand check.")
        r["checked"] = "yes"
        rows[pid] = r
    tmp = rerank.PAIRS.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(draft["P001"]))
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    tmp.replace(rerank.PAIRS)
    todo = [k for k in sorted(rows) if rows[k]["checked"].strip().lower() != "yes"]
    print(f"Saved {len(answers)} answers. You changed {len(changed)} draft labels: {', '.join(changed) or 'none'}.")
    print(f"{len(rows) - len(todo)} of {len(rows)} pairs checked. Still to check: {', '.join(todo) or 'none'}")


if __name__ == "__main__":
    main()
