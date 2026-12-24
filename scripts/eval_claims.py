"""Task 4: run the claim checker on C01 to C09 and score it.

  python scripts/eval_claims.py

The expected decision is read only after every prediction is made.
Writes reports/claim_checks.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import claims, config, corpus  # noqa: E402
from vaidhai.registry import Access, Registry  # noqa: E402


def run():
    reg = Registry(config.ARTIFACTS / "registry.sqlite")
    docs = {d["document_id"]: d for d in corpus.load_documents()}
    cases = [json.loads(l) for l in open(config.DATA / "references" / "claim_checks.jsonl") if l.strip()]
    out = []
    for c in cases:
        decision, reason = claims.check_reference(c["claim"], c["cited_evidence"], Access(reg, c["matter_id"]), docs)
        out.append({"claim_id": c["claim_id"], "claim": c["claim"], "cited": c["cited_evidence"]["document_id"],
                    "version": c["cited_evidence"].get("version_id"), "decision": decision, "reason": reason})
    for row, c in zip(out, cases):  # scoring only
        row["expected"] = "supported" if c["reference_status"] == "supported_as_party_assertion" else "unsupported"
        row["correct"] = row["decision"] == row["expected"]
    sup = [r for r in out if r["expected"] == "supported"]
    uns = [r for r in out if r["expected"] == "unsupported"]
    return {"cases": out, "n": len(out), "accuracy": round(sum(r["correct"] for r in out) / len(out), 4),
            "false_acceptance_rate": round(sum(r["decision"] == "supported" for r in uns) / len(uns), 4),
            "supported_accepted": f"{sum(r['correct'] for r in sup)} of {len(sup)}",
            "decision_counts": dict(Counter(r["decision"] for r in out))}


if __name__ == "__main__":
    res = run()
    config.REPORTS.mkdir(exist_ok=True)
    json.dump(res, open(config.REPORTS / "claim_checks.json", "w"), indent=2, ensure_ascii=False)
    for r in res["cases"]:
        print(f"{r['claim_id']} {r['decision']:12} expected {r['expected']:12} {'ok ' if r['correct'] else 'MISS'} {r['reason']}")
    print({k: v for k, v in res.items() if k != "cases"})
