"""Make the code ZIP for the submission form.

  python scripts/make_submission.py                 # models left out, commands in README reproduce them
  python scripts/make_submission.py --with-models   # models included (about 500 MB)

Leaves out .venv, caches, uploads, git history, secrets and the student pack.
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidhai import config, rerank  # noqa: E402

SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "artifacts", "Applied_AI_Student_Pack", ".ipynb_checkpoints",
             ".vscode", ".idea", "data_cache"}
SKIP_NAMES = {".DS_Store", ".env"}
WEIGHTS = {".safetensors", ".bin", ".pt"}
EXPECTED = ["technical_report.pdf", "retrieval_eval.csv", "rerank_eval.csv", "reranker_training_log.jsonl",
            "reranker_validation_predictions.csv", "graph_eval.csv", "claim_checks.json", "meeting_eval.json",
            "meeting_training_log.jsonl", "meeting_predictions_fine_tuned.jsonl", "ner_eval.json",
            "scenario_checks.json", "task5_benchmark.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-models", action="store_true")
    args = ap.parse_args()
    out, count = config.ROOT.parent / "vaidhai_submission.zip", 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(config.ROOT.rglob("*")):
            rel = p.relative_to(config.ROOT)
            if not p.is_file() or SKIP_DIRS & set(rel.parts) or p.name in SKIP_NAMES:
                continue
            if p.suffix in WEIGHTS and not args.with_models:
                continue
            z.write(p, Path("vaidhai") / rel)
            count += 1
    print(f"{out}: {count} files, {out.stat().st_size / 2**20:.1f} MB")
    problems = [f"reports/{n} is missing" for n in EXPECTED if not (config.REPORTS / n).exists()]
    unchecked = sum(r["checked"].strip().lower() != "yes" for r in rerank.load_pairs())
    if unchecked:
        problems.append(f"{unchecked} training pairs are not checked")
    if problems:
        print("Before you submit:")
        for p in problems:
            print("  -", p)


if __name__ == "__main__":
    main()
