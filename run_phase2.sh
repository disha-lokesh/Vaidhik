#!/usr/bin/env bash
# Run every Phase 2 and 3 step in order. Usage:  bash run_phase2.sh
# Check the training pairs first:  python scripts/check_pairs.py --review
set -euo pipefail
cd "$(dirname "$0")"
python scripts/check_pairs.py                 # rule checks on the 90 pairs
python scripts/train_reranker.py              # Task 3: both rerankers (stops if pairs are unchecked)
python scripts/eval_task3.py                  # Task 3: ten public cases, same Hybrid pool
python scripts/eval_graph.py                  # Task 2: graph links off and on
python scripts/calibrate_answer.py            # Task 2: when to refuse an answer
python scripts/eval_claims.py                 # Task 4: nine supplied claims
python scripts/train_meeting.py "$@"          # Task 4: meeting roles (add --device mps for the Apple GPU)
python scripts/check_scenarios.py             # Task 5: duplicates, versions, client separation, failure
python scripts/bench_task5.py                 # Task 5: before and after timing
python scripts/make_report.py                 # two-page report
echo "Done. Start the app with:  python -m streamlit run app.py"
