#!/usr/bin/env bash
# Run every Phase 1 step in order. Usage:  bash run_phase1.sh [--no-dense]
set -euo pipefail
cd "$(dirname "$0")"
python scripts/build_registry.py --fresh      # Task 1: registry, hashes, versions, quality gate
python scripts/run_ocr.py                     # Task 1: OCR, CER, meaning guard
python scripts/ner_eval.py tag                # Task 1: entities (+ draft label sheet, never overwritten)
if grep -q ",CHECK," data_work/ner_gold.csv; then
  echo "NER score skipped: data_work/ner_gold.csv still has unchecked rows."
else
  python scripts/ner_eval.py score
fi
python scripts/eval_task2.py "$@"             # Task 2: sparse, dense, hybrid
echo "Done. Start the app with:  python -m streamlit run app.py"
