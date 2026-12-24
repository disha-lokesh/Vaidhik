# Where to find the evidence for the ten handwritten answers

This lists the function and the saved result behind each question. The answers must be yours, from your own run.

| # | Code | Evidence to quote |
|---|---|---|
| 1 | `assess` in `vaidhai/quality.py`, `vaidhai/textcheck.py` | `reports/ocr_cer.json`: Hindi Act page 2 or a synthetic scan; Documents tab for the visible page |
| 2 | `import_file` and `Access.version` in `vaidhai/registry.py` | `reports/scenario_checks.json`: the duplicate row (SHA-256 values are in the Documents tab) and the old-citation rows |
| 3 | `rrf` in `vaidhai/hybrid.py` | `reports/retrieval_runs.jsonl`: the three rows for one query ID; coverage line in the Search tab (244 records, 1 million words) |
| 4 | `expand` in `vaidhai/graph.py` | `reports/graph_paths.json` for the path and its source IDs; MEAN rows of `reports/graph_eval.csv` |
| 5 | `rule_problems` in `scripts/check_pairs.py` | one `hard` row of `training_data/relevance_pairs.csv`: pair ID, passage ID, reason |
| 6 | `train` and `main` in `scripts/train_reranker.py` | MEAN rows of `reports/rerank_eval.csv`; the same passage's rank in both runs in `reports/rerank_runs.jsonl` |
| 7 | `check` in `vaidhai/claims.py`, `extract` in `vaidhai/payments.py` | C03 and C04 in `reports/claim_checks.json`; the petition's date in Client review (stored as `None`, shown as "missing") |
| 8 | `segments` in `vaidhai/meetings.py`, `vaidhai/minutes.py` | `reports/meeting_eval.json`; one span in both `reports/meeting_predictions_*.jsonl` files; the Meeting tab |
| 9 | `Access` in `vaidhai/registry.py` | revision and scope-b rows of `reports/scenario_checks.json` |
| 10 | `Reranker.score` in `vaidhai/rerank.py` | `reports/task5_benchmark.json`: median ms, RAM, run count, Recall@5 and MRR@5 |
