# Running VaidhAI on your laptop

## Phases 2 and 3 (after phase 1 already works)

Nothing to install and nothing to re-embed.

```bash
cd vaidhai
source .venv/bin/activate

# 1. Check the 90 training pairs by hand (about an hour; you can stop with q and continue later)
python scripts/check_pairs.py --review

# 2. Everything else, in order. caffeinate keeps the Mac awake while it trains.
caffeinate -i bash run_phase2.sh

# 3. Look at the results
python -m streamlit run app.py
```

You can also run the steps one at a time; `run_phase2.sh` lists them with what each one does.

| Step | Rough time on a MacBook Air (estimate) |
|---|---|
| `train_reranker.py` | 5 to 15 minutes, plus a 90 MB download the first time |
| `train_meeting.py` | 20 to 60 minutes, plus a 330 MB download the first time; it prints the time left |
| `train_meeting.py --device mps` | usually faster (Apple GPU) |
| `bench_task5.py` | a few minutes; close other apps so the timing is fair |
| Every other step | under 2 minutes |

**To try the pipeline before checking the pairs:** `python scripts/train_reranker.py --allow-unchecked`.
The app and report then mark the result as provisional. Train again after the check.

## Then finish the submission

1. `python scripts/check_names.py` to check the names and dates sheet and get its score.
2. Write your sentences in `docs/report_notes.md`, then `python scripts/make_report.py`.
3. Read the "Libraries and AI help" section of `README.md` and make sure it is true.
4. Record the video with `docs/video_script.md`. Write the ten answers with `docs/handwritten_guide.md`.
5. `python scripts/make_submission.py` (add `--with-models` to include the trained models).

## Fresh setup

```bash
conda deactivate                    # repeat until "(base)" disappears
cd vaidhai
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
brew install tesseract tesseract-lang
bash run_phase1.sh                  # the first run embeds the library for about 10 minutes
```

The pack must sit next to this folder (`../Applied_AI_Student_Pack`), or set
`VAIDHAI_PACK=/path/to/Applied_AI_Student_Pack`.

## If something goes wrong

- **Dense search crashes on macOS:** `VAIDHAI_THREADS=1 python scripts/eval_task2.py --batch-size 4`.
- **A package is "not found" in the app:** start it with `python -m streamlit run app.py` after
  `source .venv/bin/activate`. A bare `streamlit` can pick up conda's copy.
- **A step failed in the app:** the message has a reference code; find it in the **Reliability** tab.
- **Reset the demo:** `python scripts/build_registry.py --fresh` then `python scripts/run_ocr.py`.
- **`.gitignore` is hidden in Finder:** press Cmd+Shift+. or run `ls -a`. `gitignore.txt` is a visible copy.
