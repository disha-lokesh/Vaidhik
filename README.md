# VaidhAI

A local, CPU-only app for the IIT Kanpur Applied AI assignment. It reads a lawyer's files,
searches the supplied legal library, compares two parties' payment accounts and turns a
meeting transcript into minutes. Every result opens its source.

## What you need

- Python 3.13 (used here on a MacBook Air, Apple Silicon), 8 GB RAM, about 3 GB of free disk space.
- Tesseract: `brew install tesseract tesseract-lang` (Linux: `apt install tesseract-ocr tesseract-ocr-hin`).
- The student pack beside this folder (`../Applied_AI_Student_Pack`), or
  `export VAIDHAI_PACK=/path/to/Applied_AI_Student_Pack`.
- Internet for the first run only, to download three models: `BAAI/bge-base-en-v1.5` (about 440 MB),
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (about 90 MB) and `distilroberta-base` (about 330 MB).
- No paid API, GPU or account.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run everything

```bash
bash run_phase1.sh                 # files, OCR, entities, search index and search scores
bash run_phase2.sh                 # reranker, graph, claims, meeting model, checks, timing, report
python -m streamlit run app.py     # the app
```

The first Phase 1 run embeds the library (588 s on the MacBook Air); later runs reuse it.
Each training script prints its own progress and time left. `run_phase2.sh` stops if the
training pairs have not been checked by hand.

| Step | Command | Writes |
|---|---|---|
| Check the training pairs | `python scripts/check_pairs.py --review` | `training_data/relevance_pairs.csv` |
| Train both rerankers (Task 3) | `python scripts/train_reranker.py` | `models/reranker_hard`, `models/reranker_easy`, `reports/reranker_*` |
| Score them on the ten public cases | `python scripts/eval_task3.py` | `reports/rerank_eval.csv`, `rerank_runs.jsonl` |
| Graph links off and on (Task 2) | `python scripts/eval_graph.py` | `artifacts/graph.json`, `reports/graph*` |
| When to refuse an answer (Task 2) | `python scripts/calibrate_answer.py` | printed only |
| Nine claim checks (Task 4) | `python scripts/eval_claims.py` | `reports/claim_checks.json` |
| Train the meeting model (Task 4) | `python scripts/train_meeting.py` | `models/meeting_role`, `reports/meeting_*` |
| Duplicate, revision, client, failure checks (Task 5) | `python scripts/check_scenarios.py` | `reports/scenario_checks.json` |
| Before and after timing (Task 5) | `python scripts/bench_task5.py` | `reports/task5_benchmark.*` |
| Two-page report | `python scripts/make_report.py` | `reports/technical_report.pdf` |
| ZIP to submit | `python scripts/make_submission.py` | `../vaidhai_submission.zip` |

**Reset the demo.** `python scripts/build_registry.py --fresh` then `python scripts/run_ocr.py`
removes uploads from the registry and makes the original reply current again. It does not
touch embeddings, models or labels.

## The app

- **Documents:** upload a PDF; native and OCR text side by side; versions and aliases; click an entity to see it on the page.
- **Search:** typed, petition-derived or supplied question; Sparse, Dense, Hybrid and Hybrid + reranker;
  a short cited answer; graph links on or off; filters and the records they excluded.
- **Client review:** the two accounts side by side, the sentence behind each value, questions about the client's own
  files (limited to the invoice number you name), and the claim checker.
- **Meeting:** predicted roles and minutes beside the client's documents.
- **Results** and **Reliability:** every saved score, the timing table, scenario checks and the error log.

If a model is missing, the app says which step failed and shows what it still can
(sparse search without embeddings, Hybrid order without a reranker). It never fills the gap with a guess.

To see a failure in the normal screens: upload an unreadable PDF in **Documents**, or hide the trained
reranker with `mv models/reranker.json models/reranker.off` and search again (move it back afterwards).
The message shows the failed step and a reference, and the same record is in the error log.

## Task 3: training pairs and reranker

`training_data/relevance_pairs.csv` has 90 pairs: 15 questions from 15 train case families, each with
2 relevant passages, 2 hard negatives (same words or topic, different issue) and 2 easy negatives
(unrelated). The hand check changed one label, P021, so that question has 3 relevant passages and 1 hard
negative. Four questions from four families are held out for validation. `check_pairs.py` refuses a
passage that is not the exact source text, is not from a train case, shares an 8-word run with a public
reference passage, or whose case family is in both training and validation.

**Labels.** An AI assistant drafted the questions, labels and reasons from the source passages. The
`checked` column records which rows were then answered by hand, either with `check_pairs.py --review` or on a check page whose answers `apply_answers.py`
saves. That page showed an AI-written plain-English summary and a key quote, with the full passage one click
away. At first it hid the draft label until an answer was given; partway through
the check it was changed to show the draft label and its reason on every card. The assistant also explained some
pairs in plain English when asked. All 90 pairs were answered and one draft label (P021) was changed.

**Model.** `cross-encoder/ms-marco-MiniLM-L-6-v2`, fine-tuned with softmax cross-entropy of each relevant
passage against the irrelevant passages of its question (Gao et al., 2021, arXiv:2101.08751).

**Ablation.** One change: hard or easy negatives, with the same number of rows for every question except
P021's, which has 1 hard and 2 easy negatives (idea from RocketQA, arXiv:2010.08191). One learning rate and epoch count is chosen for both by mean validation MRR@5, both are
retrained on all pairs, and their SHA-256 is saved in `models/reranker.json` before the public cases are read.
The app refuses a checkpoint whose hash has changed.

## Task 4: claims, meeting roles and minutes

Payment values are read from the selected documents by rules; the supplied reference files are used only for
scoring. The claim checker compares speaker, amount, date, negation and content words with the cited sentence and
answers supported, unsupported or needs review.

The role model is `distilroberta-base`. Input: the speaker and span, plus two spans before and two after.
Rare roles are weighted by 1/sqrt(count); the epoch is chosen on the dev meetings; public_eval is scored once.
"Initial" is the same model with its untrained 12-label head. The plan named DeBERTa-v3-small; DistilRoBERTa
was used instead because it needs no extra tokenizer packages and is lighter on a CPU.

Minutes are built by rules from the predicted roles. An owner or deadline that is not stated stays
"not stated"; suggestions are listed separately; a later turn can accept, revise or cancel an earlier one.

## Task 2: search evaluation

```bash
python scripts/eval_task2.py            # Sparse, Dense, Hybrid
python scripts/eval_task2.py --no-dense # Sparse only (no model download)
```

Writes `reports/retrieval_eval.csv` (per query and mean) and `reports/retrieval_runs.jsonl`
(query text and top 5 passages per method). The first dense run downloads
`BAAI/bge-base-en-v1.5` (about 440 MB) and caches passage embeddings in `artifacts/`.

## Task 1: document registry and page extraction

```bash
python scripts/build_registry.py --fresh
```

Imports the 12 supplied PDFs into `artifacts/registry.sqlite`, extracts native text
with word boxes for the 4 required pages and the 5 client PDFs, and runs the page
quality gate. Writes `reports/extraction_quality.json`. It also self-checks the
duplicate, corrected-copy and client-isolation scenarios.

Current output: 12 files become 11 unique byte versions and 10 documents (the Hindi
duplicate is an alias). The English page 31 and all client PDFs pass the gate.
Hindi page 2 fails it (19% of Hindi words are malformed by legacy font mapping),
and both scans have no text layer, so those three pages go to OCR:

```bash
python scripts/run_ocr.py
```

This needs the Tesseract program (macOS: `brew install tesseract tesseract-lang`).
It OCRs every page the gate rejected, renders it at 300 dpi first, stores the OCR text
and word boxes beside the native text, and writes `reports/ocr_cer.json`.

## Task 1: entities

```bash
python scripts/ner_eval.py tag      # tags the 9 required pages, drafts data_work/ner_gold.csv
python scripts/check_names.py       # check the sheet page by page, then print the score
python scripts/ner_eval.py score    # score again without checking
```

Labels: PERSON, ORG, DATE, AMOUNT, LAW_REF, REFERENCE_ID. Regex rules handle amounts
(INR, Rs., ₹, रुपये, Indian digit grouping), dates (English and Hindi months), law
references (Section, s., धारा, named Acts) and IDs. spaCy `en_core_web_sm` adds
PERSON and ORG on English pages only; where it overlaps a rule match, the rule wins.
Each entity keeps exact offsets into the page text it came from (OCR text where the
quality gate rejected the native text).

**Checked sample.** The label sheet starts as the tagger's output with every row
marked CHECK. An AI assistant (Claude) suggested which rows were right, wrong or missed.
`check_names.py` shows those suggestions one page at a time beside the page text, and I
confirmed or changed each page. Rows end as ok, fix, wrong or added (missed entities). Scoring refuses an unchecked sheet. The metric
is exact start, end and label (`reports/ner_eval.json`).

## Layout

| File | What it does |
|---|---|
| `vaidhai/corpus.py` | Loads the 244 records and splits them into passages with exact offsets |
| `vaidhai/normalize.py` | Legal token normalisation ("s. 74", "Sec. 74", "Section 74" become one token) |
| `vaidhai/sparse.py` | bm25s with English stemming and stopwords over normalised text |
| `vaidhai/dense.py` | bge-base-en-v1.5 embeddings in an exact inner-product search in numpy (no FAISS, which clashes with torch on macOS) |
| `vaidhai/hybrid.py` | Reciprocal rank fusion, k = 60, no tuned weights |
| `vaidhai/filters.py` | Court, date and document-type filters, applied inside each retriever |
| `vaidhai/petition.py` | Derives the Q10 search question from the petition PDF |
| `vaidhai/registry.py` | SQLite registry: hashes, aliases, versions, matter ownership, and the `Access` layer |
| `vaidhai/extract.py` | Native PDF text and word boxes per physical page |
| `vaidhai/quality.py` | Page quality gate (image-only pages, malformed Hindi, unmapped glyphs) |
| `vaidhai/ocr.py` | Tesseract OCR through its command-line tool, with word boxes in PDF points |
| `vaidhai/textcheck.py` | CER (exact and whitespace-normalised) and the amount, date and negation guard |
| `vaidhai/entities.py` | Rule and spaCy entity tagger with exact offsets |
| `vaidhai/nerscore.py` | Exact-span precision, recall and F1, overall and per label |
| `vaidhai/search.py` | One search entry point (sparse, dense, hybrid, filters) used by the app |
| `vaidhai/highlight.py` | Maps an entity span to word boxes and draws it on the page image |
| `app.py` | Streamlit app |
| `scripts/relevance_candidates.py` | Task 3 label candidates with the leakage check |
| `vaidhai/evaluate.py` | Recall@5, MRR@5 and the passage-matching rule |
| `vaidhai/answer.py` | Short cited answers from source sentences, and when to refuse |
| `vaidhai/rerank.py` | Reranker: loading, scoring, hash check of the frozen models |
| `vaidhai/graph.py` | Citation graph over 12 public records, with a supporting passage for every link |
| `vaidhai/payments.py` | Payment status, amount and date from a client document |
| `vaidhai/claims.py` | Supported, unsupported or needs review, with a reason |
| `vaidhai/meetings.py` | Meeting role model and its input format |
| `vaidhai/minutes.py` | Minutes from predicted roles |
| `vaidhai/imports.py` | Upload, duplicate and version handling in the app |
| `vaidhai/errors.py` | Clear error messages and the diagnostics log |
| `vaidhai/textutil.py` | Sentence splitting with offsets |

## Assumptions (declared)

- **Chunking.** Split on blank lines; merge short paragraphs up to about 300 words;
  split paragraphs over 350 words at sentence ends; never cross records or statute pages.
  `text[start:end] == passage` holds for every passage (4,767 passages).
- **Passage matching.** A retrieved passage matches a reference span when it is from
  the same document and the character overlap is at least 50% of the shorter span.
  Each reference counts once.
- **Filters.** A null filter value means no filter. When a filter is set and a
  record's metadata is null, the record is excluded and the reason is recorded.
- **Filters before fusion.** Each retriever returns its own top 20 allowed passages,
  then RRF fuses them.
- **Petition question (Q10).** Keep the petition sentences that state the dispute or the
  research request, strip IDs, amounts and dates, and prepend the fixed task question.
  The same text is used for every method. Nothing is tied to the supplied file.
- **Dense header.** Passages are embedded with a "title | date" header; offsets stay on
  the raw text.

- **Duplicates and versions.** Files are identified by the SHA-256 of their bytes.
  Identical bytes under another name become an alias. A corrected copy is a new
  version of the same document; a citation pinned to the old version keeps opening
  it and reports that a newer copy exists.
- **Isolation.** All document reads go through `Access(registry, matter_id)`. Shared
  law has no matter; a request for another matter's document is refused without
  revealing its content.
- **Quality gate thresholds.** Fewer than 40 visible characters means an image page.
  More than 2% of Hindi words starting with a vowel sign or containing a split
  virama means corrupted text. Both thresholds are fixed rules, not fitted to the pack.

## Results so far

### Task 1: OCR (Tesseract 5, 300 dpi render, `reports/ocr_cer.json`)

| Page | Native text | OCR | CER exact (NFC) | CER whitespace-normalised | Meaning guard |
|---|---|---|---|---|---|
| English synthetic scan p1 | none (image) | eng | 0.009 | 0.000 | amounts, dates and "NOT" preserved |
| Hindi synthetic scan p1 | none (image) | hin | 0.019 | 0.013 | flags an error: the Latin ID "OCR-2026-004" is read as "000२-2026-004" |
| Hindi Contract Act p2 | corrupted (19% malformed words) | hin | no reference | no reference | native text has 0 of the 9 negations OCR finds ("िहीं" for "नहीं") |

Confirmed on the MacBook Air (Homebrew Tesseract): the same CER values and the same
guard result. Mean word confidence 96.1 (English scan), 94.2 (Hindi scan), 93.3
(Hindi Act page 2).

### Task 1: registry (MacBook Air run)

12 files become 11 unique byte versions and 10 documents. The Hindi duplicate is
recognised by its SHA-256 and kept as an alias. After selecting response v2, a
citation pinned to v1 still opens v1's bytes and reports that a newer copy exists.
Client B is refused Client A's petition. English page 31 and all 5 client PDFs pass
the quality gate; Hindi page 2 (19.1% malformed words) and both scans go to OCR.

### Task 1: entities

On the 9 required pages (79 checked entities): precision 0.863, recall 0.797, F1 0.829.
Dates and amounts score 1.00. Organisations are weak (F1 0.49): Malabar Trading was tagged as a person.

### Task 2: search (MacBook Air, Apple Silicon, CPU only, 20 Dec 2026)

| Method | Recall@5 | MRR@5 | Found in top 20 |
|---|---|---|---|
| Sparse (bm25s, no legal normalisation) | 0.70 | 0.45 | |
| **Sparse (bm25s, with legal normalisation)** | **0.70** | **0.48** | 9 of 10 |
| Dense (bge-base-en-v1.5, one vector per passage) | 0.40 | 0.23 | 7 of 10 |
| Hybrid (RRF, k = 60) | 0.40 | 0.35 | 9 of 10 |
| Dense, windowed MaxP (ablation) | 0.40 | 0.24 | 7 of 10 |
| Hybrid with windowed dense (ablation) | 0.40 | 0.28 | 8 of 10 |

Embedding time: 588 s for 4,767 passages (8.1/s); 713 s for 11,205 windows (15.7/s).

Normalisation moves the Q01 and Q07 reference passages from rank 2 to rank 1.
Each public query has one known positive (Q10 has two), so Recall@5 is close to
hit-or-miss and MRR@5 carries more information. A difference of one or two
queries is not a reliable difference between methods.

### What the dense results show

- **Not a truncation problem.** With the real tokenizer, passages have a median of
  302 tokens and only 10 of 4,767 exceed 512. Windowed scoring (no truncation at all)
  gave the same Recall@5, so it is kept only as an ablation and the cheaper
  one-vector-per-passage index is the configured system. (An earlier character-based
  estimate of about 230 truncated passages was wrong.)
- **The query prefix and normalisation are applied as the model card specifies:** the
  instruction on queries only, L2-normalised vectors, cosine scoring.
- **Most likely cause: domain wording.** The public questions reuse the legal terms of
  their reference passages ("Section 74", "genuine pre-estimate", "no-dues certificate"),
  which BM25 matches exactly. A general-purpose embedding model ranks other passages
  on the same broad topic above them. BM25 beating general dense models on specialised
  text is a known result (BEIR benchmark, Thakur et al., 2021).
- **Fusion.** RRF with equal weights rewards passages found by both lists, so a weak
  dense list pulls some good sparse hits down (Q03: sparse rank 1, hybrid rank 15).
  Weights are not tuned on public queries.

**Decision.** Hybrid stays the candidate generator for Task 3, because its top-20 pool
still contains a known positive for 9 of 10 queries. Ordering inside that pool is the
reranker's job. RRF keeps equal weights; nothing was tuned on the public queries.

### Extra experiment: keyword weight in Hybrid

`python scripts/eval_hybrid_weights.py 4 7 9 15` compares keyword weights on the 15 training questions only.
I predicted 9. Equal weights had the best MRR@5 (0.700, against 0.656 for 9), while weight 4 had the best
Recall@5 (0.811, against 0.778). MRR@5 was the rule set before the run, so equal weights stay.

### Tasks 2 (graph) to 5

Scores are written to `reports/` by the commands above and shown in the **Results** and **Reliability** tabs.
Checks that need no trained model gave these results when the code was written:

| Check | Result |
|---|---|
| Nine supplied claims | 9 correct, 0 of 6 unsupported claims accepted, 3 of 3 supported accepted |
| Scenario checks | 15 of 15 pass |
| Graph, sparse search, Q01, Q03, Q09 | Recall@5 and MRR@5 1.00 with links off and on: sparse already ranks the passage first |
| Refusing to answer | answers 14 of 15 answerable questions, refuses 9 of 10 the library cannot answer |

## Known limits

- Ten public cases with one or two references each: one question moves Recall@5 by about 0.10.
- 90 pairs is a small training set, and four validation questions give a coarse MRR@5.
- The answer threshold is a rule. The petition question passes it narrowly (0.41 against 0.40), and one unanswerable
  question about school buses is wrongly answered.
- Answers are selected source sentences, not new prose, so they can read abruptly.
- Payment, claim and minutes rules were checked on the supplied examples; other wording can give "needs review" or be missed.
- Questions about a client's files cover invoice and payment facts by rule; other questions return the closest sentences.
- A wrong predicted role gives a wrong entry in the minutes.
- The graph covers 12 records and reads law sections and case names by pattern; an unclear section is marked, not guessed.
- The Hindi scan's ID "OCR-2026-004" is misread by OCR; the app flags it.
- The client folders are a filter, not a login.

## Libraries and AI help

Reused: PyMuPDF, Tesseract, spaCy, bm25s, PyStemmer, sentence-transformers, transformers, PyTorch, NumPy, NetworkX,
Streamlit, and the pretrained models named above.

An AI assistant (Claude) helped plan the work, wrote code and tests, drafted the training pairs, explained some of them in plain English during the check, suggested the corrections to the entity sheet, and drafted this
README, the report text and the video outline. All training, embedding and final measurements were run on my own
laptop. I checked the pair labels one by one and confirmed the entity sheet page by page.
