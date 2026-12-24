"""Paths and fixed settings. Override the pack location with VAIDHAI_PACK."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = Path(os.environ.get("VAIDHAI_PACK", ROOT.parent / "Applied_AI_Student_Pack"))
DATA = PACK / "data"
CORPUS = DATA / "clean_corpus" / "documents.jsonl"
QUERIES = DATA / "evaluation" / "retrieval_queries.jsonl"
REFERENCES = DATA / "evaluation" / "retrieval_reference_passages.jsonl"
MANIFEST = DATA / "document_manifest.json"

ARTIFACTS = Path(os.environ.get("VAIDHAI_ARTIFACTS", ROOT / "artifacts"))
REPORTS = ROOT / "reports"

# Chunking (words, whitespace-separated)
CHUNK_MIN_WORDS = 120
CHUNK_TARGET_MAX = 300
CHUNK_HARD_MAX = 350

# Dense model
DENSE_MODEL = os.environ.get("VAIDHAI_DENSE_MODEL", "BAAI/bge-base-en-v1.5")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Fusion
RRF_K = 60
POOL_SIZE = 20  # each retriever returns this many allowed passages before fusion

# Passage-matching rule for evaluation (declared in README):
# a retrieved chunk matches a reference span when it is from the same document
# and the character overlap is >= MATCH_MIN_FRACTION of the shorter of the two.
MATCH_MIN_FRACTION = 0.5
