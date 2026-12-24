"""Thread and library settings that must be applied BEFORE torch is imported.

On macOS (Apple Silicon), torch and faiss-cpu each ship their own OpenMP runtime;
loading both in one process can segfault on the first encoding batch. We avoid
faiss entirely (exact search over ~5k vectors is a single numpy matrix product)
and pin thread counts so tokenizers, torch and numpy do not oversubscribe the CPU.
"""
import os


def configure(threads: int | None = None):
    n = str(threads or int(os.environ.get("VAIDHAI_THREADS", "4")))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, n)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # last-resort guard on macOS
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
