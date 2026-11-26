# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "bucket-cache @ git+https://github.com/davanstrien/bucket-cache",
#     "datasets",
#     "numpy",
#     "sentence-transformers",
# ]
# ///
"""Workload check: a GPU run that is killed part-way, then run again.

With CRASH_AFTER set, the process kills itself (SIGKILL, as an out-of-memory
kill would) after that many batches have been computed. A second run without
CRASH_AFTER shows how many batches were kept.

    hf jobs uv run --flavor t4-small --secrets HF_TOKEN -e CACHE_LOCATION=... \
        -e ROWS=8192 -e CRASH_AFTER=10 benchmarks/gpu_crash_resume.py
    hf jobs uv run --flavor t4-small --secrets HF_TOKEN -e CACHE_LOCATION=... \
        -e ROWS=8192 benchmarks/gpu_crash_resume.py
"""

import functools
import io
import os
import signal
import time

import numpy as np
from datasets import load_dataset
from huggingface_hub import model_info

from bucket_cache import Serializer, bucket_cache

CACHE_LOCATION = os.environ["CACHE_LOCATION"]
ROWS = int(os.environ.get("ROWS", "8192"))
CRASH_AFTER = int(os.environ.get("CRASH_AFTER", "0"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1"))
BATCH_SIZE = 256
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
DATASET_ID = "fancyzhx/ag_news"

computed_batches = 0


def array_to_npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def npy_to_array(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


npy = Serializer(extension="npy", dumps=array_to_npy, loads=npy_to_array)


@functools.cache
def load_model(model_id: str, revision: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, revision=revision)
    print(f"model loaded on {model.device}", flush=True)
    return model


@bucket_cache(CACHE_LOCATION, serializer=npy, version="1", flush_every=FLUSH_EVERY)
def embed_batch(texts: list[str], model_id: str, revision: str) -> np.ndarray:
    global computed_batches
    model = load_model(model_id, revision)
    embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True)
    computed_batches += 1
    return embeddings.astype("float32")


revision = model_info(MODEL_ID).sha
texts = load_dataset(DATASET_ID, split=f"train[:{ROWS}]")["text"]

started = time.time()
for start in range(0, len(texts), BATCH_SIZE):
    embed_batch(texts[start : start + BATCH_SIZE], MODEL_ID, revision)
    if CRASH_AFTER and computed_batches == CRASH_AFTER:
        info = embed_batch.cache_info()
        print(f"KILLING after {computed_batches} computed batches: {info}", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
embed_batch.flush()

info = embed_batch.cache_info()
print(
    f"RESULT rows={len(texts)} flush_every={FLUSH_EVERY} hits={info.hits} misses={info.misses} "
    f"seconds={time.time() - started:.1f}"
)
