# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "bucket-cache @ git+https://github.com/davanstrien/bucket-cache",
#     "datasets",
#     "numpy",
#     "sentence-transformers",
# ]
# ///
"""Embed a dataset in batches on a GPU, with each batch cached in a bucket.

Run it on a GPU Job. Run it again with more ROWS and only the new batches use
the GPU. Run it a third time on a CPU Job: every batch is a hit, so the model is
never loaded.

    export CACHE_LOCATION=hf://buckets/<username>/<bucket>/embeddings
    hf jobs uv run --flavor t4-small --secrets HF_TOKEN \
        -e CACHE_LOCATION=$CACHE_LOCATION -e ROWS=2048 examples/embed_on_gpu.py
    hf jobs uv run --flavor t4-small --secrets HF_TOKEN \
        -e CACHE_LOCATION=$CACHE_LOCATION -e ROWS=3072 examples/embed_on_gpu.py
    hf jobs uv run --flavor cpu-basic --secrets HF_TOKEN \
        -e CACHE_LOCATION=$CACHE_LOCATION -e ROWS=3072 examples/embed_on_gpu.py
"""

import functools
import io
import os
import time

import numpy as np
from datasets import load_dataset
from huggingface_hub import model_info

from bucket_cache import Serializer, bucket_cache

CACHE_LOCATION = os.environ["CACHE_LOCATION"]
ROWS = int(os.environ.get("ROWS", "2048"))
BATCH_SIZE = 256
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
DATASET_ID = "fancyzhx/ag_news"


def array_to_npy(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def npy_to_array(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


npy = Serializer(extension="npy", dumps=array_to_npy, loads=npy_to_array)


@functools.cache
def load_model(model_id: str, revision: str):
    """Load the model once per process, and only when a batch needs computing."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, revision=revision)
    print(f"model loaded on {model.device}")
    return model


@bucket_cache(CACHE_LOCATION, serializer=npy)
def embed_batch(texts: list[str], model_id: str, revision: str) -> np.ndarray:
    """Embed one batch. The model id and revision are arguments, so they are in the key."""
    model = load_model(model_id, revision)
    embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True)
    return embeddings.astype("float32")


revision = model_info(MODEL_ID).sha
texts = load_dataset(DATASET_ID, split=f"train[:{ROWS}]")["text"]

started = time.time()
batches = []
for start in range(0, len(texts), BATCH_SIZE):
    batches.append(embed_batch(texts[start : start + BATCH_SIZE], MODEL_ID, revision))
embeddings = np.concatenate(batches)
elapsed = time.time() - started

info = embed_batch.cache_info()
print(f"model={MODEL_ID}@{revision[:8]} rows={len(texts)} embeddings={embeddings.shape}")
print(f"batches: hits={info.hits} misses={info.misses} seconds={elapsed:.1f}")
