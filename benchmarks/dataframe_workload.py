# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "bucket-cache @ git+https://github.com/davanstrien/bucket-cache",
#     "numpy",
#     "polars",
# ]
# ///
"""Workload check: large dataframes as cached results and as cached arguments.

    hf jobs uv run --flavor cpu-upgrade --secrets HF_TOKEN \
        -e CACHE_LOCATION=hf://buckets/<username>/<bucket>/dataframes -e ROWS=1000000,10000000 \
        benchmarks/dataframe_workload.py
"""

import io
import os
import resource
import sys
import time

import joblib
import numpy as np
import polars as pl

from bucket_cache import Serializer, bucket_cache

CACHE_LOCATION = os.environ["CACHE_LOCATION"]
ROW_COUNTS = [int(rows) for rows in os.environ.get("ROWS", "1000000").split(",")]


def frame_to_parquet(frame: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    return buffer.getvalue()


def parquet_to_frame(data: bytes) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(data))


parquet = Serializer(extension="parquet", dumps=frame_to_parquet, loads=parquet_to_frame)


def make_frame(rows: int) -> pl.DataFrame:
    generator = np.random.default_rng(seed=rows)
    return pl.DataFrame(
        {
            "id": np.arange(rows, dtype="int64"),
            "a": generator.random(rows),
            "b": generator.random(rows),
            "c": generator.random(rows),
            "label": generator.integers(0, 1000, rows).astype("int32"),
        }
    ).with_columns(pl.format("document-{}", pl.col("id")).alias("name"))


@bucket_cache(CACHE_LOCATION, serializer=parquet)
def build_table(rows: int) -> pl.DataFrame:
    return make_frame(rows)


@bucket_cache(CACHE_LOCATION)
def summarise(frame: pl.DataFrame) -> dict:
    return {"rows": frame.height, "mean_a": float(frame["a"].mean())}


def timed(function, *args):
    started = time.time()
    value = function(*args)
    return value, round(time.time() - started, 2)


def peak_memory_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024**3 if sys.platform == "darwin" else 1024**2
    return round(peak / divisor, 2)


for rows in ROW_COUNTS:
    reference = make_frame(rows)
    in_memory_mb = round(reference.estimated_size() / 1e6)
    parquet_mb = round(len(frame_to_parquet(reference)) / 1e6)

    before = build_table.cache_info()
    first, first_seconds = timed(build_table, rows)
    second, second_seconds = timed(build_table, rows)
    after = build_table.cache_info()
    print(
        f"RESULT rows={rows} in_memory_mb={in_memory_mb} parquet_mb={parquet_mb} "
        f"first_call_s={first_seconds} second_call_s={second_seconds} "
        f"new_hits={after.hits - before.hits} new_misses={after.misses - before.misses} "
        f"equal={first.equals(reference) and second.equals(reference)}"
    )

    _, hash_seconds = timed(joblib.hash, reference)
    before = summarise.cache_info()
    _, first_seconds = timed(summarise, reference)
    _, second_seconds = timed(summarise, reference)
    changed = reference.with_columns(pl.col("a") + 1.0)
    _, changed_seconds = timed(summarise, changed)
    after = summarise.cache_info()
    print(
        f"ARGUMENT rows={rows} hash_only_s={hash_seconds} first_call_s={first_seconds} "
        f"second_call_s={second_seconds} changed_frame_call_s={changed_seconds} "
        f"new_hits={after.hits - before.hits} new_misses={after.misses - before.misses} "
        f"peak_memory_gb={peak_memory_gb()}"
    )
    del reference, first, second, changed
