# /// script
# requires-python = ">=3.11"
# dependencies = ["bucket-cache @ git+https://github.com/davanstrien/bucket-cache"]
# ///
"""Run the same slow work twice, in two sessions or two Jobs.

The first run computes every item. A later run with the same CACHE_LOCATION
reads the stored results, and computes only items it has not seen.

    export CACHE_LOCATION=hf://buckets/<username>/<bucket>/bucket-cache-demo
    hf jobs uv run --secrets HF_TOKEN -e CACHE_LOCATION=$CACHE_LOCATION -e ITEMS=20 \
        examples/resume_across_jobs.py
    hf jobs uv run --secrets HF_TOKEN -e CACHE_LOCATION=$CACHE_LOCATION -e ITEMS=30 \
        examples/resume_across_jobs.py
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

from bucket_cache import bucket_cache

CACHE_LOCATION = os.environ["CACHE_LOCATION"]
ITEMS = int(os.environ.get("ITEMS", "20"))
SECONDS_PER_ITEM = float(os.environ.get("SECONDS_PER_ITEM", "1"))
FLUSH_EVERY = int(os.environ.get("FLUSH_EVERY", "1"))
THREADS = int(os.environ.get("THREADS", "1"))


@bucket_cache(CACHE_LOCATION, flush_every=FLUSH_EVERY)
def expensive(item: int) -> dict:
    """Stand-in for a model call, an OCR page or an embedding batch."""
    time.sleep(SECONDS_PER_ITEM)
    return {"item": item, "square": item * item}


started = time.time()
with ThreadPoolExecutor(max_workers=THREADS) as pool:
    results = list(pool.map(expensive, range(ITEMS)))
expensive.flush()
elapsed = time.time() - started

assert [result["square"] for result in results] == [item * item for item in range(ITEMS)]
info = expensive.cache_info()
print(
    f"items={ITEMS} threads={THREADS} hits={info.hits} misses={info.misses} seconds={elapsed:.1f}"
)
