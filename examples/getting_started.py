# /// script
# requires-python = ">=3.11"
# dependencies = ["bucket-cache @ git+https://github.com/davanstrien/bucket-cache"]
# ///
"""The script from docs/getting-started.md."""

import os
import time

from bucket_cache import bucket_cache

SENTENCES = [
    "The quick brown fox jumps over the lazy dog",
    "A bucket is the cache",
    "Each result is stored once",
    "A later run reads it back",
]


@bucket_cache(os.environ["CACHE_LOCATION"], version="1")
def count_words(sentence: str) -> dict:
    time.sleep(2)  # stand-in for a model call or another slow step
    return {"sentence": sentence, "words": len(sentence.split())}


started = time.time()
for sentence in SENTENCES:
    print(count_words(sentence))

print(count_words.cache_info())
print(f"{time.time() - started:.1f} seconds")
