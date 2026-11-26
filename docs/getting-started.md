# Getting started

This takes about ten minutes. You will cache a slow function in a bucket, run
it from your laptop, see the stored results, and then reuse them from a
Hugging Face Job.

You need [uv](https://docs.astral.sh/uv/) and the `hf` CLI, logged in with a
token that can write to your buckets (`hf auth login`).

> [!NOTE]
> bucket-cache is a proof of concept. Read the
> [known limits](../README.md#known-limits) before you depend on it.

## 1. Create a bucket

```bash
hf buckets create bucket-cache-demo --private
```

Then tell the script where to keep its entries. Replace `<username>` with your
Hugging Face username:

```bash
export CACHE_LOCATION=hf://buckets/<username>/bucket-cache-demo/tutorial
```

## 2. Write a slow function

Save this as `getting_started.py`. It is also in
[`examples/getting_started.py`](../examples/getting_started.py).

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["bucket-cache @ git+https://github.com/davanstrien/bucket-cache"]
# ///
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
```

The only cache-specific line is the decorator. `count_words` is called the
same way as before.

## 3. Run it twice

```bash
uv run getting_started.py
```

```
{'sentence': 'The quick brown fox jumps over the lazy dog', 'words': 9}
{'sentence': 'A bucket is the cache', 'words': 5}
{'sentence': 'Each result is stored once', 'words': 5}
{'sentence': 'A later run reads it back', 'words': 6}
CacheInfo(hits=0, misses=4)
15.4 seconds
```

Every call was a miss: the function ran, and each result was uploaded. Run the
same command again:

```
CacheInfo(hits=4, misses=0)
1.2 seconds
```

The second run is a new process with nothing in memory. It found all four
results in the bucket, so `count_words` did not run and the two-second sleeps
did not happen.

(Times are from one run on home wifi. Uploads are slower from a laptop than
from a Job.)

## 4. Look at what was stored

```bash
hf buckets list -R <username>/bucket-cache-demo
```

```
71  2026-11-26 15:34:28  tutorial/getting_started.count_words/1/12dee051…93b5.json
49  2026-11-26 15:34:32  tutorial/getting_started.count_words/1/e8576a89…b004.json
54  2026-11-26 15:34:35  tutorial/getting_started.count_words/1/fdca35a6…7eea.json
53  2026-11-26 15:34:39  tutorial/getting_started.count_words/1/a836a401…b1ce.json
```

One object per call. The path has four parts:

| Part | Here | Comes from |
|---|---|---|
| Location | `tutorial/` | `CACHE_LOCATION` |
| Function name | `getting_started.count_words` | the script's file name and the function's name |
| Version | `1` | `version="1"` in the decorator |
| File name | `12dee051….json` | a hash of the function name, the version and the arguments |

A later run that calls `count_words` with the same sentence builds the same
path, and that is how it finds the result. Each file is plain JSON, so you can
read one:

```bash
hf buckets cp hf://buckets/<username>/bucket-cache-demo/tutorial/getting_started.count_words/1/<file>.json -
```

## 5. Add an input

Add a fifth sentence to `SENTENCES`, for example `"Only new work runs"`, and
run the script again. You get `CacheInfo(hits=4, misses=1)`: the four earlier
results are read, and only the new sentence is computed.

This is the pattern that makes a failed or interrupted run cheap to restart.
The run picks up at the first item that has no stored result.

## 6. Change the function

Suppose you change what `count_words` returns. The stored results were made by
the old code, and the cache cannot see that the code changed. `version` is how
you tell it. Change the decorator to:

```python
@bucket_cache(os.environ["CACHE_LOCATION"], version="2")
```

Run the script again:

```
CacheInfo(hits=0, misses=4)
15.1 seconds
```

Everything was computed again, and the bucket now has a second folder:

```
tutorial/getting_started.count_words/1/
tutorial/getting_started.count_words/2/
```

Results for version `1` are still there and are no longer read. Delete them
when you are sure you do not need them:

```bash
hf buckets rm --recursive <username>/bucket-cache-demo/tutorial/getting_started.count_words/1
```

Set the script back to `version="1"` before step 8, so the Job finds the
results stored under that version.

## 7. Know what the cache can see

The cache decides between a hit and a miss from the call's **arguments** and
nothing else. That gives two different outcomes for a setting such as a
threshold or a model name, depending on how the function gets it.

**Passed as an argument: safe.** The value is part of the key, so a new value
is a new entry.

```python
@bucket_cache(location)
def score(text: str, threshold: float) -> dict: ...


score("hello", threshold=1)  # runs, stored
score("hello", threshold=2)  # different arguments: runs, stored separately
score("hello", threshold=1)  # hit
```

**Read from a global: stale.** The call looks the same before and after the
change, so the old result comes back.

```python
THRESHOLD = 1  # later edited to 2


@bucket_cache(location)
def score(text: str) -> dict:
    return {"passed": len(text) > THRESHOLD}


score("hello")  # after the edit, still returns the result computed with THRESHOLD = 1
```

The same applies to anything else the function reads without receiving it: the
function's own code, a model loaded at the top of the script, an environment
variable, a file on disk, the current date.

There are two fixes. Pass the value as an argument, which is the better one
when you want results for several values kept side by side. Or put it in the
version, so that changing it starts a fresh set of entries:

```python
@bucket_cache(location, version=f"threshold={THRESHOLD}")
def score(text: str) -> dict: ...
```

## 8. Reuse the results from a Job

Run the same script on Hugging Face Jobs, with the same location:

```bash
hf jobs uv run --secrets HF_TOKEN -e CACHE_LOCATION=$CACHE_LOCATION getting_started.py
```

```
CacheInfo(hits=4, misses=0)
0.5 seconds
```

The Job is a different machine, and it still found the results your laptop
stored. The function name comes from the script's file name, so it is the same
in both places.

`--secrets HF_TOKEN` reads the token from your environment. If you are logged
in with `hf auth login` and have no `HF_TOKEN` variable, set one first:
`export HF_TOKEN=$(hf auth token)`.

## 9. Clean up

```bash
hf buckets delete <username>/bucket-cache-demo
```

## Where to go next

- **Arguments that are objects, arrays or dataframes** are hashed by their
  contents. Pass `key=` when an argument cannot be pickled, or to say which
  arguments identify a call. See
  [What goes into the key](../README.md#what-goes-into-the-key).
- **Results that are not JSON** (bytes, dataframes, arbitrary objects): see
  [Return values](../README.md#return-values) and
  [Dataframes](../README.md#dataframes).
- **Functions made inside other functions**, and scripts that share a file
  name: see [Function names](../README.md#function-names).
- **What happens when two Jobs run at once**: see
  [Two sessions calling at the same time](../README.md#two-sessions-calling-at-the-same-time).
