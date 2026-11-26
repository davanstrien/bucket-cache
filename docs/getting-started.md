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


@bucket_cache(os.environ["CACHE_LOCATION"])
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
15.6 seconds
```

Every call was a miss: the function ran, and each result was uploaded. Run the
same command again:

```
CacheInfo(hits=4, misses=0)
1.4 seconds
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
71  2026-11-26 15:39:49  tutorial/getting_started.count_words/code-cd5cdcd58e4f/d88ba7ce…4770.json
49  2026-11-26 15:39:54  tutorial/getting_started.count_words/code-cd5cdcd58e4f/69fac94a…17eb.json
54  2026-11-26 15:39:57  tutorial/getting_started.count_words/code-cd5cdcd58e4f/a3dc7c82…9af5.json
53  2026-11-26 15:40:01  tutorial/getting_started.count_words/code-cd5cdcd58e4f/0b62718d…fd32.json
```

One object per call. The path has four parts:

| Part | Here | Comes from |
|---|---|---|
| Location | `tutorial/` | `CACHE_LOCATION` |
| Function name | `getting_started.count_words` | the script's file name and the function's name |
| Version | `code-cd5cdcd58e4f` | a fingerprint of the function's code |
| File name | `d88ba7ce….json` | a hash of the function name, the version and the arguments |

A later run that calls `count_words` with the same sentence builds the same
path, and that is how it finds the result. Each file is plain JSON, so you can
read one:

```bash
hf buckets cp hf://buckets/<username>/bucket-cache-demo/tutorial/getting_started.count_words/<version>/<file>.json -
```

## 5. Add an input

Add a fifth sentence to `SENTENCES`, for example `"Only new work runs"`, and
run the script again. You get `CacheInfo(hits=4, misses=1)`: the four earlier
results are read, and only the new sentence is computed.

This is the pattern that makes a failed or interrupted run cheap to restart.
The run picks up at the first item that has no stored result.

## 6. Change the function

Change what `count_words` returns, so that it also counts characters:

```python
    return {"sentence": sentence, "words": len(sentence.split()), "characters": len(sentence)}
```

Run the script again:

```
{'sentence': 'A later run reads it back', 'words': 6, 'characters': 25}
CacheInfo(hits=0, misses=4)
18.6 seconds
```

Everything was computed again. The stored results came from the old code, and
the cache noticed that the code changed: the version in the path is a
fingerprint of the function's code. The bucket now has two folders:

```
tutorial/getting_started.count_words/code-cd5cdcd58e4f/   # old code
tutorial/getting_started.count_words/code-b483d187ed1f/   # edited code
```

Now add a comment inside the function, or reformat it, and run once more:

```
CacheInfo(hits=4, misses=0)
2.9 seconds
```

Comments, formatting and the docstring are not part of the fingerprint, so
they do not cost you a recompute.

The old results are still in the bucket and are no longer read. Delete them
when you are sure you do not need them:

```bash
hf buckets rm --recursive <username>/bucket-cache-demo/tutorial/getting_started.count_words/code-cd5cdcd58e4f
```

**Pinning the version.** When a recompute is expensive, you may want to decide
yourself when an edit matters. Pass `version=` and the code is ignored:

```python
@bucket_cache(os.environ["CACHE_LOCATION"], version="1")
```

Results are then reused until you change the string.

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

The same applies to anything else the function reads without receiving it: a
helper function it calls, a model loaded at the top of the script, an
environment variable, a file on disk, the current date. The code fingerprint
from step 6 covers the function's own body and nothing outside it.

There are two fixes. Pass the value as an argument, which is the better one
when you want results for several values kept side by side. Or put it in a
pinned version, so that changing it starts a fresh set of entries:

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
0.2 seconds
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
- **Many cheap results**: upload them in batches with `flush_every`. See
  [Uploading in batches](../README.md#uploading-in-batches).
- **What happens when two Jobs run at once**: see
  [Two sessions calling at the same time](../README.md#two-sessions-calling-at-the-same-time).
