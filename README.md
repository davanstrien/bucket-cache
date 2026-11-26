# bucket-cache

> [!WARNING]
> **Proof of concept.** This is an experiment to see whether the idea is useful.
> The API can change or the project can stop. It has unit tests and a small
> real-bucket test, and has had no production use.

`functools.cache`, but the results live in a [Hugging Face Bucket](https://huggingface.co/docs/hub/storage-buckets),
so they outlast the process. A function decorated with `@bucket_cache` runs once
per distinct call. A later session, a rerun of a failed Job, or a different
machine gets the stored result.

```python
from bucket_cache import bucket_cache

@bucket_cache("hf://buckets/username/my-bucket/cache", version="1")
def ocr_page(image_url: str, model: str) -> dict:
    ...  # slow: a model call, an API request, a long computation

ocr_page("https://example.org/page-1.jpg", model="some-ocr-model")  # runs, stores the result
ocr_page("https://example.org/page-1.jpg", model="some-ocr-model")  # reads the stored result
```

## Install

```bash
uv add "bucket-cache @ git+https://github.com/davanstrien/bucket-cache"
```

Authentication is the usual Hugging Face token (`hf auth login` or `HF_TOKEN`).
The bucket must exist: `hf buckets create my-bucket`.

## How caching works between sessions

There is no index, database or lock file. The bucket is the cache, and each
entry is one object.

**On every call** the decorator:

1. Builds a key document from three things: the function name, the `version`
   string and the call arguments.
2. Hashes that document with SHA-256 and turns it into an object path:

   ```
   <location>/<function name>/<version>/<sha256>.json
   ```

3. Tries to read that object.
   - **Found (hit):** it deserialises the object and returns it. The function
     body does not run.
   - **Not found (miss):** it runs the function, writes the result to that
     path, and returns it.

Nothing about this depends on the process that wrote the entry. Any session
that builds the same key computes the same path, so it finds the same object.
That covers:

- **A second run of the same script**, today or next month.
- **A Job that timed out or crashed and is started again.** Items finished
  before the failure are hits; the Job continues from where it stopped.
- **Several Jobs at once** that share some inputs.
- **A laptop and a Job.** Test on 50 items locally and the Job skips those 50.

### What goes into the key

| Part | Default | Why it matters |
|---|---|---|
| Function name | `module.qualname`. For a script run directly, the script's file name replaces `__main__`. | Two functions never share entries. A script named `embed.py` gets the same name on a laptop and in a Job. |
| `version` | `"0"` | The switch you control. Change it when the function's code, model revision, prompt template or anything else that affects the result changes. |
| Arguments | All arguments after binding, so `f(3)`, `f(x=3)` and a default of `3` are the same call. | Different inputs are different entries. |

Arguments must be JSON-serialisable (strings, numbers, booleans, `None`, lists,
dicts). For anything else, or to ignore arguments that do not affect the
result, pass `key=`:

```python
@bucket_cache(location, key=lambda document, verbose=False: document.id)
def summarise(document, verbose=False): ...
```

### When an entry stops being used

Entries are never changed or removed by the library. A stored result is used
for as long as the same key is asked for. To stop using old results, change
`version`: the path changes, so old entries are ignored. They stay in the
bucket until you delete the old version's folder:

```bash
hf buckets rm --recursive username/my-bucket/cache/embed.embed_batch/1
```

**The function's source code is not part of the key.** If you edit the function
and keep the same `version`, earlier results are still returned. This is the
main way to get stale results from this pattern.

### Two sessions calling at the same time

Each session only writes entries for its own calls, and each entry is its own
object, so two sessions with different inputs cannot overwrite each other's
results.

If two sessions make the *same* call before either has stored a result, both
run the function and both write the object. The second write replaces the
first. For a deterministic function the two objects are identical. There is no
"someone is already computing this" marker.

## Return values

| `serializer=` | Stored as | Use for |
|---|---|---|
| `"json"` (default) | `.json` | dicts, lists, strings, numbers. A tuple comes back as a list. |
| `"bytes"` | `.bin` | A function that already returns `bytes`. |
| `"pickle"` | `.pkl` | Arbitrary Python objects. Reading a pickle runs code from the bucket, so only use it with a bucket that only you can write to. |
| a `Serializer` | your extension | Anything else, for example Arrow or safetensors. |

```python
from bucket_cache import Serializer, bucket_cache

text = Serializer(extension="txt", dumps=str.encode, loads=bytes.decode)

@bucket_cache(location, serializer=text)
def transcribe(audio_url: str) -> str: ...
```

## Helpers on the decorated function

```python
ocr_page.cache_info()             # CacheInfo(hits=9000, misses=1000), this process only
ocr_page.is_cached(url, model=m)  # True if a result is stored
ocr_page.cache_path(url, model=m) # the object path for this call
ocr_page.__wrapped__(url, model=m)  # call the function without the cache
```

## Cost of a call

Every call makes one request to the bucket: a read on a hit, and a failed read
plus a write on a miss. Measured from a `cpu-basic` Job on 2026-11-26 with small
JSON results: see [Measurements](#measurements).

This suits functions that take seconds or longer. For work that takes
milliseconds per item, cache a function that processes a batch or a shard, not
one item.

## Try it across two Jobs

[`examples/resume_across_jobs.py`](examples/resume_across_jobs.py) sleeps one
second per item. Run it twice with the same location:

```bash
export CACHE_LOCATION=hf://buckets/<username>/<bucket>/bucket-cache-demo

hf jobs uv run --secrets HF_TOKEN -e CACHE_LOCATION=$CACHE_LOCATION -e ITEMS=20 \
    examples/resume_across_jobs.py
# items=20 hits=0 misses=20

hf jobs uv run --secrets HF_TOKEN -e CACHE_LOCATION=$CACHE_LOCATION -e ITEMS=30 \
    examples/resume_across_jobs.py
# items=30 hits=20 misses=10
```

Set `HF_HUB_DISABLE_PROGRESS_BARS=1` to keep upload progress bars out of the
logs.

## Measurements

To be filled from the Jobs run of the example.

## Scope of this proof of concept

Included: the decorator, JSON / bytes / pickle / custom serialisers, an
explicit `version`, a `key=` function.

Left out, on purpose, until there is a real use for them:

- **Size or age limits.** There is no LRU and no expiry. A bucket has no cheap
  "last read" record, so eviction would add a write to every hit.
- **An in-process memory layer.** Each call goes to the bucket.
- **Batching of small entries** into one object.
- **Async functions.**
- **A guard against two sessions computing the same key.**
- **Function source in the key.**

`location` goes through [fsspec](https://filesystem-spec.readthedocs.io/), so
other URLs resolve, but only `hf://buckets/...` has been tested against a real
store. The unit tests use fsspec's in-memory filesystem.

## Related work

- [`cachier`](https://github.com/python-cachier/cachier): persistent function
  caching with pickle, MongoDB, SQL, Redis and S3 backends.
- [`joblib.Memory`](https://joblib.readthedocs.io/en/latest/memory.html):
  on-disk memoisation with pluggable store backends.
- [`perscache`](https://github.com/leshchenko1979/perscache): persistent
  memoisation with pluggable serialisers and a Google Cloud Storage backend.
- [`diskcache`](https://github.com/grantjenks/python-diskcache): a SQLite-backed
  cache for a local disk.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```
