# bucket-cache

> [!WARNING]
> **Proof of concept.** This is an experiment to see whether the idea is useful.
> The API can change or the project can stop. It has unit tests and a small
> real-bucket test, and has had no production use. See
> [Known limits](#known-limits) before relying on a result.

`functools.cache`, but the results live in a [Hugging Face Bucket](https://huggingface.co/docs/hub/storage-buckets),
so they outlast the process. A function decorated with `@bucket_cache` runs once
per distinct call. A later session, a rerun of a failed Job, or a different
machine gets the stored result.

```python
from bucket_cache import bucket_cache


@bucket_cache("hf://buckets/username/my-bucket/cache", version="1")
def ocr_page(
    image_url: str, model: str
) -> dict: ...  # slow: a model call, an API request, a long computation


ocr_page("https://example.org/page-1.jpg", model="some-ocr-model")  # runs, stores the result
ocr_page("https://example.org/page-1.jpg", model="some-ocr-model")  # reads the stored result
```

New here? The [getting started tutorial](docs/getting-started.md) walks through a
first cached function, from a laptop run to a Job, in about ten minutes.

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

3. Requests that one object directly. It does not list the folder.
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
| Function name | `module.qualname`. For a script run directly, the script's file name replaces `__main__`. | A script named `embed.py` gets the same name on a laptop and in a Job. See [Function names](#function-names) for when to set `name=`. |
| `version` | `"0"` | The switch you control. Change it when the function's code, model revision, prompt template or anything else that affects the result changes. |
| Arguments | All arguments after binding, so `f(3)`, `f(x=3)` and a default of `3` are the same call. | Different inputs are different entries. |

Arguments must be strings, numbers, booleans, `None`, lists, tuples, or dicts
with string keys, nested to any depth. They are compared as JSON, so a tuple
and a list with the same items are the same call, and the order of a dict's
keys (or of `**kwargs`) does not matter. Any other type raises a `TypeError`.
For those, or to ignore arguments that do not affect the result, pass `key=`.
The `key` function receives the arguments exactly as the caller wrote them:

```python
@bucket_cache(location, key=lambda document, verbose=False: document.id)
def summarise(document, verbose=False): ...
```

### When an entry stops being used

The library never deletes an entry, and it only writes on a miss. A stored
result is used for as long as the same key is asked for. To stop using old results, change
`version`: the path changes, so old entries are ignored. They stay in the
bucket until you delete the old version's folder:

```bash
hf buckets rm --recursive username/my-bucket/cache/embed.embed_batch/1
```

**The function's source code is not part of the key.** If you edit the function
and keep the same `version`, earlier results are still returned. This is the
main way to get stale results from this pattern. The serialiser is not part of
the key either: change `version` when you change how results are stored.

### Function names

The function name decides which folder a function's entries live in, so two
functions with the same name and the same `location` share entries. The default
name is right for a function at the top level of a module or script. Set
`name=` yourself in these cases:

- **A function defined inside another function.** Every function made by one
  factory has the same qualified name, so the decorator raises a `ValueError`
  until you pass `name=` (for example `name=f"embed-{model}"`).
- **Two scripts with the same file name** that use the same `location`, such as
  two projects that each have a `main.py` with a `process` function.
- **A script whose file name or module path changes between runs.** Running the
  same file once directly and once as an imported module gives two names. So
  does `uv run https://.../script.py`, which saves the script under a random
  name each time.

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
| `"json"` (default) | `.json` | dicts with string keys, lists, strings, numbers. A tuple comes back as a list, and a non-string dict key comes back as a string. |
| `"bytes"` | `.bin` | A function that already returns `bytes`. |
| `"pickle"` | `.pkl` | Arbitrary Python objects. Reading a pickle runs code from the bucket, so only use it with a bucket that only you can write to. |
| a `Serializer` | your extension | Anything else, for example Arrow or safetensors. |

The first call returns the value after a round trip through the serialiser, so
the run that computes a result and a later run that reads it get equal values.

```python
from bucket_cache import Serializer, bucket_cache

text = Serializer(extension="txt", dumps=str.encode, loads=bytes.decode)


@bucket_cache(location, serializer=text)
def transcribe(audio_url: str) -> str: ...
```

## Helpers on the decorated function

```python
ocr_page.cache_info()  # CacheInfo(hits=9000, misses=1000), this process only
ocr_page.is_cached(url, model=m)  # True if a result is stored (downloads the entry)
ocr_page.cache_path(url, model=m)  # the object path for this call
ocr_page.__wrapped__(url, model=m)  # call the function without the cache
```

## Cost of a call

A hit is one download of the entry. A miss is one request that returns "not
found", then the function, then an upload. The first call in a process also
checks that the bucket exists; if it does not, the call raises before the
function runs. From a `cpu-basic` Job with small JSON results that was
about 70 ms per hit and 320 ms per miss; see [Measurements](#measurements).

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

Single runs of the example on 2026-11-26, on `cpu-basic` Jobs, with 24-byte
JSON results.

**Three Jobs in sequence**, the same location, `SECONDS_PER_ITEM=0` so the time
is cache overhead only:

| Job | Items | Hits | Misses | Seconds | Per call |
|---|---|---|---|---|---|
| 1, empty cache | 20 | 0 | 20 | 6.4 | about 320 ms per miss |
| 2, 10 new items | 30 | 20 | 10 | 4.9 | mixed |
| 3, all cached | 30 | 30 | 0 | 2.1 | about 70 ms per hit |

**Two Jobs at the same time**, 70 items at one second each, 30 already cached.
Job B started 15 seconds after Job A and walked the items in the same order:

| Job | Hits | Misses | Seconds |
|---|---|---|---|
| A | 30 | 40 | 59.7 |
| B | 43 | 27 | 41.4 |

Job B read 13 entries that Job A wrote while B was running. It then caught up
with A, and from that point both Jobs computed the same 27 items. This is the
duplicate work described above, in its worst case: two Jobs that process the
same items in the same order. Jobs that split their inputs do not meet it.

Two sessions on a laptop sharing a location were also checked (6 misses, then
6 hits and 3 misses). Laptop calls were slower: about 0.6 s per hit and 2.4 s
per miss on home wifi, measured before the read path changed.

These are single runs with tiny values. They show the order of magnitude, and
say nothing about large results or many parallel writers.

## Scope of this proof of concept

Included: the decorator, JSON / bytes / pickle / custom serialisers, an
explicit `version`, a `key=` function.

Left out, on purpose, until there is a real use for them:

- **Methods.** A method needs `key=` to say how `self` identifies the call, and
  the helper functions do not bind `self`.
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

## Known limits

- **Stale results after a code change** if `version` is not changed. The same
  goes for anything the function reads without receiving it as an argument: a
  global, an environment variable, a file. See
  [Know what the cache can see](docs/getting-started.md#7-know-what-the-cache-can-see).
- **Shared entries** between functions that end up with the same name and
  location (see [Function names](#function-names)).
- **Duplicate work** when two sessions make the same call at the same time.
- **A lost result** when the function succeeds and the write fails, for example
  with a read-only token. The error is raised and the next run computes again.
- **An unreadable entry** (edited by hand, or written by a different
  serialiser under the same version) raises on every call until it is deleted.
- **Threads** have had no testing.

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

The unit tests use fsspec's in-memory filesystem. A second set runs against a
real bucket when a location is given:

```bash
BUCKET_CACHE_TEST_LOCATION=hf://buckets/<username>/<bucket>/bucket-cache-tests uv run pytest
```

Those cover behaviour the in-memory filesystem cannot show: an entry written or
deleted by another process while this one is running, and a missing bucket.
