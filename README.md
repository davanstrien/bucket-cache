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


@bucket_cache("hf://buckets/username/my-bucket/cache")
def embed(text: str) -> list[float]: ...  # something slow, such as a model call


embed("hello")  # runs the function and stores the result in the bucket
embed("hello")  # reads the stored result; so does a later session or Job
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

1. Takes three things: the function name, a version (by default a fingerprint
   of the function's code) and the call arguments.
2. Hashes them together and turns the hash into an object path:

   ```
   <location>/<function name>/<version>/<hash>.json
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
| Version | A fingerprint of the function's code, such as `code-cd5cdcd58e4f`. | Editing the function starts a new set of entries, so results from old code are not returned. Pass `version=` to pin it. |
| Arguments | All arguments after binding, so `f(3)`, `f(x=3)` and a default of `3` are the same call. | Different inputs are different entries. |

The arguments are hashed with [`joblib.hash`](https://joblib.readthedocs.io/en/latest/generated/joblib.hash.html),
the same function `joblib.Memory` uses. It accepts any value that can be
pickled: plain values, nested lists and dicts, dataclasses, NumPy arrays,
dataframes. A tuple and a list are different calls, and so are `{1: "a"}` and
`{"1": "a"}`. The order of a dict's keys, or of `**kwargs`, does not matter.

Two things to know about hashing by pickle:

- **Plain values hash the same everywhere.** Strings, numbers, lists and dicts
  gave identical hashes on Python 3.12 and 3.14, so a laptop and a Job share
  those entries.
- **Arrays and dataframes hash the same only in the same environment.** In a
  check on 2026-11-26, a NumPy array and a pandas dataframe hashed differently
  on Python 3.12 and 3.14, and pandas and polars dataframes hashed differently
  across library versions. A different hash is a miss, never a wrong result.
  To share such entries between a laptop and a Job, pin the versions or pass
  `key=`.

A value that cannot be pickled (a lock, an open file, a client with a live
connection) raises a `TypeError`. For those, or to ignore arguments that do not
affect the result, pass `key=`. The `key` function receives the arguments
exactly as the caller wrote them:

```python
@bucket_cache(location, key=lambda document, verbose=False: document.id)
def summarise(document, verbose=False): ...
```

### The version follows the function's code

With no `version=`, the version is a fingerprint of the function's own code.
Edit the function and every call computes again, under a new folder:

```
<location>/embed.embed/code-cd5cdcd58e4f/   # results from the old code
<location>/embed.embed/code-b483d187ed1f/   # results from the edited code
```

The fingerprint is taken from the parsed code, so these do **not** change it:
comments, blank lines, formatting, the docstring and the decorator line. A
laptop and a Job get the same fingerprint for the same function; this was
checked on Python 3.11 to 3.14.

The fingerprint covers the function's own body only. It does not see:

- a helper function that the function calls,
- a global, an environment variable or a file that the function reads,
- the model behind a name such as `"some-model"`.

For those, pass the value as an argument, or pin a version that names it:

```python
@bucket_cache(location, version=f"{MODEL_REVISION}-prompt-v3")
def label(text: str) -> dict: ...
```

**Pinning.** With `version=` set, the code is ignored and only a change to the
string starts a new set of entries. Use it when a recompute is expensive and
you want to decide yourself when an edit matters. Also change it when you
change the serialiser, which is not part of the key.

### When an entry stops being used

The library never deletes an entry, and it only writes on a miss. A stored
result is used for as long as the same key is asked for. Entries under an old
version stay in the bucket until you delete that folder:

```bash
hf buckets rm --recursive username/my-bucket/cache/embed.embed/code-cd5cdcd58e4f
```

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

### Dataframes

A dataframe works as a result with a Parquet `Serializer`, and as an argument
with no extra code. This example was run with polars; the result half was also
run against a real bucket.

```python
import io

import polars as pl
from bucket_cache import Serializer, bucket_cache


def to_parquet(frame: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    return buffer.getvalue()


parquet = Serializer(
    extension="parquet",
    dumps=to_parquet,
    loads=lambda data: pl.read_parquet(io.BytesIO(data)),
)


@bucket_cache(location, serializer=parquet)
def build_table(rows: int) -> pl.DataFrame: ...  # stored as one .parquet object


@bucket_cache(location)
def summarise(frame: pl.DataFrame) -> dict: ...  # keyed by the frame's contents
```

The stored object is an ordinary Parquet file, so other tools can read it from
the bucket. Hashing a dataframe argument reads all of it, which takes time for
a large frame; pass `key=` with a cheaper identifier (a dataset revision, a
file path and size) when you have one.

## Helpers on the decorated function

```python
embed.cache_info()  # CacheInfo(hits=9000, misses=1000), this process only
embed.is_cached("hello")  # True if a result is stored (downloads the entry)
embed.cache_path("hello")  # the object path for this call
embed.__wrapped__("hello")  # call the function without the cache
embed.flush()  # upload results held by flush_every now
embed.cache_version  # "code-cd5cdcd58e4f", or the string given as version=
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

## Uploading in batches

On a bucket, most of the cost of storing a result is fixed per upload call,
whatever the call carries. `flush_every` collects new results in memory and
uploads them together:

```python
@bucket_cache(location, flush_every=20)
def label(text: str) -> dict: ...
```

Results held in memory are uploaded when 20 have collected, when the process
exits normally (including after an unhandled exception), and when you call
`label.flush()`. Until then, the same process still gets them back as hits.
Results are also uploaded early once the held ones add up to `flush_bytes`
(256 MB by default), so large results cannot fill the memory first.

100 new results from a `cpu-basic` Job, one run each on 2026-11-26, with a
function that takes no time:

| `flush_every` | Seconds for 100 misses | Per miss |
|---|---|---|
| 1 (default) | 39.3 | about 390 ms |
| 20 | 8.4 | about 85 ms |
| 100 | 10.3 | about 100 ms |

With batching, what remains per miss is the request that finds the entry is
not there yet.

The trade-off is durability. A process that is killed (a Job that hits its
timeout, an out-of-memory kill) loses the results it was still holding, at most
`flush_every - 1` of them, and the next run computes those again. Keep the
default of 1 when each result is expensive, and raise it when results are
cheap and many.

## Calling from threads

Each call waits on one request to the bucket, so calls overlap well in a thread
pool. This is the way to make a large cached rerun fast:

```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=16) as pool:
    results = list(pool.map(label, texts))
label.flush()
```

500 small results from a `cpu-basic` Job, one run each on 2026-11-26, with a
function that takes no time:

| Run | Threads | Seconds | Per call |
|---|---|---|---|
| 500 misses, `flush_every=50` | 16 | 8.2 | about 16 ms |
| 200 misses, no batching | 16 | 9.5 | about 48 ms |
| 500 hits | 1 | 54.2 | about 108 ms |
| 500 hits | 16 | 2.5 | about 5 ms |
| 500 hits | 64 | 2.6 | about 5 ms |

What is and is not covered:

- **The cache's own state** (held results, counters) is guarded by a lock and
  has a unit test with 16 threads.
- **Reads and uploads** go through `huggingface_hub` from several threads at
  once. That ran without errors in the runs above, with every result present
  afterwards. `huggingface_hub` shares one HTTP client between threads by
  design, but it does not document a thread-safety guarantee for
  `HfFileSystem`, so this rests on those tests.
- **While a batch uploads**, other threads wait briefly before they can record
  a result. This costs time, not correctness.
- **The function you decorate** runs in several threads at once, so it must be
  safe for that. A model on one GPU usually wants batching inside the function,
  not parallel calls.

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

## A GPU example

[`examples/embed_on_gpu.py`](examples/embed_on_gpu.py) embeds rows of a text
dataset with a 0.6B embedding model, 256 rows per cached call. The model id and
revision are arguments, so a new model revision gets new entries. Each result
is a 1 MB `.npy` object. Three Jobs on the same location, run on 2026-11-26:

| Job | Flavor | Rows | Batches: hits / misses | Seconds in the loop | Model loaded |
|---|---|---|---|---|---|
| 1 | `t4-small` | 2,048 | 0 / 8 | 94.8 | yes |
| 2 | `t4-small` | 3,072 | 8 / 4 | 58.6 | yes |
| 3 | `cpu-basic` | 3,072 | 12 / 0 | 1.9 | no |

Job 2 used the GPU only for the 1,024 new rows. Job 3 needed no GPU: every
batch was already stored, so the model was never loaded. The loop time in Jobs
1 and 2 includes downloading and loading the model.

## Workloads checked

Single runs on 2026-11-26. The scripts are in [`benchmarks/`](benchmarks).

**Large dataframes** ([`dataframe_workload.py`](benchmarks/dataframe_workload.py),
polars, one `cpu-upgrade` Job). As a result, the frame is stored as one Parquet
object. As an argument, the frame is hashed on every call.

| Rows | In memory | Parquet object | Result: miss | Result: hit | Hashing as an argument |
|---|---|---|---|---|---|
| 1 million | 51 MB | 25 MB | 1.8 s | 0.4 s | 0.35 s |
| 10 million | 519 MB | 253 MB | 4.1 s | 2.2 s | 2.7 s |

The frame read back on a hit was equal to the original in both cases, and a
frame with one column changed was a miss. Peak memory of the whole script at
10 million rows was 3.8 GB, about seven times the frame: the script holds a
reference copy, and a miss holds the frame, its Parquet bytes and the frame
read back from them at the same time.

**A GPU run that is killed and run again**
([`gpu_crash_resume.py`](benchmarks/gpu_crash_resume.py), `t4-small`, 8,192
rows in 32 batches). The first Job kills itself with `SIGKILL` after 10
computed batches, as an out-of-memory kill would; it ended with exit code 137.
The second Job runs to the end.

| `flush_every` | Computed before the kill | Second Job: hits | Second Job: misses |
|---|---|---|---|
| 1 (default) | 10 | 10 | 22 |
| 8 | 10 | 8 | 24 |

With the default, every batch finished before the kill was kept. With
`flush_every=8`, the two batches still held in memory were lost and computed
again, which is the documented trade-off.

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

Included: the decorator, argument hashing from joblib, JSON / bytes / pickle /
custom serialisers, a version that follows the function's code or is pinned
with `version=`, a `key=` function, batched uploads with `flush_every`.

Left out, on purpose, until there is a real use for them:

- **Helpers on methods.** A decorated method works, with `self` hashed by its
  attributes, but `cache_path` and `is_cached` do not bind `self`.
- **A maximum cache size.** `functools.lru_cache(maxsize=...)` drops the least
  recently used entry when it is full. Here nothing is dropped: a bucket has no
  cheap "last read" record, so tracking use would add a write to every hit.
  Old entries are removed by deleting a version folder.
- **An in-process memory layer.** Each call goes to the bucket.
- **Batching of small entries into one object.** `flush_every` batches the
  upload; each result is still its own object.
- **Async functions.**
- **A guard against two sessions computing the same key.**

`location` goes through [fsspec](https://filesystem-spec.readthedocs.io/), so
other URLs resolve, but only `hf://buckets/...` has been tested against a real
store. The unit tests use fsspec's in-memory filesystem.

## Known limits

- **Stale results** when something the function depends on changes and the
  function's own code does not: a helper it calls, a global, an environment
  variable, a file, a model revision. See
  [The version follows the function's code](#the-version-follows-the-functions-code).
- **A full recompute after any real edit** to the function, unless `version=`
  is pinned.
- **Shared entries** between functions that end up with the same name and
  location (see [Function names](#function-names)).
- **Duplicate work** when two sessions make the same call at the same time.
- **A lost result** when the function succeeds and the write fails, for example
  with a read-only token. The error is raised and the next run computes again.
- **An unreadable entry** (edited by hand, or written by a different
  serialiser under the same version) raises on every call until it is deleted.
- **Arguments whose pickle changes between runs**, such as an object that
  holds a timestamp or a random id, never hit. Arguments that pickle the same
  although they differ in a way that matters, such as two `object()` instances,
  share an entry. Use `key=` for both.

## Related work

- [`cachier`](https://github.com/python-cachier/cachier): persistent function
  caching with pickle, MongoDB, SQL, Redis and S3 backends.
- [`joblib.Memory`](https://joblib.readthedocs.io/en/latest/memory.html):
  on-disk memoisation with pluggable store backends. bucket-cache uses joblib's
  argument hashing. A spike of `joblib.Memory` itself with a bucket store
  backend was a poor fit: it writes two or three objects per call, and it names
  a script's folder after the script's absolute path, so two machines do not
  share entries.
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

## Licence

[MIT](LICENSE)
