"""A function-result cache that stores each result as one object in a bucket.

The cache key is a hash of the function name, a version string and the call
arguments, computed with ``joblib.hash``. Each result is written once, to a path derived from that key, so a
later process, session or Job that makes the same call reads the stored result
and does not run the function.
"""

from __future__ import annotations

import ast
import atexit
import functools
import hashlib
import inspect
import json
import logging
import pickle
import sys
import textwrap
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import fsspec
import joblib
from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.errors import EntryNotFoundError

logger = logging.getLogger("bucket_cache")


@dataclass(frozen=True)
class Serializer:
    """How a result is turned into the bytes of one stored object, and back."""

    extension: str
    dumps: Callable[[Any], bytes]
    loads: Callable[[bytes], Any]


def _json_dumps(value: Any) -> bytes:
    return json.dumps(value).encode("utf-8")


def _json_loads(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


def _bytes_dumps(value: Any) -> bytes:
    if not isinstance(value, bytes):
        raise TypeError(
            f"serializer='bytes' needs the function to return bytes, got {type(value).__name__}"
        )
    return value


def _bytes_loads(data: bytes) -> bytes:
    return data


SERIALIZERS: dict[str, Serializer] = {
    "json": Serializer(extension="json", dumps=_json_dumps, loads=_json_loads),
    "bytes": Serializer(extension="bin", dumps=_bytes_dumps, loads=_bytes_loads),
    "pickle": Serializer(extension="pkl", dumps=pickle.dumps, loads=pickle.loads),
}


class CacheInfo(NamedTuple):
    """Counts for one decorated function in the current process."""

    hits: int
    misses: int


class _DiscardingWriter:
    """A file-like object that throws away what is written to it."""

    def write(self, data: bytes) -> int:
        return len(data)


def _check_picklable(value: Any) -> None:
    """Raise if ``value`` cannot be pickled.

    ``joblib.hash`` pickles a value to hash it. For a value that cannot be
    pickled and sits inside a dict (a lock, a generator, an open file),
    joblib 1.6.0 returns a hash instead of raising, and it is the same hash
    for every such value, so two different calls would share one entry. The
    call arguments are always passed as a dict, so they are checked here first.
    """
    pickle.Pickler(_DiscardingWriter(), protocol=pickle.HIGHEST_PROTOCOL).dump(value)


def default_function_name(function: Callable) -> str:
    """Return the name used for a function's folder in the cache.

    The name is ``module.qualname``. For a function defined in a script that is
    run directly, the module is ``__main__``, so the script's file name is used
    in its place. A laptop run and a Job run of the same script then share
    entries.

    A function defined inside another function is refused. Every function made
    by one factory has the same qualified name, so two of them with different
    captured settings would share entries.
    """
    if "<locals>" in function.__qualname__:
        raise ValueError(
            f"{function.__qualname__} is defined inside another function, so its "
            "default cache name would be shared by every function made the same way. "
            "Pass name=... to the decorator."
        )
    module_name = function.__module__
    if module_name == "__main__":
        main_file = getattr(sys.modules["__main__"], "__file__", None)
        if main_file is not None:
            module_name = Path(main_file).stem
    return f"{module_name}.{function.__qualname__}"


def code_version(function: Callable) -> str:
    """Return a version string that changes when the function's code changes.

    The function's source is parsed and written back out in a normal form, so
    comments, blank lines and formatting do not change the result. The
    decorators and the docstring are left out. Only the function's own body is
    covered: a change to a helper it calls or a global it reads is not seen.

    The normal form comes from ``ast.unparse``. Its output was identical on
    Python 3.11 to 3.14 for a test function, which is what lets a laptop and a
    Job agree on the version.
    """
    try:
        source = textwrap.dedent(inspect.getsource(function))
        function_node = ast.parse(source).body[0]
    except (OSError, TypeError, SyntaxError) as error:
        raise ValueError(
            f"cannot read the source code of {function.__qualname__} ({error}). "
            "Pass version=... to the decorator."
        ) from error
    if not isinstance(function_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError(  # noqa: TRY004 - the same error as an unreadable source
            f"{function.__qualname__} is not written as a def statement, so its code "
            "cannot be used as its version. Pass version=... to the decorator."
        )

    function_node.decorator_list = []
    first_statement = function_node.body[0]
    is_docstring = (
        isinstance(first_statement, ast.Expr)
        and isinstance(first_statement.value, ast.Constant)
        and isinstance(first_statement.value.value, str)
    )
    if is_docstring and len(function_node.body) > 1:
        function_node.body = function_node.body[1:]

    normal_form = ast.unparse(function_node)
    return "code-" + hashlib.sha1(normal_form.encode("utf-8")).hexdigest()[:12]


def bucket_cache(
    location: str,
    *,
    version: str | None = None,
    serializer: str | Serializer = "json",
    name: str | None = None,
    key: Callable[..., Any] | None = None,
    flush_every: int = 1,
    flush_bytes: int = 256 * 1024 * 1024,
) -> Callable[[Callable], Callable]:
    """Cache a function's results as objects under ``location``.

    Args:
        location: Where entries are stored, for example
            ``"hf://buckets/username/my-bucket/cache"``. Any fsspec URL is
            accepted; Hugging Face Buckets are the tested target.
        version: Part of the cache key. When it is left out, the version is
            :func:`code_version` of the function, so editing the function's
            code starts a new set of entries. Pass a string to pin it: the
            code is then ignored and only a change to the string starts a new
            set.
        serializer: ``"json"`` (default), ``"bytes"``, ``"pickle"``, or a
            :class:`Serializer`. Reading a pickle entry runs code from the
            bucket, so use ``"pickle"`` only with a bucket you trust.
        name: The function's folder name in the cache. Defaults to
            :func:`default_function_name`.
        key: A function that takes the same arguments as the decorated function
            and returns a value identifying the call. Use it when an argument
            cannot be pickled, or when only some arguments affect the result.

        flush_every: How many new results to collect before they are uploaded.
            With the default of 1, each result is uploaded as soon as it is
            computed. With a larger number, results are held in memory and
            uploaded together in one call, which costs much less per result on
            a bucket. Held results are also uploaded when the process exits
            normally and when ``flush()`` is called. A process that is killed
            loses the results it was still holding.
        flush_bytes: With ``flush_every`` above 1, also upload as soon as the
            held results add up to this many bytes (256 MB by default), so
            large results cannot fill the memory before the count is reached.

    The decorated function gains ``cache_path(*args, **kwargs)``,
    ``is_cached(*args, **kwargs)``, ``cache_info()``, ``flush()`` and the
    string ``cache_version``. The original function
    stays available as ``__wrapped__``.
    """
    chosen_serializer = SERIALIZERS[serializer] if isinstance(serializer, str) else serializer
    filesystem, root = fsspec.core.url_to_fs(location)
    root = root.rstrip("/")

    def decorator(function: Callable) -> Callable:
        function_name = name if name is not None else default_function_name(function)
        function_version = version if version is not None else code_version(function)
        signature = inspect.signature(function)
        counts = {"hits": 0, "misses": 0}
        pending: dict[str, bytes] = {}  # computed results that are not uploaded yet
        # Guards ``pending`` and ``counts`` when the function is called from several threads.
        lock = threading.Lock()

        def cache_path(*args: Any, **kwargs: Any) -> str:
            """Return the object path that holds the result of this call."""
            if key is not None:
                call_identity = key(*args, **kwargs)
            else:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                call_identity = dict(bound.arguments)
            try:
                _check_picklable(call_identity)
                digest = joblib.hash(
                    {"function": function_name, "version": function_version, "call": call_identity},
                    hash_name="sha1",
                )
            except (pickle.PicklingError, TypeError, AttributeError) as error:
                raise TypeError(
                    f"cannot build a cache key for this call to {function_name}: {error}. "
                    "Pass key=... to the decorator: a function that takes the same "
                    "arguments and returns a value that identifies the call."
                ) from error
            return (
                f"{root}/{function_name}/{function_version}/{digest}.{chosen_serializer.extension}"
            )

        def read_entry(path: str) -> bytes | None:
            """Return the stored bytes at ``path``, or None when nothing is stored.

            The read is a direct request for that one object (``block_size=0``).
            The default buffered read in ``HfFileSystem`` first looks the file
            up in a cached listing of its folder, which does not show entries
            that another process wrote after the listing was made.
            """
            try:
                with filesystem.open(path, "rb", block_size=0) as stored_file:
                    return stored_file.read()
            except EntryNotFoundError:
                return None
            except FileNotFoundError:
                # HfFileSystem raises EntryNotFoundError for a missing object, so a
                # FileNotFoundError from it means the bucket itself was not found.
                if isinstance(filesystem, HfFileSystem):
                    raise
                return None

        def write_entries(entries: dict[str, bytes]) -> None:
            """Store several entries. On a bucket they go up in one upload call."""
            if isinstance(filesystem, HfFileSystem):
                resolved_paths = [filesystem.resolve_path(path) for path in entries]
                files_to_add = [
                    (data, resolved.path)
                    for data, resolved in zip(entries.values(), resolved_paths, strict=True)
                ]
                api = HfApi(endpoint=filesystem.endpoint, token=filesystem.token)
                api.batch_bucket_files(resolved_paths[0].bucket_id, add=files_to_add)
            else:
                for path, data in entries.items():
                    filesystem.pipe_file(path, data)

        def flush() -> None:
            """Upload the results that are still held in memory."""
            with lock:
                if pending:
                    write_entries(pending)
                    logger.debug("flushed %d entries", len(pending))
                    pending.clear()

        def is_cached(*args: Any, **kwargs: Any) -> bool:
            """Return True when a result for this call is stored or waiting to be uploaded.

            Reads the entry.
            """
            path = cache_path(*args, **kwargs)
            with lock:
                is_pending = path in pending
            return is_pending or read_entry(path) is not None

        def cache_info() -> CacheInfo:
            """Return the hit and miss counts for this process."""
            with lock:
                return CacheInfo(hits=counts["hits"], misses=counts["misses"])

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            path = cache_path(*args, **kwargs)
            with lock:
                stored = pending.get(path)
            if stored is None:
                stored = read_entry(path)

            if stored is not None:
                with lock:
                    counts["hits"] += 1
                logger.debug("hit %s", path)
                return chosen_serializer.loads(stored)

            with lock:
                counts["misses"] += 1
            logger.debug("miss %s", path)
            result = function(*args, **kwargs)
            data = chosen_serializer.dumps(result)
            if flush_every > 1:
                with lock:
                    pending[path] = data
                    held_bytes = sum(len(held) for held in pending.values())
                    batch_is_full = len(pending) >= flush_every or held_bytes >= flush_bytes
                if batch_is_full:
                    flush()
            else:
                filesystem.pipe_file(path, data)
            # Return what a later hit will return. With JSON, a tuple is stored as
            # a list; without this, the first run and a resumed run would differ.
            return chosen_serializer.loads(data)

        wrapper.cache_path = cache_path
        wrapper.is_cached = is_cached
        wrapper.cache_info = cache_info
        wrapper.cache_version = function_version
        wrapper.flush = flush
        if flush_every > 1:
            atexit.register(flush)
        return wrapper

    return decorator
