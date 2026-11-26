"""A function-result cache that stores each result as one object in a bucket.

The cache key is a hash of the function name, a version string and the call
arguments. Each result is written once, to a path derived from that key, so a
later process, session or Job that makes the same call reads the stored result
and does not run the function.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import pickle
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import fsspec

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


def _refuse_non_json(value: Any) -> Any:
    raise TypeError(
        f"cannot build a cache key from an argument of type {type(value).__name__}. "
        "Pass key=... to the decorator: a function that takes the same arguments "
        "and returns something JSON-serialisable that identifies the call."
    )


def default_function_name(function: Callable) -> str:
    """Return the name used for a function's folder in the cache.

    The name is ``module.qualname``. For a function defined in a script that is
    run directly, the module is ``__main__``, so the script's file name is used
    in its place. A laptop run and a Job run of the same script then share
    entries, and two different scripts do not.
    """
    module_name = function.__module__
    if module_name == "__main__":
        main_file = getattr(sys.modules["__main__"], "__file__", None)
        if main_file is not None:
            module_name = Path(main_file).stem
    return f"{module_name}.{function.__qualname__}"


def bucket_cache(
    location: str,
    *,
    version: str = "0",
    serializer: str | Serializer = "json",
    name: str | None = None,
    key: Callable[..., Any] | None = None,
) -> Callable[[Callable], Callable]:
    """Cache a function's results as objects under ``location``.

    Args:
        location: Where entries are stored, for example
            ``"hf://buckets/username/my-bucket/cache"``. Any fsspec URL is
            accepted; Hugging Face Buckets are the tested target.
        version: Part of the cache key. Change it when the function's code or
            anything else that affects its results changes; entries stored
            under the old version are then ignored.
        serializer: ``"json"`` (default), ``"bytes"``, ``"pickle"``, or a
            :class:`Serializer`. Reading a pickle entry runs code from the
            bucket, so use ``"pickle"`` only with a bucket you trust.
        name: The function's folder name in the cache. Defaults to
            :func:`default_function_name`.
        key: A function that takes the same arguments as the decorated function
            and returns a JSON-serialisable value identifying the call. Use it
            when an argument is not JSON-serialisable, or when only some
            arguments affect the result.

    The decorated function gains ``cache_path(*args, **kwargs)``,
    ``is_cached(*args, **kwargs)`` and ``cache_info()``. The original function
    stays available as ``__wrapped__``.
    """
    chosen_serializer = SERIALIZERS[serializer] if isinstance(serializer, str) else serializer
    filesystem, root = fsspec.core.url_to_fs(location)
    root = root.rstrip("/")

    def decorator(function: Callable) -> Callable:
        function_name = name if name is not None else default_function_name(function)
        signature = inspect.signature(function)
        counts = {"hits": 0, "misses": 0}

        def cache_path(*args: Any, **kwargs: Any) -> str:
            """Return the object path that holds the result of this call."""
            if key is not None:
                call_identity = key(*args, **kwargs)
            else:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                call_identity = dict(bound.arguments)
            key_document = json.dumps(
                {"function": function_name, "version": version, "call": call_identity},
                sort_keys=True,
                separators=(",", ":"),
                default=_refuse_non_json,
            )
            digest = hashlib.sha256(key_document.encode("utf-8")).hexdigest()
            return f"{root}/{function_name}/{version}/{digest}.{chosen_serializer.extension}"

        def is_cached(*args: Any, **kwargs: Any) -> bool:
            """Return True when a result for this call is stored."""
            return filesystem.exists(cache_path(*args, **kwargs))

        def cache_info() -> CacheInfo:
            """Return the hit and miss counts for this process."""
            return CacheInfo(hits=counts["hits"], misses=counts["misses"])

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            path = cache_path(*args, **kwargs)
            try:
                stored = filesystem.cat_file(path)
            except FileNotFoundError:
                stored = None

            if stored is not None:
                counts["hits"] += 1
                logger.debug("hit %s", path)
                return chosen_serializer.loads(stored)

            counts["misses"] += 1
            logger.debug("miss %s", path)
            result = function(*args, **kwargs)
            filesystem.pipe_file(path, chosen_serializer.dumps(result))
            return result

        wrapper.cache_path = cache_path
        wrapper.is_cached = is_cached
        wrapper.cache_info = cache_info
        return wrapper

    return decorator
