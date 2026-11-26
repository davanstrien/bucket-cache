"""Tests against a real Hugging Face Bucket. They are skipped unless
BUCKET_CACHE_TEST_LOCATION is set, for example:

    BUCKET_CACHE_TEST_LOCATION=hf://buckets/<username>/<bucket>/bucket-cache-tests uv run pytest
"""

import os
import subprocess
import sys
import uuid

import pytest
from huggingface_hub import HfFileSystem

from bucket_cache import bucket_cache

LOCATION = os.environ.get("BUCKET_CACHE_TEST_LOCATION")
pytestmark = pytest.mark.skipif(LOCATION is None, reason="BUCKET_CACHE_TEST_LOCATION is not set")


def test_entry_written_by_another_process_is_a_hit():
    """A long-running process sees entries that were written after it started.

    The other process is a second HfFileSystem instance with its own listing cache.
    """
    location = f"{LOCATION}/{uuid.uuid4().hex}"
    calls: list = []

    @bucket_cache(location, name="square")
    def square(x: int) -> dict:
        calls.append(x)
        return {"square": x * x}

    square(1)
    assert square(1) == {"square": 1}

    other_process = HfFileSystem(skip_instance_cache=True)
    other_process.pipe_file(square.cache_path(2), b'{"square": 4, "written_by": "other"}')

    assert square.is_cached(2) is True
    assert square(2) == {"square": 4, "written_by": "other"}
    assert calls == [1]


def test_entry_deleted_by_another_process_is_a_miss():
    location = f"{LOCATION}/{uuid.uuid4().hex}"
    calls: list = []

    @bucket_cache(location, name="square")
    def square(x: int) -> dict:
        calls.append(x)
        return {"square": x * x}

    square(3)
    HfFileSystem(skip_instance_cache=True).rm_file(square.cache_path(3))

    assert square.is_cached(3) is False
    assert square(3) == {"square": 9}
    assert calls == [3, 3]


def test_missing_bucket_raises_before_the_function_runs():
    calls: list = []

    @bucket_cache("hf://buckets/davanstrien/bucket-cache-no-such-bucket/x", name="square")
    def square(x: int) -> int:
        calls.append(x)
        return x * x

    with pytest.raises(FileNotFoundError):
        square(2)
    assert calls == []


def test_flush_every_uploads_a_batch_in_one_call_and_at_exit():
    location = f"{LOCATION}/{uuid.uuid4().hex}"
    script = f"""
from bucket_cache import bucket_cache

@bucket_cache({location!r}, name="square", version="1", flush_every=4)
def square(x: int) -> dict:
    return {{"square": x * x}}

for x in range(6):
    square(x)
"""
    # A separate process: 4 results go up when the batch fills, 2 when it exits.
    subprocess.run([sys.executable, "-c", script], check=True)

    calls: list = []

    @bucket_cache(location, name="square", version="1")
    def square(x: int) -> dict:
        calls.append(x)
        return {"square": x * x}

    assert [square(x)["square"] for x in range(6)] == [0, 1, 4, 9, 16, 25]
    assert calls == []
