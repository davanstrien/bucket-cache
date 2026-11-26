"""Unit tests. They use fsspec's in-memory filesystem in place of a bucket."""

import uuid

import fsspec
import pytest

from bucket_cache import Serializer, bucket_cache


@pytest.fixture
def location() -> str:
    return f"memory://bucket-cache-tests/{uuid.uuid4().hex}"


def make_square(location: str, calls: list, **options):
    """Build a cached function the way a new session would: a fresh decorator."""

    @bucket_cache(location, name="square", **options)
    def square(x: int, offset: int = 0) -> dict:
        calls.append(x)
        return {"x": x, "square": x * x + offset}

    return square


def test_second_call_reads_the_stored_result(location):
    calls: list = []
    square = make_square(location, calls)

    assert square(3) == {"x": 3, "square": 9}
    assert square(3) == {"x": 3, "square": 9}

    assert calls == [3]
    assert square.cache_info() == (1, 1)


def test_a_new_session_reads_entries_from_an_earlier_one(location):
    first_calls: list = []
    second_calls: list = []
    first_session = make_square(location, first_calls)
    second_session = make_square(location, second_calls)

    first_session(4)
    assert second_session(4) == {"x": 4, "square": 16}

    assert first_calls == [4]
    assert second_calls == []
    assert second_session.cache_info() == (1, 0)


def test_positional_keyword_and_default_arguments_share_one_entry(location):
    calls: list = []
    square = make_square(location, calls)

    square(5)
    square(x=5)
    square(5, offset=0)

    assert calls == [5]


def test_different_arguments_are_different_entries(location):
    calls: list = []
    square = make_square(location, calls)

    assert square(2)["square"] == 4
    assert square(2, offset=1)["square"] == 5

    assert calls == [2, 2]


def test_changing_the_version_ignores_old_entries(location):
    calls: list = []
    make_square(location, calls, version="1")(6)
    make_square(location, calls, version="2")(6)
    make_square(location, calls, version="1")(6)

    assert calls == [6, 6]


def test_none_results_are_cached(location):
    calls: list = []

    @bucket_cache(location)
    def returns_none(x: int) -> None:
        calls.append(x)

    assert returns_none(1) is None
    assert returns_none(1) is None
    assert calls == [1]


def test_key_function_replaces_the_arguments(location):
    calls: list = []

    class Document:
        def __init__(self, identifier: str, text: str):
            self.identifier = identifier
            self.text = text

    @bucket_cache(location, key=lambda document: document.identifier)
    def length(document: Document) -> int:
        calls.append(document.identifier)
        return len(document.text)

    assert length(Document("a", "hello")) == 5
    assert length(Document("a", "hello")) == 5
    assert calls == ["a"]


def test_non_json_argument_without_key_raises(location):
    @bucket_cache(location)
    def identity(value):
        return 1

    with pytest.raises(TypeError, match="key="):
        identity(object())


def test_bytes_serializer_round_trip(location):
    @bucket_cache(location, serializer="bytes")
    def payload(n: int) -> bytes:
        return b"x" * n

    assert payload(4) == b"xxxx"
    assert payload(4) == b"xxxx"
    assert payload.cache_path(4).endswith(".bin")


def test_bytes_serializer_rejects_other_types(location):
    @bucket_cache(location, serializer="bytes")
    def not_bytes() -> str:
        return "text"

    with pytest.raises(TypeError, match="bytes"):
        not_bytes()


def test_pickle_serializer_round_trip(location):
    @bucket_cache(location, serializer="pickle")
    def as_set(n: int) -> set:
        return set(range(n))

    assert as_set(3) == {0, 1, 2}
    assert as_set(3) == {0, 1, 2}


def test_custom_serializer(location):
    upper_text = Serializer(
        extension="txt",
        dumps=lambda value: value.encode("utf-8"),
        loads=lambda data: data.decode("utf-8"),
    )

    @bucket_cache(location, serializer=upper_text)
    def shout(word: str) -> str:
        return word.upper()

    assert shout("hi") == "HI"
    assert shout("hi") == "HI"
    assert shout.cache_path("hi").endswith(".txt")


def test_cache_path_and_is_cached(location):
    calls: list = []
    square = make_square(location, calls, version="7")

    assert square.is_cached(8) is False
    square(8)
    assert square.is_cached(8) is True

    path = square.cache_path(8)
    filesystem, root = fsspec.core.url_to_fs(location)
    assert path.startswith(f"{root}/square/7/")
    assert filesystem.exists(path)


def test_a_failed_call_stores_nothing(location):
    @bucket_cache(location)
    def fails(x: int) -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        fails(1)
    assert fails.is_cached(1) is False


def test_wrapped_function_is_available(location):
    calls: list = []
    square = make_square(location, calls)

    square(9)
    square.__wrapped__(9)

    assert calls == [9, 9]
