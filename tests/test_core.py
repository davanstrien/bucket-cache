"""Unit tests. They use fsspec's in-memory filesystem in place of a bucket."""

import dataclasses
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import fsspec
import pytest

from bucket_cache import Serializer, bucket_cache, default_function_name


@dataclasses.dataclass
class Article:
    identifier: str
    text: str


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

    @bucket_cache(location, name="returns_none")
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

    @bucket_cache(location, key=lambda document: document.identifier, name="length")
    def length(document: Document) -> int:
        calls.append(document.identifier)
        return len(document.text)

    assert length(Document("a", "hello")) == 5
    assert length(Document("a", "hello")) == 5
    assert calls == ["a"]


def test_argument_that_cannot_be_hashed_raises_and_points_to_key(location):
    @bucket_cache(location, name="identity")
    def identity(value):
        return 1

    with pytest.raises(TypeError, match="key="):
        identity(threading.Lock())
    with pytest.raises(TypeError, match="key="):
        identity({"nested": {"client": threading.Lock()}})


def test_object_arguments_are_hashed_by_their_contents(location):
    calls: list = []

    @bucket_cache(location, name="length")
    def length(document: Article) -> int:
        calls.append(document.identifier)
        return len(document.text)

    assert length(Article("a", "hello")) == 5
    assert length(Article("a", "hello")) == 5
    assert length(Article("a", "hello!")) == 6
    assert calls == ["a", "a"]


def test_bytes_serializer_round_trip(location):
    @bucket_cache(location, serializer="bytes", name="payload")
    def payload(n: int) -> bytes:
        return b"x" * n

    assert payload(4) == b"xxxx"
    assert payload(4) == b"xxxx"
    assert payload.cache_path(4).endswith(".bin")


def test_bytes_serializer_rejects_other_types(location):
    @bucket_cache(location, serializer="bytes", name="not_bytes")
    def not_bytes() -> str:
        return "text"

    with pytest.raises(TypeError, match="bytes"):
        not_bytes()


def test_pickle_serializer_round_trip(location):
    @bucket_cache(location, serializer="pickle", name="as_set")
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

    @bucket_cache(location, serializer=upper_text, name="shout")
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
    @bucket_cache(location, name="fails")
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


def module_level_function(x: int) -> int:
    return x


def test_default_name_is_module_and_qualname():
    assert default_function_name(module_level_function) == "test_core.module_level_function"


def test_nested_function_without_a_name_is_refused(location):
    def make_embedder(model: str):
        @bucket_cache(location)
        def embed(text: str) -> str:
            return f"{model}:{text}"

        return embed

    with pytest.raises(ValueError, match="name="):
        make_embedder("model-a")


def test_functions_from_one_factory_with_names_do_not_share_entries(location):
    def make_embedder(model: str):
        @bucket_cache(location, name=f"embed-{model}")
        def embed(text: str) -> str:
            return f"{model}:{text}"

        return embed

    assert make_embedder("model-a")("hi") == "model-a:hi"
    assert make_embedder("model-b")("hi") == "model-b:hi"


def test_a_miss_returns_the_same_value_as_a_later_hit(location):
    @bucket_cache(location, name="pairs")
    def pairs(n: int) -> dict:
        return {"pair": (n, n), "nested": {"values": (1, 2)}}

    on_miss = pairs(1)
    on_hit = pairs(1)

    assert on_miss == on_hit == {"pair": [1, 1], "nested": {"values": [1, 2]}}


def test_arguments_of_different_types_are_different_entries(location):
    @bucket_cache(location, name="describe")
    def describe(value) -> str:
        return f"{type(value).__name__}:{sorted(value)!r}"

    assert describe((1, 2)) == "tuple:[1, 2]"
    assert describe([1, 2]) == "list:[1, 2]"
    assert describe({1: "a"}) == "dict:[1]"
    assert describe({"1": "a"}) == "dict:['1']"
    assert describe.cache_info() == (0, 4)


def test_dict_argument_order_does_not_change_the_entry(location):
    calls: list = []

    @bucket_cache(location, name="settings")
    def settings(options: dict) -> int:
        calls.append(options)
        return len(options)

    settings({"a": 1, "b": 2})
    settings({"b": 2, "a": 1})

    assert len(calls) == 1


def test_without_a_version_the_code_is_the_version(location):
    calls: list = []

    @bucket_cache(location, name="area")
    def area(width: int, height: int) -> int:
        calls.append("first")
        return width * height

    assert area(2, 3) == 6
    assert area.cache_version.startswith("code-")

    @bucket_cache(location, name="area")
    def area(width: int, height: int) -> int:
        calls.append("second")
        return width * height * 10

    assert area(2, 3) == 60
    assert calls == ["first", "second"]


def test_comments_formatting_and_docstring_do_not_change_the_code_version(location):
    calls: list = []

    @bucket_cache(location, name="area")
    def area(width: int, height: int) -> int:
        calls.append("first")
        return width * height

    assert area(2, 3) == 6

    # fmt: off
    @bucket_cache(location, name="area")
    def area(width: int,
             height: int) -> int:
        """A docstring added later."""

        # a comment added later
        calls.append('first')
        return (width * height)
    # fmt: on

    assert area(2, 3) == 6
    assert calls == ["first"]


def test_an_explicit_version_ignores_the_code(location):
    calls: list = []

    @bucket_cache(location, name="area", version="pinned")
    def area(width: int, height: int) -> int:
        calls.append("first")
        return width * height

    assert area(2, 3) == 6

    @bucket_cache(location, name="area", version="pinned")
    def area(width: int, height: int) -> int:
        calls.append("second")
        return width * height * 10

    assert area(2, 3) == 6
    assert area.cache_version == "pinned"
    assert calls == ["first"]


def test_a_lambda_needs_an_explicit_version(location):
    with pytest.raises(ValueError, match="version="):
        bucket_cache(location, name="double")(lambda x: x * 2)

    double = bucket_cache(location, name="double", version="1")(lambda x: x * 2)
    assert double(4) == 8


def test_flush_every_holds_results_until_the_batch_is_full(location):
    calls: list = []
    square = make_square(location, calls, flush_every=3)
    filesystem, _ = fsspec.core.url_to_fs(location)

    square(1)
    square(2)
    assert filesystem.exists(square.cache_path(1)) is False
    assert square.is_cached(1) is True
    assert square(1) == {"x": 1, "square": 1}
    assert calls == [1, 2]

    square(3)
    assert filesystem.exists(square.cache_path(1)) is True
    assert filesystem.exists(square.cache_path(3)) is True


def test_flush_uploads_what_is_still_held(location):
    calls: list = []
    square = make_square(location, calls, flush_every=10)
    filesystem, _ = fsspec.core.url_to_fs(location)

    square(4)
    assert filesystem.exists(square.cache_path(4)) is False
    square.flush()
    assert filesystem.exists(square.cache_path(4)) is True

    other_session = make_square(location, [])
    assert other_session(4) == {"x": 4, "square": 16}
    assert other_session.cache_info() == (1, 0)


def test_flush_bytes_uploads_before_the_count_is_reached(location):
    @bucket_cache(location, name="payload", serializer="bytes", flush_every=100, flush_bytes=1000)
    def payload(n: int) -> bytes:
        return b"x" * 400

    filesystem, _ = fsspec.core.url_to_fs(location)
    payload(1)
    payload(2)
    assert filesystem.exists(payload.cache_path(1)) is False
    payload(3)  # 1,200 bytes held, above the limit of 1,000
    assert filesystem.exists(payload.cache_path(1)) is True
    assert filesystem.exists(payload.cache_path(3)) is True


def test_calls_from_many_threads_with_batched_uploads(location):
    @bucket_cache(location, name="triple", flush_every=7)
    def triple(x: int) -> dict:
        return {"triple": x * 3}

    with ThreadPoolExecutor(max_workers=16) as pool:
        first = list(pool.map(triple, range(200)))
    triple.flush()
    assert [value["triple"] for value in first] == [x * 3 for x in range(200)]
    assert triple.cache_info() == (0, 200)

    @bucket_cache(location, name="triple", version=triple.cache_version)
    def later_session(x: int) -> dict:
        raise AssertionError("every call should be a hit")

    with ThreadPoolExecutor(max_workers=16) as pool:
        second = list(pool.map(later_session, range(200)))
    assert second == first
    assert later_session.cache_info() == (200, 0)
