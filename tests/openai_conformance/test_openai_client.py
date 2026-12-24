"""OpenAI conformance: the official `openai` Python client against smid-runtime.

The server (see conftest.py) serves the tiny synthetic Llama from
scripts/gen-tiny-llama.py on CPU. Its weights are random, so the text is noise; the
tests check protocol behaviour, not quality.

Two kinds of checks:
- behaviour through the official client (models.list, chat completions with and
  without streaming, max_tokens / finish_reason, stop, seed, usage, errors);
- every raw response body validated against OpenAI's published OpenAPI schema for
  its object type (openai_schemas.json, cut from a pinned commit of
  github.com/openai/openai-openapi by extract_schemas.py).

Known gaps are strict xfails tagged with the issue that tracks them; when a fix
lands, XPASS fails the run until the mark is removed.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

openai = pytest.importorskip("openai")
jsonschema = pytest.importorskip("jsonschema")
referencing = pytest.importorskip("referencing")

from conftest import MODEL

SCHEMAS = json.loads(Path(__file__).with_name("openai_schemas.json").read_text())
_REGISTRY = referencing.Registry().with_resource(
    SCHEMAS["$id"],
    referencing.Resource.from_contents(
        SCHEMAS, default_specification=referencing.jsonschema.DRAFT202012
    ),
)

PROMPT = [{"role": "user", "content": "hello there"}]

# Schema errors with an open issue, as (substring of "path: message", issue).
KNOWN_GAPS = [
    ("'created' is a required property", "#67"),
    ("'owned_by' is a required property", "#67"),
    ("'logprobs' is a required property", "#74"),
    ("delta/role: None is not", "#74"),
]
ISSUE_67 = "#67: responses omit `created` (and `owned_by` on models)"
ISSUE_74 = "#74: chat choices omit `logprobs`; stream chunks send `delta.role: null`"
ISSUE_55 = (
    "#55: request errors before the handler are axum plain-text 422s, not OpenAI 400s"
)
ISSUE_68 = "#68: unsupported request parameters are silently ignored"
ISSUE_69 = "#69: no POST /v1/completions"


def schema_errors(schema: str, body) -> list[str]:
    validator = jsonschema.Draft202012Validator(
        {"$ref": f"{SCHEMAS['$id']}#/components/schemas/{schema}"}, registry=_REGISTRY
    )
    return sorted(
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in validator.iter_errors(body)
    )


def unknown_errors(errors: list[str]) -> list[str]:
    """Schema errors not explained by an open issue in KNOWN_GAPS."""
    return [e for e in errors if not any(pattern in e for pattern, _ in KNOWN_GAPS)]


# -- raw bodies (urllib, so no client reshapes them), for schema checks -------------------------------------------


def _post(server, body):
    req = urllib.request.Request(
        f"{server}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=120)


@pytest.fixture(scope="module")
def models_body(server):
    with urllib.request.urlopen(f"{server}/models", timeout=30) as r:
        return json.load(r)


@pytest.fixture(scope="module")
def chat_body(server):
    with _post(server, {"model": MODEL, "messages": PROMPT, "max_tokens": 8}) as r:
        return json.load(r)


@pytest.fixture(scope="module")
def chunk_bodies(server):
    req = {"model": MODEL, "messages": PROMPT, "max_tokens": 8, "stream": True}
    with _post(server, req) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [ln.decode().rstrip("\r\n") for ln in r]
    data = [ln for ln in lines if ln.startswith("data: ")]
    assert data[-1] == "data: [DONE]", "the stream must end with data: [DONE]"
    return [json.loads(ln[len("data: ") :]) for ln in data[:-1]]


def test_schemas_are_pinned():
    assert "28ff5a9527865fc093d1ba747fe47c11fbcb3952" in SCHEMAS["source"]
    assert (
        schema_errors(
            "Model", {"id": "x", "object": "model", "created": 0, "owned_by": "y"}
        )
        == []
    )
    assert schema_errors("Model", {"id": "x", "object": "model"}) != []


def test_models_schema_apart_from_known_gaps(models_body):
    assert unknown_errors(schema_errors("ListModelsResponse", models_body)) == []


@pytest.mark.xfail(reason=ISSUE_67, strict=True)
def test_models_schema(models_body):
    assert schema_errors("ListModelsResponse", models_body) == []


def test_chat_schema_apart_from_known_gaps(chat_body):
    assert (
        unknown_errors(schema_errors("CreateChatCompletionResponse", chat_body)) == []
    )


@pytest.mark.xfail(reason=f"{ISSUE_67}; {ISSUE_74}", strict=True)
def test_chat_schema(chat_body):
    assert schema_errors("CreateChatCompletionResponse", chat_body) == []


def test_chunk_schema_apart_from_known_gaps(chunk_bodies):
    for chunk in chunk_bodies:
        assert (
            unknown_errors(schema_errors("CreateChatCompletionStreamResponse", chunk))
            == []
        )


@pytest.mark.xfail(reason=f"{ISSUE_67}; {ISSUE_74}", strict=True)
def test_chunk_schema(chunk_bodies):
    for chunk in chunk_bodies:
        assert schema_errors("CreateChatCompletionStreamResponse", chunk) == []


def test_chunks_share_one_id(chunk_bodies):
    assert len({c["id"] for c in chunk_bodies}) == 1
    assert all(c["object"] == "chat.completion.chunk" for c in chunk_bodies)


# -- behaviour through the official client -------------------------------------------


def test_models_list(client):
    ids = [m.id for m in client.models.list()]
    assert ids == [MODEL]


def test_chat_max_tokens_and_usage(client):
    r = client.chat.completions.create(
        model=MODEL, messages=PROMPT, max_tokens=8, temperature=0
    )
    assert r.object == "chat.completion"
    assert r.model == MODEL
    assert len(r.choices) == 1
    choice = r.choices[0]
    assert choice.message.role == "assistant"
    assert isinstance(choice.message.content, str)
    assert choice.finish_reason == "length"
    assert r.usage.completion_tokens == 8
    assert r.usage.prompt_tokens > 0
    assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens


def test_max_completion_tokens_alias(client):
    r = client.chat.completions.create(
        model=MODEL, messages=PROMPT, max_completion_tokens=3, temperature=0
    )
    assert r.usage.completion_tokens == 3
    assert r.choices[0].finish_reason == "length"


def _greedy(client, n=16):
    r = client.chat.completions.create(
        model=MODEL, messages=PROMPT, max_tokens=n, temperature=0
    )
    return r.choices[0].message.content


def test_greedy_is_deterministic(client):
    assert _greedy(client) == _greedy(client)


def test_stream_matches_non_stream(client):
    stream = client.chat.completions.create(
        model=MODEL, messages=PROMPT, max_tokens=16, temperature=0, stream=True
    )
    chunks = list(stream)
    assert chunks, "no chunks"
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    finish = [
        c.choices[0].finish_reason
        for c in chunks
        if c.choices and c.choices[0].finish_reason
    ]
    assert finish == ["length"]
    assert text == _greedy(client)


def test_stop_string(client):
    text = _greedy(client, 16)
    # Pick a printable ASCII character that first appears after position 0.
    for k, ch in enumerate(text):
        if k > 0 and ch.isascii() and ch.isprintable() and ch not in text[:k]:
            break
    else:
        pytest.skip(f"no usable stop character in {text!r}")
    r = client.chat.completions.create(
        model=MODEL, messages=PROMPT, max_tokens=16, temperature=0, stop=[ch]
    )
    assert r.choices[0].finish_reason == "stop"
    assert r.choices[0].message.content == text[:k]


def test_seed_with_temperature_repeats(client):
    def sample(seed):
        r = client.chat.completions.create(
            model=MODEL, messages=PROMPT, max_tokens=16, temperature=1.0, seed=seed
        )
        return r.choices[0].message.content

    assert sample(1234) == sample(1234)


def test_unknown_model_is_not_found(client):
    with pytest.raises(openai.NotFoundError):
        client.chat.completions.create(
            model="no-such-model", messages=PROMPT, max_tokens=2
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"max_tokens": 0},
        {"temperature": 5.0},
        {"top_p": 0.0},
        {"stop": ["a", "b", "c", "d", "e"]},
    ],
    ids=["max_tokens-0", "temperature-5", "top_p-0", "five-stops"],
)
def test_invalid_values_are_bad_requests(client, bad):
    kwargs = {"max_tokens": 2, **bad}
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=MODEL, messages=PROMPT, **kwargs)


@pytest.mark.xfail(reason=ISSUE_55, strict=True)
def test_content_parts_or_malformed_body_is_bad_request(client):
    # Many OpenAI clients send content as a list of parts.
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            max_tokens=2,
        )


@pytest.mark.xfail(reason=ISSUE_68, strict=True)
def test_unsupported_parameter_is_rejected(client):
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=MODEL, messages=PROMPT, max_tokens=2, n=2)


@pytest.mark.xfail(reason=ISSUE_69, strict=True)
def test_text_completions(client):
    r = client.completions.create(
        model=MODEL, prompt="hello", max_tokens=4, temperature=0
    )
    assert r.choices[0].finish_reason == "length"
