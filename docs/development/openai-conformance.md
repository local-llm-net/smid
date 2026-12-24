# OpenAI conformance tests

`smid-runtime` serves an OpenAI-compatible API (`/v1/models`,
`/v1/chat/completions`). [`tests/openai_conformance`](../../tests/openai_conformance)
checks that claim with the official [`openai`](https://github.com/openai/openai-python)
Python client against a real server, on CPU, in every CI run (job
`openai conformance (CPU)`).

## What the suite does

1. Writes the tiny synthetic Llama with `scripts/gen-tiny-llama.py` (random
   weights, byte-level tokenizer; the text it generates is noise).
2. Compiles it with `smid-lab compile`. Without `nvcc` the bundle carries CUDA
   sources only, so no GPU or CUDA toolkit is needed.
3. Starts `smid-lab serve` on a free port. Without CUDA the engine falls back to
   the CPU reference path (`SMID_REQUIRE_CUDA` is removed from the environment).
4. Runs the tests:
   - **behaviour through the client**: `models.list()`; `chat.completions.create`
     with and without `stream=True` (greedy text identical both ways);
     `max_tokens` and `max_completion_tokens` honoured with
     `finish_reason == "length"`; a `stop` string truncates with
     `finish_reason == "stop"`; `seed` with `temperature=1.0` repeats; usage adds
     up; an unknown model raises `openai.NotFoundError`; out-of-range values raise
     `openai.BadRequestError`;
   - **schemas**: every raw response body (model list, chat completion, each
     stream chunk) is validated against OpenAI's published OpenAPI schema for its
     type. `openai_schemas.json` is cut from
     [`openai/openai-openapi`](https://github.com/openai/openai-openapi) (MIT) at
     commit `28ff5a9` by `extract_schemas.py`, so the run is offline.

## Known gaps

Each is a strict expected failure naming its issue, so a fix that makes it pass
fails the run until the mark is removed:

| Issue | Gap |
|---|---|
| [#67](https://github.com/skelf-labs/smid/issues/67) | no `created` on any object, no `owned_by` on models |
| [#74](https://github.com/skelf-labs/smid/issues/74) | chat choices omit `logprobs`; stream chunks send `delta.role: null` |
| [#55](https://github.com/skelf-labs/smid/issues/55) | a malformed body (for example `content` as a list of parts) gets axum's plain-text 422, not an OpenAI-style 400 |
| [#68](https://github.com/skelf-labs/smid/issues/68) | unsupported parameters (`n`, `tools`, ...) are silently ignored |
| [#69](https://github.com/skelf-labs/smid/issues/69) | no `POST /v1/completions` |

Schema errors explained by an open issue are listed in `KNOWN_GAPS`; any other
schema error fails the `*_apart_from_known_gaps` tests at once.

## Run it locally

```bash
cargo build -p smid-lab
python3 -m venv .venv && .venv/bin/pip install -r tests/openai_conformance/requirements.txt
.venv/bin/pytest tests/openai_conformance -v -rxX
```

About 15 seconds after the build. `SMID_LAB` points the suite at another
`smid-lab` binary (default: the debug build under `.cache/smid/cargo/target`, as
set in `.cargo/config.toml`). CI sets `SMID_OPENAI_CONFORMANCE_REQUIRE=1` so a
missing binary fails instead of skipping. `requirements.txt` is compiled from
`requirements.in` with `uv pip compile` (command in the file).

## Point your own client at it

The same three commands give you a local OpenAI-compatible endpoint for any client
(the official SDKs, LangChain, LiteLLM, coding agents):

```bash
python3 scripts/gen-tiny-llama.py --out /tmp/tiny-llama
cargo run -p smid-lab -- compile --checkpoint /tmp/tiny-llama --target l4-24gb --out /tmp/tiny-out --name tiny-llama
cargo run -p smid-lab -- serve --binary /tmp/tiny-out/model.smid --addr 127.0.0.1:3000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:3000/v1", api_key="unused")
r = client.chat.completions.create(
    model="tiny-llama", messages=[{"role": "user", "content": "hi"}], max_tokens=8
)
print(r.choices[0].finish_reason, r.usage)
```

On a real checkpoint and a GPU the commands are the same; see the
[lab harness](../../ops/README.md) for targets.
