"""Regenerate openai_schemas.json: the response schemas this suite validates against,
cut from OpenAI's published OpenAPI spec (github.com/openai/openai-openapi, MIT) at a
pinned commit, with every schema they reference.

    python tests/openai_conformance/extract_schemas.py

Needs network once; the output is committed so the tests run offline.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

COMMIT = "28ff5a9527865fc093d1ba747fe47c11fbcb3952"
SHA256 = "a0fa4932877d27a34fa350abc2fe8dca7e90a58be05f49892e707e0c1501e8ef"
URL = f"https://raw.githubusercontent.com/openai/openai-openapi/{COMMIT}/openapi.json"
ROOTS = [
    "ListModelsResponse",
    "Model",
    "CreateChatCompletionResponse",
    "CreateChatCompletionStreamResponse",
    "CreateCompletionResponse",
    "ErrorResponse",
]


def refs(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "$ref" and isinstance(v, str):
                yield v
            else:
                yield from refs(v)
    elif isinstance(node, list):
        for v in node:
            yield from refs(v)


def main() -> None:
    raw = urllib.request.urlopen(URL).read()
    got = hashlib.sha256(raw).hexdigest()
    assert got == SHA256, f"{URL}: sha256 {got}, expected {SHA256}"
    schemas = json.loads(raw)["components"]["schemas"]
    keep, todo = {}, list(ROOTS)
    while todo:
        name = todo.pop()
        if name in keep:
            continue
        keep[name] = schemas[name]
        for r in refs(schemas[name]):
            assert r.startswith("#/components/schemas/"), r
            todo.append(r.rsplit("/", 1)[1])
    out = {
        "$id": "urn:openai-openapi",
        "source": URL,
        "sha256": SHA256,
        "license": "MIT (c) OpenAI, https://github.com/openai/openai-openapi",
        "components": {"schemas": dict(sorted(keep.items()))},
    }
    path = Path(__file__).with_name("openai_schemas.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    print(f"wrote {path}: {len(keep)} schemas")


if __name__ == "__main__":
    main()
