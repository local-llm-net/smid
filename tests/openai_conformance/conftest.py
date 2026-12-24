"""Fixtures: build the tiny synthetic Llama, compile it with `smid-lab compile` and
serve it with `smid-lab serve` on a free port, on CPU (no CUDA needed: without nvcc
the bundle carries .cu sources only and the engine falls back to the CPU reference).

Environment:
- SMID_LAB: the smid-lab binary (default: the workspace target dir from
  .cargo/config.toml, debug profile). Build it with `cargo build -p smid-lab`.
- SMID_OPENAI_CONFORMANCE_REQUIRE=1 (set in CI): a missing binary is an error,
  not a skip.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL = "tiny-llama"
# Any target works on CPU: compile embeds .cu sources when nvcc is missing, and
# serve falls back to the CPU reference engine.
TARGET = "l4-24gb"


def _smid_lab() -> Path:
    default = ROOT / ".cache" / "smid" / "cargo" / "target" / "debug" / "smid-lab"
    path = Path(os.environ.get("SMID_LAB", default))
    if not path.exists():
        msg = f"{path} not found; run `cargo build -p smid-lab` or set SMID_LAB"
        if os.environ.get("SMID_OPENAI_CONFORMANCE_REQUIRE") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    return path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    """Base URL (`http://127.0.0.1:PORT/v1`) of a smid-runtime serving the tiny model."""
    lab = _smid_lab()
    work = tmp_path_factory.mktemp("smid")
    ckpt, out = work / MODEL, work / "out"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "gen-tiny-llama.py"),
            "--out",
            str(ckpt),
        ],
        check=True,
    )
    env = {k: v for k, v in os.environ.items() if k != "SMID_REQUIRE_CUDA"}
    subprocess.run(
        [
            lab,
            "compile",
            "--checkpoint",
            ckpt,
            "--target",
            TARGET,
            "--out",
            out,
            "--name",
            MODEL,
        ],
        check=True,
        env=env,
    )
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = work / "serve.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [
                lab,
                "serve",
                "--binary",
                out / "model.smid",
                "--addr",
                f"127.0.0.1:{port}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            deadline = time.monotonic() + 120
            while True:
                if proc.poll() is not None:
                    pytest.fail(f"smid-lab serve exited: {log_path.read_text()}")
                try:
                    urllib.request.urlopen(f"{base}/health", timeout=1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        pytest.fail(f"server not ready: {log_path.read_text()}")
                    time.sleep(0.25)
            yield f"{base}/v1"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


@pytest.fixture(scope="session")
def client(server):
    openai = pytest.importorskip("openai")
    return openai.OpenAI(base_url=server, api_key="unused", max_retries=0, timeout=120)
