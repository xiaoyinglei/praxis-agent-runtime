#!/usr/bin/env bash
# Verify the built distributions from fresh environments outside the checkout.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && $2 != --chromium && $2 != --base-only ) ]]; then
    echo "Usage: bash scripts/agent_install_smoke.sh NEW_EVIDENCE_DIR [--chromium|--base-only]" >&2
    exit 2
fi

profile_option=${2:-}
chromium=
if [[ "$profile_option" == "--chromium" ]]; then chromium=1; fi
if [[ -n "$chromium" && "${PLAYWRIGHT_BROWSERS_PATH:-}" != /* ]]; then
    echo "Set PLAYWRIGHT_BROWSERS_PATH to the absolute path to an installed Chromium cache." >&2
    exit 2
fi

repo="$(cd "$(dirname "$0")/.." && pwd -P)"
mkdir -- "$1"
out="$(cd "$1" && pwd -P)"
work="$(mktemp -d "${TMPDIR:-/tmp}/praxis-install.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT

unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export UV_LINK_MODE=copy UV_NO_PROGRESS=1
set -x
cd "$repo"
uname -smr
uv --version
git rev-parse HEAD
git status --short
uv build --python 3.12 --out-dir "$out/dist"
shasum -a 256 "$out"/dist/*.tar.gz "$out"/dist/*.whl > "$out/SHA256SUMS"
uv export --locked --all-extras --no-dev --no-hashes --no-emit-project \
    --output-file "$out/constraints.txt" >/dev/null

verify_base() {
    "$venv/bin/agent" --help
    "$venv/bin/agent" run --help
    "$venv/bin/agent" host status --help
    "$venv/bin/agent" models list
    "$venv/bin/agent" models catalog
    "$venv/bin/agent" models import deepseek-flash
    "$venv/bin/agent" models show deepseek-flash
    "$python" -I - "$artifact" <<'PY'
import json
import sys
import tarfile
from importlib.metadata import distribution, distributions
from importlib.util import find_spec
from importlib.resources import files
from pathlib import Path
from urllib.parse import unquote, urlsplit

import praxis
from rag.assembly.tokenizer import TokenAccountingService, TokenizerContract
from rag.models.runtime import resolve_runtime_config

package = distribution("praxis-agent")
direct_url = json.loads(package.read_text("direct_url.json") or "{}")
assert Path(unquote(urlsplit(direct_url["url"]).path)) == Path(sys.argv[1]), direct_url
assert "archive_info" in direct_url, direct_url
assert find_spec("agent_runtime") is None
assert next(entry.value for entry in package.entry_points if entry.name == "agent") == "praxis.interfaces.cli:app"
assert Path(praxis.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
print("Installed Praxis", praxis.__file__)
print("Installed package", package.version, direct_url)
print(package.read_text("WHEEL"), end="")

installed = {dist.metadata["Name"].lower() for dist in distributions()}
assert {"pandas", "openpyxl", "pymupdf", "python-docx", "scipy", "matplotlib"} <= installed
assert {
    "docling", "flagembedding", "torch", "transformers", "mlx-lm", "pymilvus", "playwright", "pytest"
}.isdisjoint(installed)
for module in ("pandas", "openpyxl", "pymupdf", "docx", "scipy", "matplotlib"):
    __import__(module)

if sys.argv[1].endswith(".tar.gz"):
    with tarfile.open(sys.argv[1]) as source:
        for member in source:
            path = Path(member.name)
            if "praxis-workbench-preview" in path.parts:
                assert not set(path.parts) & {".build", "Release", "xcuserdata"}, path
                assert not any(part.endswith(".app") for part in path.parts), path

agent_data = files("praxis")
assert agent_data.joinpath("_data", "models.yaml").is_file()
assert agent_data.joinpath("_data", "model-catalog.yaml").is_file()
assert files("praxis.adapters.models").joinpath(
    "_model_data", "deepseek_v41_flash_1017_tokenizer.json.gz",
).is_file()
tokenizer = TokenAccountingService(TokenizerContract("", "deepseek-v4-official", "deepseek-v4-official"))
assert tokenizer.budget_count_source() == "tokenizers:deepseek-v4-official"
assert tokenizer.count_for_budget("安装验证") > 0

catalog = resolve_runtime_config()
print("Bundled RAG defaults", catalog.primary_model.id, catalog.embedding_model.id)
try:
    resolve_runtime_config(catalog_path="missing.yaml")
except FileNotFoundError:
    pass
else:
    raise AssertionError("An explicit missing catalog must report the missing path")
PY
    "$python" -I - <<'PY'
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from praxis import SessionOptions, ToolCall, ToolResult, TurnStatus, open_controls, open_session

workspace = Path.cwd()
launcher = Path(sys.executable).with_name("agent")
script = workspace / "scripted-provider.json"
script.write_text(json.dumps([
    {"content": "", "tool_calls": [
        {"type": "tool_call", "call_id": "command", "name": "bash", "input": {"command": "printf installed-seatbelt"}},
    ]},
    {"content": "installed CLI and host"},
]))


def invoke(*arguments: str) -> str:
    attempt = subprocess.run(
        [str(launcher), *arguments, "--workspace", str(workspace)],
        check=True, text=True, capture_output=True, timeout=20,
    )
    print(attempt.stdout, end="")
    return attempt.stdout


assert "installed CLI and host" in invoke("run", "Smoke test the CLI.", "--scripted", str(script))
with open_controls(workspace) as session:
    assert session.turns()[0].status == "completed"
    if sys.platform == "darwin":
        (receipt,) = [item for item in session.items() if item.kind == "tool_result"]
        assert receipt.payload["status"] == "ok" and "installed-seatbelt" in receipt.payload["output"]["text"]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        base = {"id": "local", "object": "chat.completion.chunk", "created": 0, "model": "installed-sdk"}
        body = [
            {**base, "choices": [{"index": 0, "delta": {"content": "installed SDK"}, "finish_reason": "stop"}]},
            {**base, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        ]
        data = ("".join("data: " + json.dumps(event) + "\n\n" for event in body) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
worker = threading.Thread(target=server.serve_forever, daemon=True)
worker.start()
os.environ["PRAXIS_INSTALL_SMOKE_API_KEY"] = "loopback-fixture"
endpoint = f"http://127.0.0.1:{server.server_port}/v1"
subprocess.run([
    str(launcher), "models", "add", "installed-sdk", "--provider", "openai-compatible",
    "--base-url", endpoint, "--api-key-env", "PRAXIS_INSTALL_SMOKE_API_KEY", "--context-window", "16000",
], check=True, capture_output=True, text=True, timeout=20)


async def sdk_smoke() -> None:
    async with open_session(workspace, thread_id="sdk-smoke", model="installed-sdk") as session:
        result = await session.submit("Smoke test the public SDK.")
        assert result.status is TurnStatus.COMPLETED and result.output == "installed SDK"
        assert session.result(result.turn_id).output == result.output

    if sys.platform == "darwin":
        (workspace / "report.csv").write_text("item,count\npens,12\n", encoding="utf-8")
        code = f"""try:
    open({str(workspace / "report.csv")!r})
except PermissionError:
    print("isolated")
report = await inspect_data_file(path="report.csv")
print(report["tables"][0]["rows"][1][1])
"""
        actions = [
            ToolCall("lookup", "discover_tools", {"query": "inspect_data_file"}),
            ToolCall("program", "code_execution", {"code": code}),
        ]
        responses = [{"content": "", "tool_calls": [call.to_dict()]} for call in actions]
        path = workspace / "program.json"
        path.write_text(json.dumps([*responses, {"content": "done"}]), encoding="utf-8")
        async with open_session(
            workspace, thread_id="program", scripted=path, options=SessionOptions(enable_program=True),
        ) as session:
            result = await session.submit("Read the count in the local report.")
            assert result.status is TurnStatus.COMPLETED
            replies = [m["content"][0] for m in session.messages() if m["role"] == "tool"]
            assert replies == [
                ToolResult("lookup", ["inspect_data_file"]).to_dict(),
                ToolResult("program", "isolated\n12\n").to_dict(),
            ]
            assert sum(item.kind == "program_request" for item in session.items()) == 1
        print("PASS installed macOS isolated program and SDK tool history")


try:
    asyncio.run(sdk_smoke())
finally:
    server.shutdown()
    server.server_close()
    worker.join(timeout=5)
invoke("host", "start", "--scripted", str(script))
try:
    queued = json.loads(invoke("run", "Smoke test the detached host.", "--background", "--thread", "host-smoke"))
    assert queued["state"] == "queued"
    with open_controls(workspace, thread_id="host-smoke") as session:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            turns = session.turns()
            if turns and turns[0].status == "completed":
                assert session.result(turns[0].turn_id).output == "installed CLI and host"
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("installed host did not finish its accepted job")
finally:
    assert json.loads(invoke("host", "stop"))["state"] == "stopped"
print("PASS installed agent CLI, public SDK, and detached host")
PY
}

verify_extra() {
    case "$profile" in
        browser)
            "$python" -I -m playwright --version
            if [[ -n "$chromium" ]]; then
                "$python" -I - <<'PY'
from playwright.sync_api import sync_playwright

with sync_playwright() as playwright:
    with playwright.chromium.launch(headless=True) as browser:
        page = browser.new_page()
        page.set_content("<title>Praxis installed browser</title>")
        assert page.title() == "Praxis installed browser"
        print("Headless Chromium", browser.version)
PY
            fi
            ;;
        rag)
            "$venv/bin/rag" --help
            "$python" -I - <<'PY'
from importlib.metadata import version

import duckdb
from docling.document_converter import DocumentConverter
from rag import RAGRuntime

with duckdb.connect(":memory:") as connection:
    assert connection.sql("select 42").fetchone() == (42,)
print("RAG dependencies", version("duckdb"), version("docling"), RAGRuntime, DocumentConverter)
PY
            ;;
        local-mlx)
            "$python" -I -m mlx_lm.server --help
            "$python" -I - <<'PY'
from importlib.metadata import version

import mlx.core as mx

assert mx.sum(mx.arange(4, stream=mx.cpu), stream=mx.cpu).item() == 6
metal_available = mx.metal.is_available()
if metal_available:
    assert mx.sum(mx.arange(4, stream=mx.gpu), stream=mx.gpu).item() == 6
print("MLX", version("mlx"), "MLX-LM", version("mlx-lm"), "Metal available", metal_available)
PY
            ;;
    esac
}

verify() (
    profile="$1"
    artifact="$2"
    requirement="$3"
    venv="$work/$profile/venv"
    python="$venv/bin/python"
    mkdir -p "$work/$profile/workspace" "$work/$profile/home"
    cd "$work/$profile/workspace"
    uv venv --no-project --python 3.12 "$venv"
    uv pip install --python "$python" --constraint "$out/constraints.txt" "$requirement"
    uv pip check --python "$python"
    uv pip freeze --python "$python" > "$out/$profile-requirements.txt"
    "$python" -VV

    export HOME="$work/$profile/home" XDG_CONFIG_HOME="$work/$profile/home/.config"
    export PRAXIS_CONFIG_DIR="$XDG_CONFIG_HOME/praxis"
    export PRAXIS_MODEL_REGISTRY_PATH="$PRAXIS_CONFIG_DIR/models.yaml" PRAXIS_DISABLE_DOTENV=1
    export HF_HUB_OFFLINE=1

    if [[ "$profile" == wheel || "$profile" == sdist ]]; then
        verify_base
    else
        verify_extra
    fi
    echo "PASS $profile"
)

wheel=("$out"/dist/*.whl)
sdist=("$out"/dist/*.tar.gz)
[[ ${#wheel[@]} -eq 1 && ${#sdist[@]} -eq 1 ]]
verify wheel "${wheel[0]}" "${wheel[0]}"
verify sdist "${sdist[0]}" "${sdist[0]}"
if [[ "$profile_option" == "--base-only" ]]; then exit 0; fi
verify browser "${wheel[0]}" "${wheel[0]}[browser]"
verify rag "${wheel[0]}" "${wheel[0]}[rag]"
if [[ "$(uname -sm)" == 'Darwin arm64' ]]; then
    verify local-mlx "${wheel[0]}" "${wheel[0]}[local-mlx]"
else
    echo "SKIP local-mlx (requires Apple Silicon)"
fi
