"""An installed-style CLI owner can hand an interrupted Turn to a new process or SDK."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import threading
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from praxis import ResumeAction, ResumeNotConfirmed, TurnStatus, open_controls, open_session
from praxis.adapters.sandbox.base import probe_backend
from praxis.interfaces.sdk import ConnectionEntry, ModelConfigStore, ModelEntry, ModelSpec
from tests.praxis.acceptance.test_background_host import HostCLI

_MODEL = "interruption-fixture"
_PROMPT = "Remember the original constraints. Write the marker exactly once."
_TOOL = {"index": 0, "id": "marker", "type": "function", "function": {
    "name": "write", "arguments": '{"path":"marker.txt","content":"single committed effect"}',
}}


@contextmanager
def _provider(fault: int | str):
    requests: list[dict] = []
    recover = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802 — stdlib method
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if len(requests) == 1:
                delta, finish = {"tool_calls": [_TOOL]}, "tool_calls"
            elif recover.is_set():
                delta, finish = {"content": "continued same task"}, "stop"
            else:
                if fault == "disconnect":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                else:
                    assert isinstance(fault, int)
                    self.send_error(fault)
                return
            frame = {"id": "same-script", "object": "chat.completion.chunk", "created": 0, "model": _MODEL}
            events = [
                {**frame, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                {**frame, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
            ]
            body = ("".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests, recover
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


@pytest.mark.parametrize(("fault", "kind"), [
    (402, "quota_exhausted"), (429, "rate_limited"), (503, "server_error"), ("disconnect", "transport_unknown"),
])
def test_provider_failure_can_resume_original_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: int | str, kind: str,
) -> None:
    cli = HostCLI(tmp_path)
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", cli.env["PRAXIS_CONFIG_DIR"])
    cli.env["PRAXIS_FIXTURE_KEY"] = "local-fixture"
    monkeypatch.setenv("PRAXIS_FIXTURE_KEY", "local-fixture")
    with _provider(fault) as (url, sent, recover):
        spec = ModelSpec(
            model_id=_MODEL, remote_model_id=f"{_MODEL}-wire", base_url=url, api_key_env="PRAXIS_FIXTURE_KEY",
            context_window_tokens=64000, max_output_tokens=2048,
        )
        connection = ConnectionEntry(
            name=_MODEL, provider=spec.provider, base_url=url, api_key_env=spec.api_key_env,
        )
        with closing(ModelConfigStore()) as store:
            store.upsert_connection(connection)
            store.upsert_model(ModelEntry(spec=spec, connection=connection, revision=0))

        original = subprocess.run(
            cli.args("run", _PROMPT, "--model", _MODEL, "--thread", "fault"), env=cli.env,
            capture_output=True, text=True, timeout=20,
        )
        assert original.returncode == 2, (original.stdout, original.stderr)
        with open_controls(cli.workspace, thread_id="fault") as controls:
            (turn,) = controls.turns()
            interrupted = controls.result(turn.turn_id)
            assert interrupted.status is TurnStatus.INTERRUPTED
            assert interrupted.reason and kind in interrupted.reason
            assert interrupted.resume_actions == (ResumeAction.CONFIRM,)
            assert [item.payload["outcome"] for item in controls.items() if item.kind == "model_attempt"].count(
                "failed"
            ) >= 1
        assert (cli.workspace / "marker.txt").read_text() == "single committed effect"

        recover.set()
        if fault == 402:
            async def resume_from_sdk() -> None:
                async with open_session(cli.workspace, resume_turn_id=turn.turn_id) as session:
                    with pytest.raises(ResumeNotConfirmed):
                        await session.resume(turn.turn_id)
                    assert (await session.resume(turn.turn_id, confirm=True)).status is TurnStatus.COMPLETED

            asyncio.run(resume_from_sdk())
        else:
            assert "continued same task" in cli.run("resume", turn.turn_id, "--confirm")

        with open_controls(cli.workspace, turn_id=turn.turn_id) as controls:
            assert controls.result(turn.turn_id).status is TurnStatus.COMPLETED
            assert len(controls.turns()) == 1
            facts = controls.items()
            assert [item.payload["text"] for item in facts if item.kind == "user_message"] == [_PROMPT]
            assert [item.payload["call_id"] for item in facts if item.kind == "tool_dispatch"] == ["marker"]
            assert [item.payload["status"] for item in facts if item.kind == "tool_result"] == ["ok"]
        assert sent[-1]["model"] == f"{_MODEL}-wire"
        assert any(m.get("content") == _PROMPT for m in sent[-1]["messages"])
        assert any(m.get("tool_call_id") == "marker" for m in sent[-1]["messages"])


@pytest.mark.skipif(not probe_backend().available, reason="requires the native sandbox")
def test_controlled_cancel_remains_terminal_after_host_reopen(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    script = tmp_path / "script.json"
    script.write_text('[{"content":"unreached"}]')
    cli.run("host", "start", "--scripted", str(script), "--scripted-delay", "10")
    try:
        cli.run("run", "cancel this one", "--thread", "cancel", "--background")
        turn_id = None
        with open_controls(cli.workspace, thread_id="cancel") as controls:
            import time

            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                turn_id = controls.active_turn_id
                turns = controls.turns()
                if turns:
                    turn_id = turns[0].turn_id
                    break
                time.sleep(0.03)
        assert turn_id is not None
        cli.run("cancel", turn_id)
    finally:
        cli.run("host", "stop")
    with open_controls(cli.workspace, turn_id=turn_id) as controls:
        assert controls.result(turn_id).status is TurnStatus.CANCELLED
        assert sum(item.kind == "cancel_request" for item in controls.items()) == 1
