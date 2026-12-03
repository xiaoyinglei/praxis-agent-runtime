"""A loopback model drives the public CLI through compaction and process reopen."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.core.budget import build_tree, exposure
from praxis.interfaces.sdk import (
    ConnectionEntry,
    ItemKind,
    ModelConfigStore,
    ModelEntry,
    ModelSpec,
    TurnStatus,
    open_session_controls,
)
from praxis.protocol.budget import Limits
from praxis.protocol.models import CostMicros
from tests.praxis.acceptance.test_background_host import HostCLI

_THREAD = "continuity"
_MODEL = "local-compaction-fixture"
_CREDENTIAL = "PRAXIS_COMPACTION_TEST_KEY"
_RAW = "UNIQUE-UNCOMPRESSED-ORIGINAL"
_PROMPT = f"{_RAW}: Preserve the user's note, record each checkpoint, and wait for amendment approval."
_SUMMARY = "Preserve user-note.txt. The pre-compaction before.txt checkpoint exists. Finish after approval."
_STEERING = "Preserve the note verbatim; add the final checkpoint after approving the amendment."
_DONE = "The same turn resumed, recorded all checkpoints, and preserved the note."
_CHILD_TASK = "Read-only review of the user's note through a directory listing."
_CHILD_DONE = "The original note is present."
_PRICES = CostMicros(output_per_1m=1_000_000)
_CHILD_SHARE = 40_020
_ROOT_COST_LIMIT = 80_150
_BUDGET = Limits(cost_micros=_ROOT_COST_LIMIT)


def _call(call: str, name: str, **arguments: str | int) -> dict[str, object]:
    return {"index": 0, "id": call, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


@contextmanager
def _provider() -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests: list[dict[str, Any]] = []
    sampling = 0
    child_requests = 0
    failed = False
    tool_frames = [
        _call("child", "spawn_subagent", task=_CHILD_TASK, max_cost_micros=_CHILD_SHARE),
        _call("before", "write", path="before.txt", content="written before compaction\n"),
        *[_call(f"read-{n}", "read", path="before.txt") for n in range(1, 4)],
        _call("after", "write", path="after.txt", content="written after compaction\n"),
        _call(
            "amendment", "apply_patch", patch="*** Begin Patch\n*** Add File: approved.txt\n+approved\n*** End Patch",
        ),
        _call("resume-write", "write", path="resumed.txt", content="written following reopen\n"),
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            nonlocal sampling, child_requests, failed
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if not request.get("tools"):
                delta: dict[str, object] = {"content": _SUMMARY}
                finish = "stop"
            elif any(
                row["role"] == "user" and _CHILD_TASK in str(row.get("content", ""))
                for row in request["messages"]
            ):
                if child_requests == 0:
                    delta = {"tool_calls": [_call("inspect-note", "list_files", path=".")]}
                    finish = "tool_calls"
                else:
                    delta = {"content": _CHILD_DONE}
                    finish = "stop"
                child_requests += 1
            else:
                if sampling < len(tool_frames):
                    delta = {"tool_calls": [tool_frames[sampling]]}
                    if sampling == 4:
                        # Force the token threshold after several complete tool windows exist.
                        delta["content"] = " recorded" * 18_000
                    finish = "tool_calls"
                elif not failed:
                    failed = True
                    self.send_error(500, "fixture accepted a request without a usage receipt")
                    return
                else:
                    delta = {"content": _DONE}
                    finish = "stop"
                sampling += 1
            frame = {"id": "local-response", "object": "chat.completion.chunk", "created": 0, "model": _MODEL}
            frames = [
                {**frame, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                {**frame, "choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
            ]
            content = ("".join(f"data: {json.dumps(part)}\n\n" for part in frames) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        serving.join(timeout=5)


def _register(cli: HostCLI, url: str) -> None:
    cli.env[_CREDENTIAL] = "offline-fixture"
    spec = ModelSpec(
        model_id=_MODEL, base_url=url, api_key_env=_CREDENTIAL, context_window_tokens=100_000,
        max_output_tokens=40_000, auto_compact_token_limit=16_000, cost=_PRICES,
    )
    connection = ConnectionEntry(name=_MODEL, provider=spec.provider, base_url=url, api_key_env=_CREDENTIAL)
    with closing(ModelConfigStore(Path(cli.env["PRAXIS_CONFIG_DIR"]) / "config.sqlite")) as store:
        store.upsert_connection(connection)
        store.upsert_model(ModelEntry(spec=spec, connection=connection, revision=0))


def _wire_messages(request: dict[str, Any]) -> str:
    return "\n".join(str(message.get("content", "")) for message in request["messages"])


def _assert_no_orphan_tool_result(request: dict[str, Any]) -> None:
    pending: set[str] = set()
    for message in request["messages"]:
        if message["role"] == "assistant":
            assert not pending
            pending = {call["id"] for call in message.get("tool_calls", ())}
        elif message["role"] == "tool":
            pending.remove(message["tool_call_id"])
    assert not pending


@pytest.mark.skipif(not probe_backend().available, reason="isolated final verification needs a sandbox backend")
def test_public_compaction_keeps_files_steering_and_approval_across_reopen(tmp_path: Path) -> None:
    cli = HostCLI(tmp_path)
    root = cli.workspace
    (root / "user-note.txt").write_text("original user note\n", encoding="utf-8")
    cli.db.parent.mkdir()
    (cli.db.parent / "permissions.json").write_text(
        json.dumps({"tools": [
            {"pattern": "apply_patch", "decision": "ask"}, {"pattern": "list_files", "decision": "ask"},
            {"pattern": "verify_changes", "decision": "ask"},
        ]}), encoding="utf-8",
    )
    completion = tmp_path / "completion.json"
    completion.write_text(json.dumps({"integrate_write_children": True}), encoding="utf-8")

    def run(*args: str, code: int = 0) -> str:
        return cli.run(*args, "--thread", _THREAD, code=code)

    with _provider() as (url, requests):
        _register(cli, url)
        run("run", _PROMPT, "--model", _MODEL, "--completion-policy", str(completion),
            "--max-cost-micros", str(_ROOT_COST_LIMIT), code=2)
        controls = open_session_controls(root, thread_id=_THREAD, read_only=True)
        try:
            source, = controls.turns()
            paused = controls.result(source.turn_id)
            assert (paused.status, paused.reason) == (TurnStatus.PAUSED, "approval_required")
            approval, = paused.pending_approvals
            assert approval.call_id == "amendment"
            assert not (root / "approved.txt").exists()

            original = controls.items()
            allocation, = [item for item in original if item.kind == ItemKind.CHILD_ALLOCATION]
            child_thread = str(allocation.payload["child_thread_id"])
            child_turn = str(allocation.payload["child_root_turn_id"])
            with closing(open_session_controls(root, thread_id=child_thread, read_only=True)) as child:
                child_pause = child.result(child_turn)
                child_approval, = child_pause.pending_approvals
                assert child_pause.status is TurnStatus.PAUSED and child_approval.call_id == "inspect-note"
            summary = next(item for item in original if item.kind == ItemKind.SUMMARY)
            boundary = next(item for item in original if item.kind == ItemKind.COMPACTION_BOUNDARY)
            results = {
                item.payload["call_id"]: item for item in original if item.kind == ItemKind.TOOL_RESULT
            }
            assert summary.payload["text"] == _SUMMARY
            before_seq = results["before"].seq
            before_covered = next(item for item in original if item.kind == ItemKind.COMPACTION_BOUNDARY and
                                  item.payload["covered_from"] <= before_seq <= item.payload["covered_to"])
            assert before_seq < summary.seq < boundary.seq < results["after"].seq < approval.request_seq
            assert before_seq < before_covered.seq < approval.request_seq
            assert results["before"].payload["status"] == results["after"].payload["status"] == "ok"
            assert (root / "before.txt").read_text(encoding="utf-8") == "written before compaction\n"
            assert (root / "after.txt").read_text(encoding="utf-8") == "written after compaction\n"
            summary_index = next(index for index, request in enumerate(requests) if not request.get("tools"))
            assert any("before.txt" in _wire_messages(request) for request in requests if not request.get("tools"))
            assert _SUMMARY in _wire_messages(requests[summary_index + 1])
            assert _wire_messages(requests[summary_index + 1]).count(_RAW) == 1

            run("steer", _STEERING, "--expected-turn-id", source.turn_id)
            run("approve", source.turn_id, str(approval.request_seq), "allow")
            cursor = len(requests)
            paused_output = run("resume", source.turn_id, "--allow", approval.call_id, "--model", _MODEL, code=2)
            assert "budget exhausted (cost_micros)" in paused_output
            waiting = controls.result(source.turn_id)
            assert (waiting.status, waiting.reason) == (TurnStatus.PAUSED, "budget_exhausted")
            refused_retry_items = controls.items()
            unknown, = [item for item in refused_retry_items if item.kind == ItemKind.MODEL_BUDGET_SETTLED
                        and item.payload["outcome"] == "unknown"]
            uncertain_claim, = [item for item in refused_retry_items if item.kind == ItemKind.MODEL_BUDGET_CLAIM
                                and item.payload["claim_id"] == unknown.payload["claim_id"]]
            assert uncertain_claim.payload["purpose"] == "sampling"
            assert uncertain_claim.payload["cost_micros"] == 40_000
            settled = [item for item in refused_retry_items if item.kind == ItemKind.MODEL_BUDGET_SETTLED
                       and item.payload["outcome"] == "settled"]
            assert all(item.payload["cost_micros"] == 10 for item in settled)
            settled_cost = 10 * len(settled)
            before_extension = build_tree(
                controls.store, thread_id=_THREAD, turn_id=source.turn_id, root_limits=_BUDGET, unit_costs=_PRICES,
            )
            assert before_extension.used.cost_micros == 40_000 + settled_cost + 10
            assert before_extension.reserved.cost_micros == _CHILD_SHARE - 10
            assert exposure(before_extension).cost_micros == 40_000 + settled_cost + _CHILD_SHARE
            # The reopen may also compact. Exactly two sampling attempts reach the model.
            assert len([request for request in requests[cursor:] if request.get("tools")]) == 2
            assert _DONE in run("resume", source.turn_id, "--extend-cost-micros", "40000", "--model", _MODEL)
            assert controls.result(source.turn_id).status is TurnStatus.COMPLETED
            reopened = controls.items()
            scoped = [item for item in reopened if item.turn_id == source.turn_id]
            assert [item.payload["text"] for item in scoped if item.kind == ItemKind.USER_MESSAGE] == [_PROMPT]
            steering, = [item for item in scoped if item.kind == ItemKind.STEERING]
            decision, = [item for item in scoped if item.kind == ItemKind.APPROVAL_DECISION]
            consumed, = [item for item in scoped if item.kind == ItemKind.APPROVAL_CONSUMED]
            assert steering.seq < decision.seq < consumed.seq
            assert decision.payload["request_seq"] == consumed.payload["request_seq"] == approval.request_seq
            assert all(item in reopened for item in original)

            normal = [request for request in requests[cursor:] if request.get("tools")]
            assert len(normal) == 3
            assert all(_STEERING in _wire_messages(request) for request in normal)
            assert all(
                _SUMMARY in _wire_messages(request) and _wire_messages(request).count(_RAW) == 1 for request in normal
            )
            for request in requests:
                _assert_no_orphan_tool_result(request)
            assert (root / "approved.txt").read_text(encoding="utf-8") == "approved\n"
            assert (root / "resumed.txt").read_text(encoding="utf-8") == "written following reopen\n"
            assert (root / "user-note.txt").read_text(encoding="utf-8") == "original user note\n"
            with closing(open_session_controls(root, thread_id=child_thread, read_only=True)) as child:
                assert child.result(child_turn).pending_approvals == child_pause.pending_approvals
                cli.run("approve", child_turn, str(child_approval.request_seq), "allow", "--thread", child_thread)
                assert _CHILD_DONE in cli.run("resume", child_turn, "--allow", child_approval.call_id,
                                              "--thread", child_thread, "--model", _MODEL)
                assert child.result(child_turn).status is TurnStatus.COMPLETED
            after_extension = build_tree(
                controls.store, thread_id=_THREAD, turn_id=source.turn_id, root_limits=_BUDGET, unit_costs=_PRICES,
            )
            assert after_extension.limits.cost_micros == _ROOT_COST_LIMIT + 40_000
            assert after_extension.reserved.cost_micros == 0
            received_cost = 10 * (len(requests) - 1)
            assert after_extension.used.cost_micros == 40_000 + received_cost
            assert unknown in controls.items()
        finally:
            controls.close()

    config = cli.db.parent / "delivery_checks.json"
    config.write_text(json.dumps({"checks": {"continuity": {"command": (
        'test "$(cat before.txt)" = "written before compaction" && '
        'test "$(cat after.txt)" = "written after compaction" && '
        'test "$(cat approved.txt)" = "approved" && '
        'test "$(cat resumed.txt)" = "written following reopen" && '
        'test "$(cat user-note.txt)" = "original user note"'
    )}}}), encoding="utf-8")
    verified = json.loads(run(
        "delivery", "verify", "--check", "continuity", "--current", "--source-turn", source.turn_id, "--json", code=2,
    ))
    request, = verified["approvals"]
    run("resume", verified["turn_id"], "--allow", request["call_id"])
    controls = open_session_controls(root, thread_id=_THREAD, read_only=True)
    try:
        receipt, = [item for item in controls.items()
                    if item.turn_id == verified["turn_id"] and item.kind == ItemKind.TOOL_RESULT]
        assert receipt.payload["status"] == "ok"
        metadata = receipt.payload["metadata"]
        assert metadata["source_turn_id"] == source.turn_id and metadata["exit_code"] == 0
        assert metadata["version"] == metadata["observed_version"]
        print(json.dumps({
            "turn": source.turn_id, "summary_seq": summary.seq, "boundary_seq": boundary.seq,
            "before_seq": results["before"].seq, "after_seq": results["after"].seq,
            "steering_seq": steering.seq, "approval_request_decision_consumed": [
                approval.request_seq, decision.seq, consumed.seq,
            ],
            "model_requests": len(requests), "verified_version": metadata["version"],
        }))
    finally:
        controls.close()
