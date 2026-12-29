"""Real process and loopback provider evidence for durable budget admission."""

from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from sqlite3 import Connection
from typing import Any

import httpx
import pytest

from praxis.adapters.models.openai_compat import OpenAICompatAdapter
from praxis.core.budget import BudgetNode, BudgetTracker, build_tree, exposure
from praxis.core.events import EventBus
from praxis.core.locks import thread_execution_lock
from praxis.interfaces.sdk import bind_model, open_session, open_session_controls
from praxis.protocol.agents import CHILD_ASSEMBLY_KEY, ROOT_WORKSPACE_KEY, child_assembly_payload
from praxis.protocol.budget import Limits, allocation_payload
from praxis.protocol.events import Event, ModelResponseReceived
from praxis.protocol.items import ItemKind
from praxis.protocol.models import (
    CostMicros,
    ModelEvent,
    ModelMessage,
    ModelSettings,
    ModelSpec,
    ModelStreamFinished,
    Usage,
    WireRequest,
    usage_payload,
)
from praxis.protocol.session import SessionOptions
from praxis.protocol.tools import ToolDefinition
from praxis.store.log import ItemEntry, Store, append_items_tx
from praxis.store.turns import create_turn_tx, list_turns

_PRICES = CostMicros(output_per_1m=1_000_000)
_FAMILY_LIMIT = Limits(cost_micros=120)
_SIBLINGS = ("first-child", "second-child")


def _cli(workspace: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(Path(sys.executable).with_name("praxis")), *arguments, "--workspace", str(workspace)],
        capture_output=True, text=True, timeout=20, check=False,
    )


def test_public_cli_pauses_on_scripted_usage_and_extends_same_turn(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    usage = {"input_tokens": 5, "output_tokens": 5}
    frames = [
        {
            "content": "",
            "usage": usage,
            "tool_calls": [
                {
                    "type": "tool_call",
                    "call_id": f"list-{index}",
                    "name": "list_files",
                    "input": {},
                }
            ],
        }
        for index in (1, 2)
    ]
    finish = {"content": "done after extension", "usage": usage}
    script = tmp_path / "script.json"
    script.write_text(json.dumps([*frames, finish]), encoding="utf-8")
    run = _cli(workspace, "run", "List the files twice, then finish.", "--max-tokens", "22", "--scripted", str(script))
    assert run.returncode == 2, run.stdout + run.stderr
    assert "budget_exhausted" in run.stdout
    store = Store(workspace / ".praxis" / "praxis.sqlite")
    try:
        (turn,) = list_turns(store)
        assert turn.status == "paused"
        assert [item.payload["usage"]["input_tokens"] for item in store.read_turn_items(turn.turn_id)
                if item.kind == ItemKind.MODEL_RESPONSE] == [5, 5]
        script.write_text(json.dumps([finish]), encoding="utf-8")
        resume = _cli(workspace, "resume", turn.turn_id, "--extend-tokens", "30", "--scripted", str(script))
        assert resume.returncode == 0, resume.stdout + resume.stderr
        assert "done after extension" in resume.stdout
        (completed,) = list_turns(store)
        assert completed.turn_id == turn.turn_id and completed.status == "completed"
        node = build_tree(store, thread_id=turn.thread_id, turn_id=turn.turn_id,
                          root_limits=Limits(tokens=22), unit_costs=None)
        assert node.used.tokens == 30 and node.limits.tokens == 52
    finally:
        store.close()


@contextmanager
def _provider(
    *, status: int = 200, output_tokens: int = 1, release: threading.Event | None = None,
    redirect_location: str | None = None,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if release is not None and not release.wait(timeout=20):
                return
            if len(requests) == 1 and status != 200:
                self._reply(status, json.dumps({"error": {"message": "No billing receipt"}}).encode())
                return
            frame: dict[str, Any] = {
                "id": "local-response", "object": "chat.completion.chunk", "created": 0, "model": "budget-local",
            }
            frames = [
                {**frame, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                {**frame, "choices": [], "usage": {
                    "prompt_tokens": 5, "completion_tokens": output_tokens, "total_tokens": 5 + output_tokens,
                }},
            ]
            body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in frames) + "data: [DONE]\n\n"
            self._reply(200, body.encode(), "text/event-stream")

        def _reply(self, code: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(code)
            if code == 307 and redirect_location is not None:
                self.send_header("Location", redirect_location)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The crash-window test kills the real client while the provider has the request.

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        if release is not None:
            release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_retry_cannot_spend_unknown_first_attempt_capacity(tmp_path: Path) -> None:
    budget = Limits(cost_micros=100)

    async def run(url: str) -> tuple[str, str, int]:
        spec = ModelSpec(model_id="budget-local", base_url=url, max_output_tokens=60, cost=_PRICES)
        async with httpx.AsyncClient(trust_env=False) as client:
            adapter = OpenAICompatAdapter(spec, api_key="offline-fixture", http_client=client)
            session = open_session(
                tmp_path, adapter, options=SessionOptions(budget=budget), tools=()
            )
            try:
                result = await session.submit("A provider error may already have incurred a charge.")
                return result.status.value, result.reason, build_tree(
                    session.store, thread_id=session.thread_id, turn_id=result.turn_id,
                    root_limits=budget, unit_costs=_PRICES,
                ).used.cost_micros
            finally:
                await session.aclose()

    with _provider(status=500) as (url, requests):
        result = asyncio.run(run(url))
    assert len(requests) == 1, f"unexpected actual provider attempts: {len(requests)}; result={result}"
    assert requests[0].get("max_tokens", requests[0].get("max_completion_tokens")) == 60
    assert result[:2] == ("paused", "budget_exhausted")
    # A retryable 500 with an accepted request body and no usage receipt is an unknown cost.
    assert result[2] == 60


def test_default_openai_model_keeps_redirected_post_charge_without_following(tmp_path: Path) -> None:
    budget = Limits(cost_micros=60)

    async def run(url: str) -> None:
        spec = ModelSpec(model_id="budget-local", base_url=url, max_output_tokens=60, cost=_PRICES)
        adapter = OpenAICompatAdapter(spec, api_key="offline-fixture")
        session = open_session(
            tmp_path, adapter, options=SessionOptions(budget=budget), tools=()
        )
        try:
            result = await session.submit("A redirect cannot repeat this paid request.")
            assert result.status.value == "interrupted"
            items = session.store.read_turn_items(result.turn_id)
            (receipt,) = [item for item in items if item.kind == ItemKind.MODEL_BUDGET_SETTLED]
            assert receipt.payload["outcome"] == "unknown"
            assert build_tree(session.store, thread_id=session.thread_id, turn_id=result.turn_id,
                              root_limits=budget, unit_costs=_PRICES).used.cost_micros == 60
        finally:
            await session.aclose()

    with _provider(status=307, redirect_location="/another-chat-endpoint") as (url, requests):
        asyncio.run(run(url))
    assert len(requests) == 1


def test_compaction_and_continuation_share_actual_cost_allowance(tmp_path: Path) -> None:
    limit = Limits(cost_micros=60)

    async def run(url: str) -> tuple[str, str, tuple[int, int], int]:
        spec = ModelSpec(model_id="budget-local", base_url=url, max_output_tokens=60, cost=_PRICES)
        async with httpx.AsyncClient(trust_env=False) as client:
            adapter = OpenAICompatAdapter(spec, api_key="offline-fixture", http_client=client)
            model = replace(
                bind_model(adapter),
                compact_limit_tokens=1,
                measure_tokens=lambda req: sum(len(m.content or "") for m in req.messages),
            )
            assert model.summary_max_output_tokens == 60
            session = open_session(tmp_path, model, options=SessionOptions(budget=limit), tools=())
            try:
                entries = []
                for _ in range(10):
                    entries.extend((
                        ItemEntry(ItemKind.USER_MESSAGE, {"text": "Historical user input."}),
                        ItemEntry(ItemKind.MODEL_RESPONSE, {
                            "content": "Historical response. " * 40, "tool_calls": [], "usage": usage_payload(Usage(0, 0)),
                        }),
                    ))
                session.store.append_items(session.thread_id, None, entries)
                result = await session.submit("Carry on with the prior work.")
                items = session.store.read_turn_items(result.turn_id)
                persisted = (sum(item.kind == ItemKind.SUMMARY for item in items),
                             sum(item.kind == ItemKind.MODEL_RESPONSE for item in items))
                usage = build_tree(session.store, thread_id=session.thread_id, turn_id=result.turn_id,
                                   root_limits=limit, unit_costs=_PRICES).used.cost_micros
                return result.status.value, result.reason, persisted, usage
            finally:
                await session.aclose()

    with _provider(output_tokens=19) as (url, requests):
        result = asyncio.run(run(url))
    assert len(requests) == 1, f"compaction and continuation dispatched {len(requests)} requests; result={result}"
    assert result == ("paused", "budget_exhausted", (1, 0), 19)


def _wait_for(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 15
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("budget contention barrier did not open")
        time.sleep(0.01)


def _seed_sibling_turns(workspace: Path, db_path: Path) -> None:
    store = Store(db_path)
    try:
        for thread in ("root", *_SIBLINGS):
            store.ensure_thread(thread)

        def initialize(conn: Connection) -> None:
            create_turn_tx(conn, thread_id="root", turn_id="root-turn", binding={
                ROOT_WORKSPACE_KEY: str(workspace), "budget": {"cost_micros": 120},
            })
            for thread in _SIBLINGS:
                turn = f"{thread}-turn"
                payload = allocation_payload(
                    allocation_id=f"{thread}-allocation", parent_turn_id="root-turn",
                    child_thread_id=thread, child_root_turn_id=turn, workspace_mode="read_only",
                    workspace=str(workspace), grant=Limits(cost_micros=40), requested=Limits(cost_micros=40),
                    source="model",
                )
                append_items_tx(conn, "root", "root-turn", [ItemEntry(ItemKind.CHILD_ALLOCATION, payload)])
                create_turn_tx(conn, thread_id=thread, turn_id=turn, binding={
                    CHILD_ASSEMBLY_KEY: child_assembly_payload(
                        workspace_mode="read_only", workspace=str(workspace), parent_db_path=str(db_path),
                        parent_workspace=str(workspace),
                    ),
                    "parent_turn_id": "root-turn", "root_turn_id": turn, "depth": 1,
                    "budget": {"cost_micros": 40},
                })
                append_items_tx(conn, thread, turn, [
                    ItemEntry(ItemKind.USER_MESSAGE, {"text": "Use the available cost allowance."}),
                    ItemEntry(ItemKind.BUDGET_EXTENSION, {"limits_delta": {"cost_micros": 40}}),
                ])

        store.transact(initialize)
    finally:
        store.close()


@pytest.mark.parametrize("change", ["sibling-usage", "grandchild-allocation"])
def test_family_snapshot_rejects_stale_admission_after_other_writer_appends(tmp_path: Path, change: str) -> None:
    workspace = tmp_path.resolve()
    db_path = workspace / ".praxis" / "praxis.sqlite"
    db_path.parent.mkdir()
    _seed_sibling_turns(workspace, db_path)
    sibling = _SIBLINGS[0]
    sibling_turn = f"{sibling}-turn"
    other = Store(db_path)

    def add_usage(tokens: int) -> None:
        other.append_items(sibling, sibling_turn, [ItemEntry(ItemKind.MODEL_RESPONSE, {
            "content": "sibling receipt", "tool_calls": [], "usage": usage_payload(Usage(0, tokens)),
        })])

    def append_competing_facts() -> None:
        if change == "sibling-usage":
            add_usage(60)
            return

        def allocate_grandchild(conn: Connection) -> None:
            create_turn_tx(conn, thread_id="grandchild", turn_id="grandchild-turn", binding={
                "parent_turn_id": sibling_turn, "root_turn_id": "grandchild-turn", "depth": 2,
                "budget": {"cost_micros": 25},
            })
            payload = allocation_payload(
                allocation_id="grandchild-allocation", parent_turn_id=sibling_turn,
                child_thread_id="grandchild", child_root_turn_id="grandchild-turn", workspace_mode="read_only",
                workspace=str(workspace), grant=Limits(cost_micros=25), requested=Limits(cost_micros=25),
                source="model",
            )
            append_items_tx(conn, sibling, sibling_turn, [ItemEntry(ItemKind.CHILD_ALLOCATION, payload)])

        other.ensure_thread("grandchild")
        other.transact(allocate_grandchild)

    observed = []
    refresh = BudgetTracker.refresh

    def refresh_then_concurrent_writer(tracker: BudgetTracker) -> BudgetNode:
        node = refresh(tracker)
        if not observed:
            observed.append(exposure(node).cost_micros)
            append_competing_facts()
        return node

    async def run(url: str) -> tuple[str, str]:
        spec = ModelSpec(model_id="budget-local", base_url=url, max_output_tokens=40, cost=_PRICES)
        async with httpx.AsyncClient(trust_env=False) as client:
            adapter = OpenAICompatAdapter(spec, api_key="offline-fixture", http_client=client)
            session = open_session(
                workspace, adapter, thread_id="root",
                options=SessionOptions(budget=_FAMILY_LIMIT), tools=(), role="job",
            )
            try:
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(BudgetTracker, "refresh", refresh_then_concurrent_writer)
                    with session.claim_execution("root-turn") as ownership:
                        result = await session.drive_owned("root-turn", ownership)
                return result.status.value, result.reason
            finally:
                await session.aclose()

    try:
        if change == "grandchild-allocation":
            add_usage(30)
        with _provider() as (url, requests):
            result = asyncio.run(run(url))
        assert observed == [80], "the competing writer must commit after a still-admissible snapshot"
        assert not requests, f"stale family snapshot allowed an actual POST: {result}"
        assert result == ("paused", "budget_exhausted")
    finally:
        other.close()


class _BarrierAdapter(OpenAICompatAdapter):
    def __init__(self, url: str, client: httpx.AsyncClient, barrier: Path, thread: str, phase: str) -> None:
        super().__init__(
            ModelSpec(model_id="budget-local", base_url=url, max_output_tokens=80, cost=_PRICES),
            api_key="offline-fixture", http_client=client,
        )
        self._barrier = barrier
        self._thread = thread
        self._phase = phase

    def build_request(
        self, messages: Sequence[ModelMessage], tools: Sequence[ToolDefinition], settings: ModelSettings,
    ) -> WireRequest:
        request = super().build_request(messages, tools, settings)
        if self._phase in ("start", "request") and messages and not (self._barrier / "go").exists():
            (self._barrier / self._thread).touch()
            _wait_for((self._barrier / "go").exists)
        return request

    async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
        async for event in super().stream(req):
            if self._phase == "received" and isinstance(event, ModelStreamFinished):
                (self._barrier / self._thread).touch()
                _wait_for((self._barrier / "go").exists)
            yield event


async def _drive_sibling(workspace: Path, barrier: Path, thread: str, url: str, phase: str = "start") -> None:
    turn = f"{thread}-turn"
    async with httpx.AsyncClient(trust_env=False) as client:
        session = open_session(
            workspace, _BarrierAdapter(url, client, barrier, thread, phase),
            thread_id=thread, resume_turn_id=turn, role="job", tools=(),
        )
        try:
            original_emit = EventBus.emit

            def emit_with_barrier(bus: EventBus, event: Event) -> None:
                if isinstance(event, ModelResponseReceived):
                    (barrier / thread).touch()
                    _wait_for((barrier / "go").exists)
                original_emit(bus, event)

            with pytest.MonkeyPatch.context() as patch:
                if phase == "reserved":
                    mark_dispatched = BudgetTracker.mark_model_dispatched

                    def pause_before_dispatch(tracker: BudgetTracker, claim_id: str, epoch: int) -> None:
                        (barrier / thread).touch()
                        _wait_for((barrier / "go").exists)
                        mark_dispatched(tracker, claim_id, epoch)

                    patch.setattr(BudgetTracker, "mark_model_dispatched", pause_before_dispatch)
                if phase == "committed":
                    patch.setattr(EventBus, "emit", emit_with_barrier)
                with session.claim_execution(turn) as ownership:
                    result = await session.drive_owned(turn, ownership)
            print(json.dumps({"status": result.status.value, "reason": result.reason, "turn_id": result.turn_id}))
        finally:
            await session.aclose()


def test_sibling_processes_compete_for_one_remaining_parent_share(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace = workspace.resolve()
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    db_path = workspace / ".praxis" / "praxis.sqlite"
    db_path.parent.mkdir()
    _seed_sibling_turns(workspace, db_path)

    workers: list[subprocess.Popen[str]] = []
    with _provider(output_tokens=80) as (url, requests):
        try:
            for thread in _SIBLINGS:
                workers.append(subprocess.Popen(
                    [sys.executable, __file__, str(workspace), str(barrier), thread, url],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ))
            _wait_for(lambda: all((barrier / thread).exists() for thread in _SIBLINGS)
                      or any(worker.poll() is not None for worker in workers))
            (barrier / "go").touch()
            results = []
            for worker in workers:
                stdout, stderr = worker.communicate(timeout=15)
                assert worker.returncode == 0, stderr
                results.append(json.loads(stdout))
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.communicate(timeout=5)

    assert len(requests) == 1, f"unexpected actual provider attempts: {len(requests)}; results={results}"
    assert {row["turn_id"] for row in results} == {f"{thread}-turn" for thread in _SIBLINGS}
    assert {(row["status"], row["reason"]) for row in results} == {
        ("completed", "model_finished"), ("paused", "budget_exhausted"),
    }
    reopened = Store(db_path)
    try:
        node = build_tree(reopened, thread_id="root", turn_id="root-turn",
                          root_limits=_FAMILY_LIMIT, unit_costs=_PRICES)
        assert node.used.cost_micros == 80
        assert node.reserved.cost_micros == 40
        assert exposure(node).cost_micros == 120
    finally:
        reopened.close()


@pytest.mark.parametrize(
    ("phase", "charged", "post_count", "response_count"),
    [
        ("request", 0, 0, 0),
        ("reserved", 0, 0, 0),
        ("wire", 80, 1, 0),
        ("received", 80, 1, 0),
        ("committed", 19, 1, 1),
    ],
)
def test_sigkill_reopens_with_precise_model_charge(
    tmp_path: Path, phase: str, charged: int, post_count: int, response_count: int,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace = workspace.resolve()
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    db_path = workspace / ".praxis" / "praxis.sqlite"
    db_path.parent.mkdir()
    _seed_sibling_turns(workspace, db_path)
    (thread, unused_sibling) = _SIBLINGS
    turn = f"{thread}-turn"
    release = threading.Event() if phase == "wire" else None
    with (
        _provider(output_tokens=19, release=release) as (url, requests),
        thread_execution_lock(workspace, "root"),
        thread_execution_lock(workspace, unused_sibling),
    ):
        worker = subprocess.Popen(
            [sys.executable, __file__, str(workspace), str(barrier), thread, url, phase],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            def at_barrier() -> bool:
                return bool(requests) if phase == "wire" else (barrier / thread).exists()

            _wait_for(lambda: at_barrier() or worker.poll() is not None)
            assert worker.poll() is None, worker.communicate(timeout=5)
            assert at_barrier()
            worker.kill()
            assert worker.wait(timeout=5) == -signal.SIGKILL
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.communicate(timeout=5)
        assert len(requests) == post_count
        if phase == "reserved":
            raw = Store(db_path)
            try:
                items = raw.read_turn_items(turn)
                (claim,) = [item for item in items if item.kind == ItemKind.MODEL_BUDGET_CLAIM]
                assert claim.payload["cost_micros"] == 80
                assert not any(item.kind == ItemKind.MODEL_BUDGET_DISPATCH for item in items)
                before_recovery = build_tree(raw, thread_id="root", turn_id="root-turn",
                                             root_limits=_FAMILY_LIMIT, unit_costs=_PRICES)
                assert before_recovery.used.cost_micros == 80
            finally:
                raw.close()

        controls = open_session_controls(workspace, thread_id=thread)
        try:
            assert controls.recover_interrupted() == [turn]
            assert controls.status(turn).status == "interrupted"
            assert sum(item.kind == ItemKind.MODEL_RESPONSE for item in controls.items()) == response_count
            node = build_tree(controls.store, thread_id="root", turn_id="root-turn",
                              root_limits=_FAMILY_LIMIT, unit_costs=_PRICES)
            assert node.used.cost_micros == charged
        finally:
            controls.close()


if __name__ == "__main__":
    asyncio.run(_drive_sibling(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]))
