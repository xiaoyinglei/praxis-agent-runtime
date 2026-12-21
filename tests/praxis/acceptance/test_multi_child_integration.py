"""阶段4 T8 验收:真实双子工作区集成(§13"真实多子代理"行的阶段 4 子集)。

三场景(真 git repo + 真子 Session,非 mock):

① 两 write 子**并行**改相邻文件(asyncio.Barrier 钉双 child_edit 同时在飞)
   → 双 integrate apply 全成(逐次 DESTRUCTIVE 显式审批);
② 两 write 子并行改**同文件同行** → 第一个 apply 成,第二个 integrate_conflict
   且父/子工作区字节都在(整组零写);
③ apply 中途 kill 父(真 SIGKILL,``_child_integrate_turn.py`` 独立 OS 进程,
   缝 = provisioner.apply 先睡 45s):重启后 allocation 完整、子终态不被 sweep
   误伤、integrate 调用 started+非幂等 → resume(confirm=True) PAUSED/
   outcome_unknown → reconcile(ok) 收尾(T4 既有矩阵完整链);随后全新 turn
   再 integrate apply 成功——崩溃现场可解释、工作区仍可交付。

R-T8-1:子经**生产工具**改自身 worktree(write/bash;子工具按子工作区根
重构 + worktree 迁出地板私有集 host_worktrees_dir)。bash 在真实沙箱平台单独验收。``child_barrier`` 是
纯编排测试缝(只等 barrier、零写入,T6 child_hang 同先例),与 asyncio.Barrier
一起钉双子编辑**同时在飞**;编辑字节全部来自真 write/bash 管道。
子是同库真 Session、真终态 turn、真 git worktree diff——integrate 全程真实管道。
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.core.statemachine import TurnStatus
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.process_identity import in_process_group
from praxis.protocol.completion import CompletionPolicy
from praxis.protocol.floor import command_jobs_dir
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import (
    ModelEvent,
    ModelMessage,
    ModelResponse,
    ModelSettings,
    ModelToolCall,
    ModelToolCallDelta,
    Usage,
    WireRequest,
    assemble_model_events,
    collect_events,
)
from praxis.protocol.policy import NetworkPolicy, PathRule, PermissionPolicy
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolContentBlock,
    ToolDefinition,
    ToolResult,
)
from praxis.store.log import Store
from praxis.store.turns import get_turn

CHILD_SCRIPT = Path(__file__).resolve().parent / "_child_integrate_turn.py"
KILL_WINDOW_TIMEOUT = 30.0


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=True)


def _resp(content: str, calls: tuple[tuple[str, str, dict[str, Any]], ...] = ()) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=tuple(ModelToolCall(call_id=c, name=n, arguments=a) for c, n, a in calls),
        usage=Usage(input_tokens=1, output_tokens=1),
        finish_reason="tool_calls" if calls else "stop",
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "praxis-test@example.com")
    _git(root, "config", "user.name", "Praxis Test")
    (root / "a.txt").write_text("base-a\n", encoding="utf-8")
    (root / "b.txt").write_text("base-b\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "init")
    return root


class _Router:
    """标记路由(并行子不抢帧)+ PLACEHOLDER-n → 第 n 条 allocation 的真实 id。"""

    def __init__(
        self,
        default: Sequence[ModelResponse],
        holder: list[Any],
        marked: Mapping[str, Sequence[ModelResponse]],
        thread_id: str = "parent",
    ) -> None:
        self._default = ScriptedAdapter(default)
        self._marked = {m: ScriptedAdapter(frames) for m, frames in marked.items()}
        self._holder = holder
        self._thread = thread_id

    def _child_id(self, placeholder: str) -> str:
        index = int(placeholder.rsplit("-", 1)[1]) - 1
        allocations = [
            item.payload
            for item in self._holder[0].store.read_items(self._thread)
            if item.kind == ItemKind.CHILD_ALLOCATION
        ]
        return str(allocations[index]["child_thread_id"])

    def _pick(self, messages: Sequence[ModelMessage]) -> ScriptedAdapter:
        text = " ".join(message.content for message in messages)
        for marker, marked in self._marked.items():
            if marker in text:
                return marked
        return self._default

    def build_request(
        self, messages: Sequence[ModelMessage], tools: Sequence[Any], settings: ModelSettings
    ) -> WireRequest:
        return self._pick(messages).build_request(messages, tools, settings)

    async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
        async for event in self._pick(req.messages).stream(req):
            if isinstance(event, ModelToolCallDelta) and event.name_fragment in (
                "wait_subagent",
                "integrate_child_workspace",
            ):
                args = json.loads(event.arguments_fragment)
                args["child_thread_id"] = self._child_id(str(args["child_thread_id"]))
                if args.get("bundle_id") == "INSPECTED":
                    args["bundle_id"] = next(
                        item.payload["metadata"]["bundle_id"]
                        for item in reversed(self._holder[0].store.read_items(self._thread))
                        if item.kind == ItemKind.TOOL_RESULT
                        and item.payload.get("tool_name") == "integrate_child_workspace"
                        and item.payload["metadata"].get("child_thread_id") == args["child_thread_id"]
                        and item.payload["metadata"].get("action") == "inspect"
                    )
                event = replace(event, arguments_fragment=json.dumps(args))
            yield event

    async def complete(self, req: WireRequest) -> ModelResponse:
        return assemble_model_events(await collect_events(self.stream(req)))


def test_child_finishing_during_parent_answer_is_delivered_without_wait(repo: Path) -> None:
    async def scenario() -> None:
        holder: list[Any] = []
        release = asyncio.Event()
        requests: list[WireRequest] = []

        class RacingRouter(_Router):
            async def stream(self, req: WireRequest) -> AsyncIterator[ModelEvent]:
                if self._pick(req.messages) is self._default:
                    requests.append(req)
                    if len(requests) == 2:
                        # The parent sent a final request before the child answered.
                        release.set()
                        child, = _allocations(holder[0])
                        async with asyncio.timeout(5):
                            while get_turn(holder[0].store, child["child_root_turn_id"]).status != "completed":
                                await asyncio.sleep(0.01)
                else:
                    await release.wait()
                async for event in super().stream(req):
                    yield event

        router = RacingRouter(
            [_spawn("spawn", "[worker]"), _resp("stale answer"), _resp("saw child"), _resp("new task")],
            holder, {"[worker]": [_resp("CHILD_REPORT" + "x" * 3000)]},
        )
        session = open_session(repo, router, thread_id="parent", enable_subagents=True)
        holder.append(session)
        try:
            result = await session.submit("Delegate a check")
            assert result.status is TurnStatus.COMPLETED and result.output == "saw child"
            notices = [i for i in session.items() if i.kind == ItemKind.CHILD_RESULT]
            notice, = notices
            assert notice.turn_id == result.turn_id
            assert notice.payload["truncated"] is True
            assert notice.payload["workspace"] == _allocations(session)[0]["workspace"]
            assert not any(i.kind == ItemKind.STEERING for i in session.items())
            feedback, = [i for i in session.items() if i.kind == ItemKind.COMPLETION_FEEDBACK]
            assert feedback.payload["reason"] == "child_result"
            assert not any("CHILD_REPORT" in msg.content for msg in requests[1].messages)
            delivered, = [msg for msg in requests[2].messages if "CHILD_REPORT" in msg.content]
            assert "Subagent result" in delivered.content and "approval" in delivered.content
            assert (await session.submit("Unrelated question")).output == "new task"
            assert not any("CHILD_REPORT" in msg.content for msg in requests[3].messages)
        finally:
            await session.aclose()

    asyncio.run(scenario())


def _barrier_tool(barrier: asyncio.Barrier, arrivals: list[str]) -> Tool:
    """child_barrier 纯编排测试缝:只等 barrier 并记录到达,零写入。

    与 asyncio.Barrier 一起钉双子在生产编辑前同时在飞(并行承重);
    编辑本身由子的真 write/bash 工具完成(R-T8-1)。
    """

    async def run(arguments: Mapping[str, Any], exec_ctx: Any) -> ToolResult:
        await asyncio.wait_for(barrier.wait(), timeout=15)
        arrivals.append(exec_ctx.permissions.workspace)
        return ToolResult(
            tool_call_id="pending",
            tool_name="child_barrier",
            content=(ToolContentBlock(type="text", data={"text": "barrier passed"}),),
            status=ResultStatus.OK,
        )

    return Tool(
        definition=ToolDefinition(
            name="child_barrier",
            description="TEST SEAM: wait for the sibling child (orchestration only, no writes).",
            input_schema={"type": "object"},
        ),
        validate_input=lambda arguments: arguments,
        run=run,
        static_effects=frozenset(),
        resolve_use=lambda arguments: ResolvedUse(frozenset(), ()),
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=30,
        max_model_output_bytes=4_000,
    )


def _spawn(call_id: str, marker: str) -> ModelResponse:
    return _resp(
        "",
        ((call_id, "spawn_subagent", {"task": f"{marker} edit the file", "workspace_mode": "write"}),),
    )


def _wait(call_id: str, n: int) -> ModelResponse:
    return _resp("", ((call_id, "wait_subagent", {"child_thread_id": f"PLACEHOLDER-{n}", "timeout": 10}),))


def _integrate(call_id: str, n: int, action: str = "apply") -> ModelResponse:
    return _resp(
        "",
        ((call_id, "integrate_child_workspace", {
            "child_thread_id": f"PLACEHOLDER-{n}", "action": action,
            **({"bundle_id": "INSPECTED"} if action == "apply" else {}),
        }),),
    )


def _open(
    repo: Path, frames: Sequence[ModelResponse], marked: Mapping[str, Sequence[ModelResponse]], barrier_tool: Tool,
    *, policy: PermissionPolicy | None = None,
) -> Any:
    holder: list[Any] = []
    session = open_session(
        repo, _Router(frames, holder, marked),
        thread_id="parent", enable_subagents=True, extra_tools=(barrier_tool,),
        # 子的 bash 继承父网络策略(kill9 先例:默认 ask 会暂停命令网络)。
        policy=policy or PermissionPolicy(network=NetworkPolicy(decision="allow")),
    )
    holder.append(session)
    return session


async def _approve(session: Any, result: Any) -> Any:
    if result.status is TurnStatus.PAUSED and result.reason == "approval_required":
        call_id = result.pending_approvals[0].call_id
        return await session.resume(result.turn_id, approval={call_id: "allow"})
    return result


def _allocations(session: Any) -> list[Mapping[str, JsonValue]]:
    return [
        item.payload
        for item in session.store.read_items("parent")
        if item.kind == ItemKind.CHILD_ALLOCATION
    ]


def _integrate_payloads(session: Any, turn_id: str) -> list[Mapping[str, JsonValue]]:
    return [
        item.payload
        for item in session.store.read_turn_items(turn_id)
        if item.kind == ItemKind.TOOL_RESULT
        and item.payload.get("tool_name") == "integrate_child_workspace"
    ]


# ---------------------------------------------------------------------------
# ① 双子并行改相邻文件 → 双 integrate 全成
# ---------------------------------------------------------------------------


@pytest.fixture(params=[
    "write",
    pytest.param(
        "bash", marks=pytest.mark.skipif(not probe_backend().available, reason="requires native process sandbox"),
    ),
])
def second_child_editor(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _second_child_edit(editor: str, path: str) -> ModelResponse:
    if editor == "write":
        return _resp("", (("e2", "write", {"path": path, "content": "child-b\n"}),))
    return _resp("", (("e2", "bash", {"command": f"printf 'child-b\\n' > {path}"}),))


def test_two_write_children_parallel_adjacent_files_both_integrate(repo: Path, second_child_editor: str) -> None:
    async def scenario() -> None:
        barrier = asyncio.Barrier(3)
        arrivals: list[str] = []
        marked = {
            "[child-a]": [
                _resp("", (("base1", "read", {"path": "a.txt"}),)),
                _resp("", (("b1", "child_barrier", {}),)),
                _resp("", (("e1", "write", {"path": "a.txt", "content": "child-a\n"}),)),
                _resp("done a"),
            ],
            "[child-b]": [
                _resp("", (("base2", "read", {"path": "b.txt"}),)),
                _resp("", (("b2", "child_barrier", {}),)),
                _second_child_edit(second_child_editor, "b.txt"),
                _resp("done b"),
            ],
        }
        frames = [
            _spawn("s1", "[child-a]"),
            _spawn("s2", "[child-b]"),
            _resp("", (("parent-write", "write", {"path": "parent.txt", "content": "main work"}),)),
            _resp("", (("parent-ready", "child_barrier", {}),)),
            _wait("w1", 1),
            _wait("w2", 2),
            _integrate("preview-a", 1, "inspect"),
            _integrate("preview-b", 2, "inspect"),
            _integrate("ia", 1),
            _integrate("ib", 2),
            _resp("parent done"),
        ]
        session = _open(repo, frames, marked, _barrier_tool(barrier, arrivals))
        try:
            result = await session.submit("go")
            result = await _approve(session, result)
            result = await _approve(session, result)
            assert result.status is TurnStatus.COMPLETED
            assert len(set(arrivals)) == 3 and str(repo.resolve()) in arrivals
            assert (repo / "parent.txt").read_text() == "main work"
            assert [c.integration for c in result.children_summary] == ["applied", "applied"]
            allocations = _allocations(session)
            assert len(allocations) == 2
            assert all(a["workspace_mode"] == "write" for a in allocations)
            for allocation in allocations:
                turn = get_turn(session.store, str(allocation["child_root_turn_id"]))
                assert turn is not None and turn.status == "completed"
            assert [c.state for c in result.children_summary] == ["done", "done"]
            preview_a, preview_b, *payloads = _integrate_payloads(session, result.turn_id)
            assert preview_a["status"] == preview_b["status"] == "ok"
            assert [p["status"] for p in payloads] == ["ok", "ok"]
            assert payloads[0]["metadata"]["applied"] == ("a.txt",)
            assert payloads[1]["metadata"]["applied"] == ("b.txt",)
            assert (repo / "a.txt").read_text(encoding="utf-8") == "child-a\n"
            assert (repo / "b.txt").read_text(encoding="utf-8") == "child-b\n"
        finally:
            await session.aclose()

    asyncio.run(scenario())


@pytest.mark.skipif(not probe_backend().available, reason="requires native verification sandbox")
@pytest.mark.parametrize("edit_after_check", [False, True])
def test_default_check_does_not_certify_unreviewed_work_or_later_edits(repo: Path, edit_after_check: bool) -> None:
    async def scenario() -> None:
        config = repo / ".praxis" / "delivery_checks.json"
        config.parent.mkdir(exist_ok=True)
        config.write_text(json.dumps({"checks": {"combined": {"command": "test -s a.txt"}}}))
        frames = [
            _spawn("spawn", "[worker]"), _wait("wait", 1),
            _resp("", (("check", "verify_changes", {"check": "combined", "current": True}),)),
        ]
        if edit_after_check:
            frames += [_resp("", (("edit", "write", {"path": "extra.txt", "content": "new"}),))]
        frames.append(_resp("not integrated"))
        holder: list[Any] = []
        marked = {"[worker]": [
            _resp("", (("write", "write", {"path": "candidate.txt", "content": "isolated"}),)),
            _resp("candidate ready"),
        ]}
        session = open_session(repo, _Router(frames, holder, marked), thread_id="parent")
        holder.append(session)
        try:
            pending = await session.submit("Check the current tree and keep the candidate separate")
            assert [a.call_id for a in pending.pending_approvals] == ["check"]
            result = await _approve(session, pending)
            assert result.status is TurnStatus.COMPLETED
            assert result.children_summary[0].integration == "unreviewed"
            assert not (repo / "candidate.txt").exists()
            assert (Path(str(_allocations(session)[0]["workspace"])) / "candidate.txt").read_text() == "isolated"
            if edit_after_check:
                assert (repo / "extra.txt").exists()
                assert result.verification == "not_requested" and not result.verification_proof_ids
            else:
                assert result.verification == "passed" and len(result.verification_proof_ids) == 1
                assert session.result(result.turn_id, compare_workspace=True).workspace_matches_verification
                (repo / "a.txt").write_text("changed outside the session")
                assert session.result(result.turn_id, compare_workspace=True).workspace_matches_verification is False
        finally:
            await session.aclose()

    asyncio.run(scenario())


@pytest.mark.skipif(not probe_backend().available, reason="requires native verification sandbox")
def test_delivery_requires_verification_after_last_child_apply(repo: Path) -> None:
    async def scenario() -> None:
        def apply(n: int) -> ModelResponse:
            return _resp("", ((f"apply{n}", "integrate_child_workspace", {
                "child_thread_id": f"PLACEHOLDER-{n}", "action": "apply", "bundle_id": "INSPECTED",
            }),))

        def verify(n: int) -> ModelResponse:
            return _resp("", ((f"check{n}", "verify_changes", {"check": "combined", "current": True}),))

        marked = {
            f"[worker-{n}]": [
                _resp("", ((f"read{n}", "read", {"path": path}),)),
                _resp("", ((f"edit{n}", "write", {"path": path, "content": f"worker {n}\n"}),)),
                _resp("done"),
            ] for n, path in enumerate(("a.txt", "b.txt"), start=1)
        }
        frames = [
            _spawn("s1", "[worker-1]"), _spawn("s2", "[worker-2]"), _wait("w1", 1), _wait("w2", 2),
            _integrate("inspect1", 1, "inspect"), apply(1), verify(1),
            _integrate("inspect2", 2, "inspect"), apply(2), _resp("premature"),
            _integrate("cleanup", 1, "discard"), verify(2), _resp("verified"),
        ]
        holder: list[Any] = []
        session = open_session(
            repo, _Router(frames, holder, marked), thread_id="parent",
            completion_policy=CompletionPolicy(integrate_write_children=True, local_checks=("combined",)),
        )
        holder.append(session)
        try:
            config = repo / ".praxis" / "delivery_checks.json"
            config.write_text(json.dumps({"checks": {"combined": {"command": (
                'test "$(cat a.txt)" = "worker 1" && test -s b.txt && cat a.txt b.txt'
            )}}}))
            result = await session.submit("Integrate both independent edits")
            for call in ("apply1", "check1", "apply2", "cleanup", "check2"):
                assert [a.call_id for a in result.pending_approvals] == [call], result
                result = await _approve(session, result)
            items = session.store.read_turn_items(result.turn_id)
            feedback, = [i for i in items if i.kind == ItemKind.COMPLETION_FEEDBACK]
            assert "local_check_required (combined)" in feedback.payload["text"]
            assert "child_disposition_required" not in feedback.payload["text"]
            first, last = [i for i in items if i.kind == ItemKind.TOOL_RESULT
                           and i.payload["tool_name"] == "verify_changes"]
            assert first.payload["status"] == last.payload["status"] == "ok"
            assert first.payload["metadata"]["version"] != last.payload["metadata"]["version"]
            assert result.status is TurnStatus.COMPLETED and result.verification == "passed"
            assert result.verification_proof_ids == (last.item_id,)
            candidate = next(i for i in reversed(items) if i.kind == ItemKind.COMPLETION_CANDIDATE)
            # Cleaning up worker 1 must not erase evidence that it was inspected and applied.
            integration = [i.item_id for i in items if i.kind == ItemKind.TOOL_RESULT
                           and i.payload["tool_name"] == "integrate_child_workspace"]
            assert len(integration) == 5
            assert set(candidate.payload["proof_ids"]) == {last.item_id, *integration}
            assert (repo / "a.txt").read_text() == "worker 1\n"
            assert (repo / "b.txt").read_text() == "worker 2\n"
            assert not Path(str(_allocations(session)[0]["workspace"])).exists()
            preview = await session.commit_preview(result.turn_id, "praxis/combined", "Both edits")
            assert preview.changed_paths == ("a.txt", "b.txt") and preview.tree
            check = await session.verify_changes("combined", preview_id=preview.preview_id)
            assert (await _approve(session, check)).verification == "passed"
            pending = await session.commit("Both edits", "praxis/combined", expected_preview_id=preview.preview_id)
            assert pending.reason == "approval_required"
            assert (await _approve(session, pending)).status is TurnStatus.COMPLETED
            assert _git(repo, "rev-parse", "praxis/combined^{tree}").stdout.decode().strip() == preview.tree
            assert _git(repo, "rev-parse", "HEAD").stdout.decode().strip() == preview.base_sha
            assert _git(repo, "diff", "--cached", "--name-only").stdout == b""
        finally:
            await session.aclose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# ② 双子并行改同文件同行 → 第二个 conflicts,父/子字节都在
# ---------------------------------------------------------------------------


def test_two_write_children_same_line_second_conflicts_bytes_preserved(repo: Path, second_child_editor: str) -> None:
    async def scenario() -> None:
        barrier = asyncio.Barrier(2)
        arrivals: list[str] = []
        marked = {
            "[child-a]": [
                _resp("", (("base1", "read", {"path": "a.txt"}),)),
                _resp("", (("b1", "child_barrier", {}),)),
                _resp("", (("e1", "write", {"path": "a.txt", "content": "child-a\n"}),)),
                _resp("done a"),
            ],
            "[child-b]": [
                _resp("", (("base2", "read", {"path": "a.txt"}),)),
                _resp("", (("b2", "child_barrier", {}),)),
                _second_child_edit(second_child_editor, "a.txt"),
                _resp("done b"),
            ],
        }
        frames = [
            _spawn("s1", "[child-a]"),
            _spawn("s2", "[child-b]"),
            _wait("w1", 1),
            _wait("w2", 2),
            _integrate("preview-a", 1, "inspect"),
            _integrate("preview-b", 2, "inspect"),
            _integrate("ia", 1),
            _integrate("ib", 2),
            _resp("parent done"),
        ]
        session = _open(repo, frames, marked, _barrier_tool(barrier, arrivals))
        try:
            result = await session.submit("go")
            result = await _approve(session, result)
            result = await _approve(session, result)
            assert result.status is TurnStatus.COMPLETED
            assert len(arrivals) == 2
            preview_a, preview_b, *payloads = _integrate_payloads(session, result.turn_id)
            assert preview_a["status"] == preview_b["status"] == "ok"
            assert payloads[0]["status"] == "ok"
            assert payloads[0]["metadata"]["applied"] == ("a.txt",)
            assert payloads[1]["status"] == "error"
            assert payloads[1]["error_code"] == "integrate_conflict"
            assert payloads[1]["metadata"]["conflicts"] == ("a.txt",)
            assert payloads[1]["metadata"]["applied"] == ()
            allocations = _allocations(session)
            ws_a = Path(str(allocations[0]["workspace"]))
            ws_b = Path(str(allocations[1]["workspace"]))
            # 父 = 第一个子的字节;第二个子快照字节原样保留(双方都在)。
            assert (repo / "a.txt").read_text(encoding="utf-8") == "child-a\n"
            assert (ws_a / "a.txt").read_text(encoding="utf-8") == "child-a\n"
            assert (ws_b / "a.txt").read_text(encoding="utf-8") == "child-b\n"
            assert (repo / "b.txt").read_text(encoding="utf-8") == "base-b\n"
        finally:
            await session.aclose()

    asyncio.run(scenario())


def test_inspect_applies_parent_path_policy_without_running_git_helpers(repo: Path) -> None:
    (repo / ".gitattributes").write_text("a.txt filter=probe diff=probe\n", encoding="utf-8")
    (repo / "refresh.txt").write_text("unchanged\n", encoding="utf-8")
    (repo / "nested").mkdir()
    (repo / "nested/tracked.txt").write_text("original nested content\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "tracked files for inspect")

    async def scenario() -> None:
        session = _open(
            repo,
            [_spawn("spawn", "[child-a]"), _wait("wait", 1), _resp("prepared"),
             _integrate("inspect", 1, "inspect"), _resp("inspected")],
            {"[child-a]": [_resp("child done")]},
            _barrier_tool(asyncio.Barrier(2), []),
            policy=PermissionPolicy(filesystem=(
                PathRule(path="b.txt", access="deny"),
                PathRule(path="private", access="deny"),
            )),
        )
        try:
            ready = await session.submit("Prepare a child for inspection")
            assert ready.status is TurnStatus.COMPLETED
            allocation, = _allocations(session)
            workspace = Path(str(allocation["workspace"]))
            index_path = _git(workspace, "rev-parse", "--path-format=absolute", "--git-path", "index")
            index = Path(os.fsdecode(index_path.stdout.strip()))
            index_before = index.read_bytes(), index.stat().st_mtime_ns
            (workspace / "a.txt").write_text("allowed changed content\n", encoding="utf-8")
            (workspace / "b.txt").write_text("denied tracked content\n", encoding="utf-8")
            (workspace / "private").mkdir()
            (workspace / "private/untracked.txt").write_text("denied untracked content\n", encoding="utf-8")
            (workspace / "visible.txt").write_text("allowed untracked content\n", encoding="utf-8")
            (workspace / "alias.txt").symlink_to("private/untracked.txt")
            (workspace / "private/subdirectory").mkdir()
            (workspace / "pivot").symlink_to("private/subdirectory", target_is_directory=True)
            (workspace / "dotdot-alias.txt").symlink_to("pivot/../untracked.txt")
            (workspace / "nested").rename(repo.parent / "old-nested")
            external = repo.parent / "external"
            external.mkdir()
            (external / "tracked.txt").write_text("outside content\n", encoding="utf-8")
            (workspace / "nested").symlink_to(external, target_is_directory=True)
            os.utime(workspace / "refresh.txt", (1, 1))
            helper_log = repo.parent / "git-helper-log"
            helper = repo.parent / "git-helper"
            helper.write_text(
                "#!/bin/sh\n"
                f'printf "%s\\n" "$1" >> "{helper_log}"\n'
                'case "$1" in clean) cat ;; textconv) cat "$2" ;; esac\n',
                encoding="utf-8",
            )
            helper.chmod(0o700)
            for key, mode in (
                ("core.fsmonitor", "fsmonitor"),
                ("filter.probe.clean", "clean"),
                ("diff.probe.textconv", "textconv"),
            ):
                _git(repo, "config", key, f"{helper} {mode}")

            inspected = await session.submit("Inspect the child changes")
            assert inspected.status is TurnStatus.COMPLETED
            result, = _integrate_payloads(session, inspected.turn_id)
            assert result["status"] == "ok"
            assert "allowed changed content" in str(result)
            assert "visible.txt" in result["metadata"]["paths"]
            for value in (
                "denied tracked content", "denied untracked content", "b.txt", "private/",
                "alias.txt", "pivot", "dotdot-alias.txt", "nested/tracked.txt", str(external), "outside content",
            ):
                assert value not in str(result)
            assert not helper_log.exists()
            assert (index.read_bytes(), index.stat().st_mtime_ns) == index_before
        finally:
            await session.aclose()

    asyncio.run(scenario())


def test_inspect_renderer_rejects_inconsistent_ancestor_without_writing_live_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.adapters.workspaces.git import _write_inspection_file

    scratch = tmp_path / "scratch"
    live = tmp_path / "child"
    scratch.mkdir()
    live.mkdir()
    _write_inspection_file(scratch, Path("parent"), ("120000", os.fsencode(live)))
    write_bytes = Path.write_bytes

    def write_within_scratch(path: Path, data: bytes) -> int:
        assert path.resolve().is_relative_to(scratch), "renderer attempted to write outside its scratch directory"
        return write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", write_within_scratch)
    with pytest.raises(OSError):
        _write_inspection_file(scratch, Path("parent/item.txt"), ("100644", b"snapshot"))
    assert list(live.iterdir()) == []


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("action", ["apply", "discard"])
def test_writing_command_blocks_consuming_a_terminal_child_workspace(repo: Path, action: str) -> None:
    async def scenario() -> None:
        frames = [
            _spawn("spawn", "[child-a]"),
            _wait("wait", 1),
            _integrate("inspect", 1, "inspect"),
            _integrate("consume", 1, action),
            _resp("parent done"),
        ]
        marked = {
            "[child-a]": [
                _resp("", (("command", "bash", {
                    "command": "touch marker.txt; sleep 30",
                    "yield_time_seconds": 0.2,
                }),)),
                _resp("child done"),
            ],
        }
        session = _open(repo, frames, marked, _barrier_tool(asyncio.Barrier(2), []))
        registration: tuple[int, int, str] | None = None
        try:
            paused = await session.submit("Inspect and consume the child worktree")
            assert paused.status is TurnStatus.PAUSED
            assert [approval.call_id for approval in paused.pending_approvals] == ["consume"]
            allocation, = _allocations(session)
            workspace = Path(str(allocation["workspace"]))
            child_items = session.store.read_turn_items(str(allocation["child_root_turn_id"]))
            command = next(item for item in child_items if item.kind == ItemKind.TOOL_RESULT)
            session_id = command.payload["metadata"]["session_id"]
            marker = json.loads((command_jobs_dir() / f"{session_id}.json").read_bytes())
            registration = marker["anchor_pid"], marker["pgid"], marker["anchor_birth"]
            assert in_process_group(*registration)
            assert (workspace / "marker.txt").is_file()
            result = await session.resume(paused.turn_id, approval={"consume": "allow"})
            statuses = _integrate_payloads(session, result.turn_id)
            assert statuses[0]["status"] == "ok"
            assert statuses[1]["error_code"] == "child_still_active"
            assert not (repo / "marker.txt").exists()
            assert (workspace / "marker.txt").is_file()
            assert in_process_group(*registration)
        finally:
            if registration is not None and in_process_group(*registration):
                os.killpg(registration[1], signal.SIGKILL)
            await session.aclose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# ③ apply 中途 kill 父(真 SIGKILL)→ outcome_unknown → reconcile 完整链
# ---------------------------------------------------------------------------


def _spec(response: ModelResponse) -> dict[str, Any]:
    return {
        "content": response.content,
        "tool_calls": [
            {"call_id": c.call_id, "name": c.name, "arguments": dict(c.arguments)}
            for c in response.tool_calls
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "finish_reason": response.finish_reason,
    }


def _calls(items: Sequence[Item], call_id: str) -> list[Item]:
    return [i for i in items if i.kind == ItemKind.TOOL_CALL and i.payload.get("call_id") == call_id]


def _results(items: Sequence[Item], call_id: str) -> list[Item]:
    return [i for i in items if i.kind == ItemKind.TOOL_RESULT and i.payload.get("call_id") == call_id]


def test_kill9_mid_integrate_apply_reconcile_chain(repo: Path, tmp_path: Path) -> None:
    thread_id = "accept-kill9-integrate"
    scripts = {
        "parent": [
            _spec(_spawn("s1", "[kill-child]")),
            _spec(_wait("w1", 1)),
            _spec(_integrate("review", 1, "inspect")),
            _spec(_integrate("ci1", 1)),
            _spec(_resp("parent done")),
        ],
        "child": [
            _spec(_resp("", (("base1", "read", {"path": "a.txt"}),))),
            _spec(_resp("", (("e1", "write", {"path": "a.txt", "content": "child-killed\n"}),))),
            _spec(_resp("child done")),
        ],
    }
    script_path = tmp_path / "scripts.json"
    script_path.write_text(json.dumps(scripts), encoding="utf-8")
    # 父测试先开 Store 轮询:.praxis 目录必须先于 driver 建库存在。
    (repo / ".praxis").mkdir(exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, str(CHILD_SCRIPT), str(repo), str(script_path), thread_id],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    store = Store(repo / ".praxis" / "praxis.sqlite")
    child_ws: Path | None = None
    try:
        deadline = time.monotonic() + KILL_WINDOW_TIMEOUT
        while True:
            rc = proc.poll()
            if rc is not None:
                stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                stdout = proc.stdout.read().decode(errors="replace") if proc.stdout else ""
                pytest.fail(
                    f"driver exited before kill window (rc={rc}): {stderr[-2000:]} {stdout[-500:]}"
                )
            items = store.read_items(thread_id)
            allocations = [i.payload for i in items if i.kind == ItemKind.CHILD_ALLOCATION]
            if allocations and _calls(items, "ci1"):
                child_root = str(allocations[0]["child_root_turn_id"])
                child_turn = get_turn(store, child_root)
                child_ws = Path(str(allocations[0]["workspace"]))
                if (
                    child_turn is not None
                    and child_turn.status == "completed"
                    and (child_ws / "a.txt").exists()
                ):
                    break
            if time.monotonic() > deadline:
                pytest.fail("timeout waiting for integrate tool_call + terminal child")
            time.sleep(0.02)
        turn_id = str(_calls(items, "ci1")[0].turn_id)
        assert _results(items, "ci1") == []
        assert _calls(items, "ci1")[0].payload.get("idempotent") is False
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        assert proc.returncode == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        store.close()

    assert child_ws is not None
    # kill 落在缝内(真实 apply 之前):父仓字节未动,子工作产物已在。
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base-a\n"
    assert (child_ws / "a.txt").read_text(encoding="utf-8") == "child-killed\n"

    # sweep-on-open:父 turn interrupted;子终态不被误伤;allocation 完整。
    async def _open_and_check() -> str:
        session = open_session(repo, ScriptedAdapter([]), thread_id=thread_id)
        try:
            parent_status = session.status(turn_id).status
            allocations = [
                i.payload
                for i in session.store.read_items(thread_id)
                if i.kind == ItemKind.CHILD_ALLOCATION
            ]
            assert len(allocations) == 1
            child_turn = get_turn(session.store, str(allocations[0]["child_root_turn_id"]))
            assert child_turn is not None and child_turn.status == "completed"
            assert Path(str(allocations[0]["workspace"])).is_dir()
            return parent_status
        finally:
            session.close()

    assert asyncio.run(_open_and_check()) == "interrupted"

    # resume(confirm=True):started+非幂等 → PAUSED/outcome_unknown,绝不自动重放。
    async def _resume_confirm() -> Any:
        session = open_session(repo, ScriptedAdapter([]), thread_id=thread_id)
        try:
            return await session.resume(turn_id, confirm=True)
        finally:
            session.close()

    r1 = asyncio.run(_resume_confirm())
    assert r1.status is TurnStatus.PAUSED
    assert r1.reason == "outcome_unknown"
    assert r1.unknown_calls == ("ci1",)

    # 人工 reconcile ok → 剧本收尾(T4 矩阵;全新 Session,空剧本防重放)。
    async def _reconcile() -> Any:
        session = open_session(repo, ScriptedAdapter([_resp("parent done")]), thread_id=thread_id)
        try:
            return await session.resume(turn_id, reconcile={"ci1": "ok"})
        finally:
            session.close()

    r2 = asyncio.run(_reconcile())
    assert r2.status is TurnStatus.COMPLETED
    assert r2.output == "parent done"
    assert r2.unknown_calls == ()

    store2 = Store(repo / ".praxis" / "praxis.sqlite")
    try:
        items = store2.read_items(thread_id)
        assert len(_calls(items, "ci1")) == 1  # integrate 从未第二次执行
        assert [r.payload.get("status") for r in _results(items, "ci1")] == ["outcome_unknown", "ok"]
        marks = [
            i for i in items
            if i.kind == ItemKind.TURN_STATUS and i.payload.get("to") == "interrupted"
        ]
        assert len(marks) == 1
        assert marks[0].payload.get("reason") == "executor_process_died"
        assert marks[0].payload.get("from") == "running"
    finally:
        store2.close()
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base-a\n"

    # 崩溃现场可解释的最终证明:全新 turn 再 integrate apply + discard 全成。
    async def _fresh_integrate() -> None:
        holder: list[Any] = []
        frames = [_integrate("ci2", 1), _integrate("ci3", 1, action="discard"), _resp("done")]
        session = open_session(
            repo, _Router(frames, holder, {}, thread_id), thread_id=thread_id, enable_subagents=True
        )
        holder.append(session)
        try:
            result = await session.submit("integrate after recovery")
            result = await _approve(session, result)
            result = await _approve(session, result)
            assert result.status is TurnStatus.COMPLETED
            payloads = _integrate_payloads(session, result.turn_id)
            assert payloads[0]["status"] == "ok"
            assert payloads[0]["metadata"]["applied"] == ("a.txt",)
            assert payloads[1]["status"] == "ok"
            assert not child_ws.exists()
        finally:
            await session.aclose()

    asyncio.run(_fresh_integrate())
    assert (repo / "a.txt").read_text(encoding="utf-8") == "child-killed\n"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
