"""Public SDK, real PDF parsing, durable projections and deny-all worker probes."""

import asyncio
import hashlib
import json
import socket
import sqlite3
from contextlib import closing

import pytest

from praxis import SessionOptions, ToolCall, ToolError, ToolResult, open_session
from praxis.adapters.mcp.output import normalize_mcp_output
from praxis.adapters.models.base import to_openai_messages
from praxis.core.context import to_messages
from praxis.protocol.json import canonical_json
from praxis.store.log import Store
from praxis.store.verify import verify_store
from tests.praxis.test_tools_data_patch import make_pdf


@pytest.mark.parametrize("value", [None, False, 0, "", [], {"ok": False}])
def test_output_presence(value):
    block = ToolResult("c", value).to_dict()
    assert block == {"type": "tool_result", "call_id": "c", "output": value}
    assert type(block["output"]) is type(value)
    assert ToolResult("c", value, ToolError("partial", "one failed")).to_dict()["output"] == value
    assert "output" not in ToolResult("c", error=ToolError("failed", "no output")).to_dict()
    with pytest.raises(ValueError):
        ToolResult("c")


def test_structured_only():
    result = normalize_mcp_output({"structuredContent": {"n": 0}}, server_name="test", tool_name="read")
    assert result.public("c").to_dict()["output"] == {"n": 0}


def test_public_blocks_require_utf8():
    invalid = chr(0xD800)
    for make in (
        lambda: ToolCall(invalid, "read", {}),
        lambda: ToolCall("c", "read", {"path": invalid}),
        lambda: ToolResult("c", {invalid: 0}),
        lambda: ToolError("parse_error", invalid),
    ):
        with pytest.raises(ValueError, match="UTF-8"):
            make()
    assert ToolResult("c", "报告📄").to_dict()["output"] == "报告📄"


def script(root, calls):
    path = root / "script.json"
    frames = [{"content": "", "tool_calls": [call.to_dict()]} for call in calls]
    path.write_text(json.dumps([*frames, {"content": "done"}]))
    return path


async def submit(root, calls, *, program=False, policy=None):
    async with open_session(
        root, scripted=script(root, calls), options=SessionOptions(enable_program=program), policy=policy
    ) as session:
        result = await session.submit("inspect")
        assert result.status == "completed", result
        return session.messages(), session.items()


def test_public_session_and_rebuild(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    make_pdf(tmp_path / "a.pdf", 12)
    messages, items = asyncio.run(
        submit(
            tmp_path,
            [
                ToolCall("c1", "discover_tools", {"query": "PDF"}),
                ToolCall("c1", "inspect_data_file", {"path": "a.pdf", "max_pages": 1}),
            ],
        )
    )
    output = {"page_count": 12, "text": "page-1-text\n", "truncated": True}
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == [ToolResult("c1", ["inspect_data_file"]).to_dict()]
    assert messages[4]["content"] == [ToolResult("c1", output).to_dict()]
    assert json.loads(to_openai_messages(to_messages(items))[4]["content"]) == {"output": output}
    path = tmp_path / ".praxis/praxis.sqlite"
    with sqlite3.connect(path) as db:
        assert db.execute("select json_extract(binding,'$.tool_protocol') from turns").fetchone() == (2,)
        rows = db.execute("select kind,payload from items order by seq").fetchall()
        assert [rows[i][0] for i in (3, 7)] == ["tool_dispatch"] * 2
        assert json.loads(rows[2][1])["tool_calls"] == messages[1]["content"]
        record = json.loads(rows[8][1])
        assert set(record) == {"dispatch_id", "declaration_seq", "call_id", "status", "output", "evidence"}
        assert record["output"] == output
        assert record["evidence"] == {
            "sha256": hashlib.sha256((tmp_path / "a.pdf").read_bytes()).hexdigest(),
            "size_bytes": (tmp_path / "a.pdf").stat().st_size,
        }
        versions = set()
        for version, body in db.execute("select * from tool_snapshots"):
            assert hashlib.sha256(canonical_json(json.loads(body)).encode()).hexdigest() == version
            versions.add(version)
        assert set(json.loads(rows[6][1])["request"]["tool_versions"].values()) <= versions
        db.execute("delete from tool_windows")
        db.execute("delete from store_metadata where key='tool_state_projection'")
    store = Store(path)
    try:
        assert verify_store(store).ok
        assert (
            store.snapshot(
                lambda c: c.execute("select window_seq,result_seq from tool_windows order by 1").fetchall()[1][1]
            )
            == 9
        )
    finally:
        store.close()


@pytest.mark.parametrize("decision", ["allow", "deny"])
def test_approval_binds_only_the_paused_request(tmp_path, monkeypatch, decision):
    from dataclasses import replace

    from praxis.core.approvals import current_pause
    from praxis.protocol.policy import PermissionPolicy, ToolRule

    monkeypatch.setenv("HOME", str(tmp_path.parent))
    make_pdf(tmp_path / "a.pdf", 2)
    calls = [
        ToolCall("same", "discover_tools", {"query": "PDF"}),
        ToolCall("same", "inspect_data_file", {"path": "a.pdf"}),
    ]
    policy = PermissionPolicy(tools=(ToolRule(pattern="inspect_data_file", decision="ask"),))

    async def run():
        async with open_session(tmp_path, scripted=script(tmp_path, calls), policy=policy) as session:
            paused = await session.submit("inspect")
            assert paused.reason == "approval_required"
            items = session.items()
            assert len([i for i in items if i.kind == "tool_result"]) == 1
            request = next(i for i in items if i.kind == "approval_request")
            pause = next(i for i in items if i.kind == "turn_status" and i.payload["to"] == "paused")
            assert current_pause(items) == (pause.seq, (request,))
            unlinked = replace(pause, payload={k: v for k, v in pause.payload.items() if k != "approval_request_seq"})
            assert current_pause([request, unlinked]) is None
            result = await session.resume(paused.turn_id, approval={"same": decision})
            assert result.status == "completed"
            return request

    request = asyncio.run(run())
    with sqlite3.connect(tmp_path / ".praxis/praxis.sqlite") as db:
        rows = [(s, k, json.loads(p)) for s, k, p in db.execute("select seq,kind,payload from items order by seq")]
    for _, kind, payload in rows:
        if kind == "turn_status":
            assert set(payload) == {"from", "to", "reason"}
    ((seq, verdict),) = [(s, p) for s, k, p in rows if k == "approval_decision"]
    assert verdict == {"request_seq": request.seq, "decision": decision, "source": "user"}
    dispatches = [p for _, k, p in rows if k == "tool_dispatch" and p["name"] == "inspect_data_file"]
    result = [p for _, k, p in rows if k == "tool_result"][-1]
    assert len(dispatches) == int(decision == "allow")
    assert result["status"] == ("ok" if dispatches else "denied")
    assert ("dispatch_id" in result) == bool(dispatches)
    permission = (dispatches[0] if dispatches else result)["permission"]
    assert permission["decision"] == decision and permission["approval_seq"] == seq
    with closing(Store(tmp_path / ".praxis/praxis.sqlite")) as store:
        assert verify_store(store).ok
        store.transact(
            lambda c: c.execute(
                "UPDATE items SET payload=json_set(payload,'$.permission.approval_seq',?) "
                "WHERE json_extract(payload,'$.permission.approval_seq')=?",
                (request.seq, seq),
            )
        )
        assert any("approval" in issue for issue in verify_store(store).problems)


def test_program_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    make_pdf(tmp_path / "a.pdf", 12)
    with socket.socket() as tcp, socket.socket(type=socket.SOCK_DGRAM) as udp:
        tcp.bind(("127.0.0.1", 0))
        tcp.listen()
        udp.bind(("127.0.0.1", 0))
        tcp.settimeout(0.05)
        udp.settimeout(0.05)
        code = f"""import os
report=await inspect_data_file(path='a.pdf',max_pages=1)
print(report['page_count'])
for operation in (
    lambda: open('/etc/hosts'),
    lambda: open({str(tmp_path / "created")!r},'w'),
    lambda: socket.socket().connect({tcp.getsockname()!r}),
    lambda: socket.socket().bind(("127.0.0.1",0)),
    lambda: socket.socket(type=socket.SOCK_DGRAM).sendto(b"x",{udp.getsockname()!r}),
    lambda: os.posix_spawn("/usr/bin/true", ["true"], dict()),
):
    try:
        operation()
    except PermissionError:
        print('blocked')
try:
    await inspect_data_file(path='../outside.pdf')
except ToolFailure as exc:
    print(exc.error['code'])
"""
        messages, items = asyncio.run(
            submit(tmp_path, [ToolCall("outer", "code_execution", {"code": code})], program=True)
        )
        with pytest.raises(TimeoutError):
            tcp.accept()
        with pytest.raises(TimeoutError):
            udp.recv(1)
    results = [m["content"][0] for m in messages if m["role"] == "tool"]
    assert len(results) == 1
    assert results[0]["output"] == "12\n" + "blocked\n" * 6 + "invalid_input\n", results
    assert sum(i.kind == "program_request" for i in items) == 2
    assert [i.payload["name"] for i in items if i.kind == "tool_dispatch"] == ["code_execution", "inspect_data_file"]
    assert "page-1-text" not in str(messages)
    assert not (tmp_path / "created").exists()


def test_program_rejects_forged_grant(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    code = """import sys,json
print(json.dumps({'name':'bash','input':{'command':'echo denied'}}),file=sys.__stdout__,flush=True)"""
    messages, items = asyncio.run(submit(tmp_path, [ToolCall("outer", "code_execution", {"code": code})], program=True))
    assert messages[2]["content"][0]["error"]["message"] == "unauthorized program frame"
    assert not any(i.kind == "program_request" for i in items)


@pytest.mark.parametrize("frame", ["{'output': chr(0xd800)}", "{'input': {'path': chr(0xd800)}}"])
def test_invalid_program_text_settles_the_dispatch(tmp_path, monkeypatch, frame):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    code = f"import sys,json\nprint(json.dumps({frame}), file=sys.__stdout__, flush=True)"
    messages, items = asyncio.run(submit(tmp_path, [ToolCall("outer", "code_execution", {"code": code})], program=True))
    error = messages[2]["content"][0]["error"]
    assert error["code"] == "tool_error" and "UTF-8" in error["message"]
    assert not any(i.kind == "program_request" for i in items)
    (dispatch,) = [i for i in items if i.kind == "tool_dispatch"]
    (receipt,) = [i for i in items if i.kind == "tool_result"]
    assert receipt.payload["status"] == "error" and receipt.payload["dispatch_id"] == dispatch.item_id


def test_program_grant_does_not_survive_tool_change(store, workspace):
    from dataclasses import replace

    from praxis.adapters.sandbox.base import probe_backend
    from praxis.core.events import EventBus
    from praxis.tools.builtins.data import create_inspect_data_file_tool
    from praxis.tools.builtins.program import program_tool
    from tests.praxis.test_pipeline import make_ctx
    from tests.praxis.tool_facts import dispatch

    ctx = make_ctx(
        store,
        EventBus(),
        workspace,
        {"code_execution": program_tool("a" * 64), "inspect_data_file": create_inspect_data_file_tool(workspace)},
    )
    ctx = replace(ctx, permissions=replace(ctx.permissions, sandbox=probe_backend()))
    call = ToolCall("outer", "code_execution", {"code": "await inspect_data_file(path='a.json')"})
    receipt = asyncio.run(dispatch(call, ctx))
    assert receipt.error.message == "program grant changed"
    assert not any(item.kind == "program_request" for item in store.read_turn_items(ctx.turn_id))


@pytest.mark.parametrize("decision", ["ask", "deny"])
def test_program_grants_do_not_bypass_permissions(tmp_path, monkeypatch, decision):
    from praxis.protocol.policy import PermissionPolicy, ToolRule

    monkeypatch.setenv("HOME", str(tmp_path.parent))
    (tmp_path / "a.json").write_text('{"private":"hidden"}')
    policy = PermissionPolicy(tools=(ToolRule(pattern="inspect_data_file", decision=decision),))
    code = """try:
    await inspect_data_file(path='a.json')
except ToolFailure as exc:
    print(exc.error['code'])
"""
    messages, items = asyncio.run(
        submit(tmp_path, [ToolCall("outer", "code_execution", {"code": code})], program=True, policy=policy)
    )
    assert messages[2]["content"][0]["output"] == "permission_denied\n"
    assert not any(i.kind == "approval_request" for i in items)
    assert [i.payload["name"] for i in items if i.kind == "tool_dispatch"] == ["code_execution"]
    refused = next(i.payload for i in items if i.kind == "tool_result")
    assert refused["status"] == "denied" and "dispatch_id" not in refused
    assert refused["permission"]["decision"] == "deny"
    assert "hidden" not in str(items)
    with closing(Store(tmp_path / ".praxis/praxis.sqlite")) as store:
        report = verify_store(store)
        assert report.ok, report.problems
        store.transact(
            lambda c: c.execute(
                "UPDATE items SET payload=json_set(payload,'$.parent_dispatch_id','unrelated') "
                "WHERE kind='program_request'"
            )
        )
        assert any("program" in issue for issue in verify_store(store).problems)


def test_program_work_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    code = """for _ in range(33):
    try:
        await inspect_data_file(path='missing.pdf')
    except ToolFailure:
        pass
"""
    messages, items = asyncio.run(submit(tmp_path, [ToolCall("outer", "code_execution", {"code": code})], program=True))
    assert messages[2]["content"][0]["error"]["message"] == "program call budget exhausted"
    assert len([i for i in items if i.kind == "program_request"]) == 32
    assert len([i for i in items if i.kind == "tool_result"]) == 33


def test_program_partial_failure_and_private_receipts(tmp_path, monkeypatch):
    import pymupdf

    from praxis.core.compaction import find_compacted_evidence
    from praxis.core.journal import journal_markdown
    from praxis.store.artifacts import ArtifactStore

    monkeypatch.setenv("HOME", str(tmp_path.parent))
    make_pdf(tmp_path / "a.pdf", 3)
    load = pymupdf.Document.load_page

    def read(document, index):
        if index == 1:
            raise ValueError("damaged second page")
        return load(document, index)

    monkeypatch.setattr(pymupdf.Document, "load_page", read)
    code = """try:
    await inspect_data_file(path="a.pdf")
except ToolFailure as failure:
    assert 'evidence' not in failure.result
    assert failure.output["text"].startswith("page-1-")
    print(failure.error['code'],failure.output['page_count'],failure.output['truncated'])
"""
    messages, items = asyncio.run(submit(tmp_path, [ToolCall("p", "code_execution", {"code": code})], program=True))
    assert messages[2]["content"][0]["output"] == "parse_error 3 True\n"
    child, outer = [item for item in items if item.kind == "tool_result"]
    assert "page-1-text" in child.payload["output"]["text"] and "error" in child.payload
    assert "page-1-text" not in str(messages) + journal_markdown(items)
    store = Store(tmp_path / ".praxis" / "praxis.sqlite")
    try:

        def view(query):
            return find_compacted_evidence(
                store, ArtifactStore(tmp_path / "archive"), outer.thread_id, outer.turn_id, query, include_live=True
            )

        for query in ["history:", "receipts:"]:
            text = view(query)[2].decode()
            assert f"seq:{child.seq} " not in text
            assert f"seq:{outer.seq} " in text
        assert view(f"seq:{child.seq}") is None
        assert view(f"seq:{outer.seq}") is not None
    finally:
        store.close()


def test_program_cannot_use_external_read_grants(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    target = outside / "secret.json"
    target.write_text('{"value":"outside_marker"}')
    (root / "linked.json").symlink_to(target)
    code = f"""for path in ({str(target)!r},'linked.json'):
    try:
        await inspect_data_file(path=path)
    except ToolFailure as error:
        print(error.error['code'])
"""

    async def run():
        from praxis.interfaces import sdk as runtime

        frame = ToolCall("p", "code_execution", {"code": code})
        adapter = runtime.ScriptedAdapter(runtime.load_scripted_responses(script(root, [frame])))
        session = runtime.open_session(
            root, adapter, options=SessionOptions(enable_program=True), access=runtime.WorkspaceAccess((str(outside),))
        )
        try:
            assert (await session.submit("inspect")).status == "completed"
            return session.messages(), session.items()
        finally:
            await session.aclose()

    messages, items = asyncio.run(run())
    codes = messages[2]["content"][0]["output"].splitlines()
    assert len(codes) == 2 and set(codes) <= {"permission_denied", "invalid_input"}
    assert [item.payload["name"] for item in items if item.kind == "tool_dispatch"] == ["code_execution"]
    assert "outside_marker" not in str(messages) + str(items)


@pytest.mark.parametrize("cancel", [False, True])
def test_program_worker_is_reaped_on_timeout_or_cancel(cancel, monkeypatch):
    from dataclasses import replace

    from praxis.core.pipeline import run_with_timeout
    from praxis.protocol.sandbox import ToolExecContext
    from praxis.tools.builtins.program import program_tool

    workers = []
    spawn = asyncio.create_subprocess_exec

    async def observe(*args, **kwargs):
        proc = await spawn(*args, **kwargs)
        workers.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", observe)

    async def run():
        started = asyncio.Event()

        async def call(name, arguments):
            started.set()
            await asyncio.Future()

        tool = replace(program_tool("a" * 64), timeout_seconds=3 if cancel else 1)
        task = asyncio.create_task(
            run_with_timeout(
                tool, {"code": "await inspect_data_file(path='a.pdf')"}, ToolExecContext(program_call=call)
            )
        )
        await asyncio.wait_for(started.wait(), 2)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task).status == "timeout"
        (worker,) = workers
        assert worker.returncode is not None

    asyncio.run(run())


@pytest.mark.parametrize(
    "field", ["permission", "dispatch_id", "declaration_seq", "effects", "evidence", "parent_dispatch_id"]
)
def test_model_cannot_supply_runtime_fields(field):
    from praxis.adapters.models.scripted import scripted_response_from_entry
    from praxis.protocol.models import reconstruct_tool_calls

    forged = {**ToolCall("c", "inspect_data_file", {"path": "a.pdf"}).to_dict(), field: "spoofed"}
    with pytest.raises(ValueError, match="expected only"):
        scripted_response_from_entry(0, {"content": "", "tool_calls": [forged]})
    assert reconstruct_tool_calls([forged]) is None


@pytest.mark.parametrize("fault", ["substitute", "delete", "policy"])
def test_verify_detects_snapshot_damage_without_exposing_contents(tmp_path, monkeypatch, fault):
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    asyncio.run(submit(tmp_path, [ToolCall("c", "discover_tools", {"query": "PDF"})]))
    store = Store(tmp_path / ".praxis" / "praxis.sqlite")
    try:
        assert verify_store(store).ok
        items = store.read_items("default")
        request = next(i.payload["request"] for i in items if i.kind == "model_response")
        dispatch = next(i.payload for i in items if i.kind == "tool_dispatch")
        version = request["tool_versions"]["discover_tools"]
        if fault == "policy":
            version = dispatch["permission"]["policy_version"]
        if fault == "substitute":
            store.transact(
                lambda c: c.execute(
                    "UPDATE tool_snapshots SET body = ? WHERE version=?", ('{"secret":"private value"}', version)
                )
            )
        else:
            store.transact(lambda c: c.execute("DELETE FROM tool_snapshots WHERE version=?", (version,)))
        report = verify_store(store)
        assert not report.ok and "private value" not in str(report)
        assert any("snapshot" in s or "tool version" in s for s in report.problems)
    finally:
        store.close()
