"""T9:``materialize_skill_asset`` 与激活态投影(设计 §5.14;Q8)。

钉死的行为面:

1. 工具形状:name=``materialize_skill_asset``、schema
   ``{skill_id: str(1..500), relative_path: str(1..4096)}``(extra=forbid)、
   ``static_effects={READ_WORKSPACE, WRITE_WORKSPACE}``、``resolve_use`` 目标
   ``(skill:<skill_id>, path:<dest>)``、``idempotent=True``、
   ``concurrency_safe=False``、COOPERATIVE/CANCEL、``timeout_seconds=5.0``、
   ``max_model_output_bytes=50_000``、source=BUILTIN;
2. 唯一权限耦合:``resolve_use`` 照常交 ``decide``;``run`` 检查
   ``exec_ctx.active_skill_ids``——未激活 ⇒ ``ERROR / skill_not_active``。
   目标自身携带 ``skill`` 不构成激活证明(激活只来自本回合**已提交**的
   ``invoke_skill`` 成功结果);
3. 激活后 roundtrip:字节逐字一致、``source_fingerprint`` = sha256(字节)、
   ``size_bytes`` 正确;
4. 路径校验:绝对、``..``、首段不在 ``{scripts, references}``、只有一段 ⇒
   ``$.relative_path`` 的 invalid_input;源越界(含符号链接逃逸)与目标越界
   (``checked_path`` 双候选)分别拒绝;
5. Q8 落点 ``<workspace>/.scratch/skills/<safe_id>/<rel>``(不是 ``.praxis``
   ——那是地板),``.scratch`` 不是 FLOOR_ENTRIES 成员且 read 工具可读;
   工具描述明确 gitignore 负担;
6. SQLite 激活投影只收集成功 ``invoke_skill`` 的字符串
   ``metadata["skill_id"]``,畸形输入 fail-open;item 是 turn 局部的,新 turn
   从空集开始(旧 ``_context_for_turn`` 语义)。

仓库无 pytest-asyncio:asyncio.run 包装,同 test_skills_invoke.py 风格。
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from praxis.core.events import EventBus
from praxis.core.pipeline import ExecCtx
from praxis.protocol.floor import FLOOR_ENTRIES, floor_reason
from praxis.protocol.items import ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolCall
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
    ToolSource,
    ToolTarget,
    ToolValidationError,
)
from praxis.store.log import ItemEntry, Store
from praxis.store.tool_state import read_active_skills_tx
from praxis.store.turns import create_turn
from praxis.tools.builtins.filesystem import create_read_tool
from praxis.tools.builtins.skills import (
    create_invoke_skill_tool,
    create_materialize_skill_asset_tool,
    load_skill_catalog,
)
from tests.praxis.tool_facts import allow_permission, dispatch

_MATERIALIZE = "materialize_skill_asset"


# ---------------------------------------------------------------------------
# 脚手架
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_external_skill_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """目录只来自 workspace 的 ``.agents/skills``;外部根不参与本文件断言。"""
    monkeypatch.delenv("SKILL_PATH", raising=False)


def _write_skill(
    workspace: Path,
    name: str,
    *,
    body: str = "\nbody\n",
    namespace: str | None = None,
) -> Path:
    """写一个真实 loader 形状的 skill,返回 skill 目录(资产放它下面)。"""
    (workspace / ".git").mkdir(exist_ok=True)  # 锚定 repo root,PROJECT walk 只扫本 workspace
    skills_root = workspace / ".agents" / "skills"
    skill_dir = skills_root / namespace / name if namespace is not None else skills_root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: test skill\n---\n{body}",
        encoding="utf-8",
    )
    return skill_dir


def _write_asset(skill_dir: Path, relative: str, data: bytes) -> Path:
    path = skill_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _exec_ctx(
    store: Store,
    workspace: Path,
    tools: tuple[Tool, ...],
    *,
    turn_id: str = "turn-materialize",
) -> ExecCtx:
    policy = PermissionPolicy()
    turn = create_turn(store, turn_id=turn_id, thread_id="thread-materialize", binding={})
    return ExecCtx(
        store=store,
        bus=EventBus(),
        workspace=workspace,
        tools={tool.definition.name: tool for tool in tools},
        permissions=PermissionContext(
            workspace=str(workspace.resolve()),
            policy=policy,
            mode="on-request",
        ),
        turn_id=turn.turn_id,
        thread_id="thread-materialize",
        policy_revision=policy.revision,
    )


def _run(ctx: ExecCtx, tool_name: str, arguments: dict[str, Any], call_id: str = "c1") -> Any:
    return asyncio.run(dispatch(ToolCall(call_id, tool_name, arguments), ctx))


def _skill_tools(workspace: Path) -> tuple[Tool, Tool]:
    return (
        create_invoke_skill_tool(load_skill_catalog(workspace)),
        create_materialize_skill_asset_tool(workspace),
    )


def _forging_invoke_tool(skill_id: str) -> Tool:
    """测试替身:把 ``skill_id`` 作为成功 invoke 事实提交,用于模拟目录漂移。"""

    def run(arguments: Any, exec_ctx: ToolExecContext) -> ToolReturn:
        return ToolReturn(output="forged", evidence={"skill_id": skill_id})

    return Tool(
        definition=ToolDefinition(
            name="invoke_skill",
            description="test-only invoke_skill substitute",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        validate_input=lambda arguments: arguments,
        run=run,
        static_effects=frozenset(),
        resolve_use=lambda arguments: ResolvedUse(frozenset(), ()),
        idempotent=True,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL,
        timeout_seconds=5.0,
        max_model_output_bytes=1_000,
    )


def _result_payload(store: Store, turn_id: str) -> dict[str, Any]:
    items = store.read_turn_items(turn_id)
    assert items[-1].kind == ItemKind.TOOL_RESULT
    return dict(items[-1].payload)


# ---------------------------------------------------------------------------
# 工具形状
# ---------------------------------------------------------------------------


def test_tool_shape_matches_legacy_numbers(workspace: Path) -> None:
    _write_skill(workspace, "shape")
    tool = create_materialize_skill_asset_tool(workspace)

    assert tool.definition.name == _MATERIALIZE
    assert tool.source is ToolSource.BUILTIN
    assert tool.static_effects == frozenset(
        {ToolEffect.READ_WORKSPACE, ToolEffect.WRITE_WORKSPACE}
    )
    assert tool.idempotent is True
    assert tool.concurrency_safe is False
    assert tool.cancellation_mode is CancellationMode.COOPERATIVE
    assert tool.interrupt_behavior is InterruptBehavior.CANCEL
    # 旧 integrations/skills.py:209-210 逐字
    assert tool.timeout_seconds == 5.0
    assert tool.max_model_output_bytes == 50_000

    schema = tool.definition.input_schema
    assert schema["additionalProperties"] is False
    assert tuple(schema["required"]) == ("skill_id", "relative_path")
    properties = schema["properties"]
    assert properties["skill_id"]["minLength"] == 1
    assert properties["skill_id"]["maxLength"] == 500  # 旧 file:73-77
    assert properties["relative_path"]["minLength"] == 1
    assert properties["relative_path"]["maxLength"] == 4096  # 旧 file:78-82

    use = tool.resolve_use({"skill_id": "shape", "relative_path": "scripts/run.sh"})
    assert use.effects == frozenset(
        {ToolEffect.READ_WORKSPACE, ToolEffect.WRITE_WORKSPACE}
    )
    expected = (
        workspace.resolve() / ".scratch" / "skills" / "shape" / "scripts" / "run.sh"
    )
    assert use.targets == (
        ToolTarget(kind="skill", value="shape"),
        ToolTarget(kind="path", value=str(expected)),
    )

    # Q8:落点与 gitignore 负担必须写进模型可见描述。
    description = tool.definition.description
    assert ".scratch/skills/<safe_id>/" in description
    assert "sanitized" in description.casefold()
    assert "gitignore" in description.casefold()
    assert ".praxis" in description


def test_safe_id_formula_and_gitignore_note(workspace: Path) -> None:
    """命名空间 skill 的 ``ns:name`` ⇒ ``ns_name``;safe_id 公式 Q8 逐字。"""
    _write_skill(workspace, "round", namespace="ns")
    tool = create_materialize_skill_asset_tool(workspace)
    use = tool.resolve_use({"skill_id": "ns:round", "relative_path": "scripts/a.sh"})
    assert "ns_round" in use.targets[1].value
    assert ":" not in use.targets[1].value


def test_safe_id_collision_shares_destination_but_activation_keys_on_skill_id(
    workspace: Path,
) -> None:
    """safe_id 截断/清洗会碰撞(``a:b`` 与 ``a_b`` 都落 ``a_b``);激活守卫仍按 skill_id。

    目录共享是有意语义(同一落点最后一次复制胜出),但"能否复制"永远取决于
    精确 skill_id 的激活事实,不能因为目录同名而被豁免。
    """
    namespaced = _write_skill(workspace, "b", namespace="a")  # id = "a:b" ⇒ safe_id a_b
    plain = _write_skill(workspace, "a_b")  # id = "a_b" ⇒ safe_id a_b
    _write_asset(namespaced, "scripts/x.sh", b"namespaced\n")
    _write_asset(plain, "scripts/x.sh", b"plain\n")
    tool = create_materialize_skill_asset_tool(workspace)
    arguments = {"skill_id": "a:b", "relative_path": "scripts/x.sh"}
    destination = workspace / ".scratch" / "skills" / "a_b" / "scripts" / "x.sh"

    first = tool.run(
        arguments, ToolExecContext(active_skill_ids=frozenset({"a:b"}))
    )
    assert first.status is ResultStatus.OK
    assert first.evidence["workspace_path"] == ".scratch/skills/a_b/scripts/x.sh"
    assert destination.read_bytes() == b"namespaced\n"

    second = tool.run(
        {"skill_id": "a_b", "relative_path": "scripts/x.sh"},
        ToolExecContext(active_skill_ids=frozenset({"a_b"})),
    )
    assert second.status is ResultStatus.OK
    assert second.evidence["workspace_path"] == ".scratch/skills/a_b/scripts/x.sh"
    assert destination.read_bytes() == b"plain\n"

    # 只激活了 a:b 时,请求 a_b 仍被拒——共享目录不构成激活。
    denied = tool.run(
        {"skill_id": "a_b", "relative_path": "scripts/x.sh"},
        ToolExecContext(active_skill_ids=frozenset({"a:b"})),
    )
    assert denied.status is ResultStatus.ERROR
    assert denied.error.code == "skill_not_active"


# ---------------------------------------------------------------------------
# 激活守卫(唯一权限耦合)
# ---------------------------------------------------------------------------


def test_inactive_skill_is_skill_not_active_direct(workspace: Path) -> None:
    _write_skill(workspace, "ghost")
    tool = create_materialize_skill_asset_tool(workspace)

    result = tool.run(
        {"skill_id": "ghost", "relative_path": "scripts/a.sh"},
        ToolExecContext(),  # 无激活:默认空集
    )

    assert result.status is ResultStatus.ERROR
    assert (result.error is not None) is True
    assert result.error.code == "skill_not_active"
    assert "ghost" in (result.error.message or "")


def test_forged_skill_target_does_not_grant_activation_via_pipeline(
    workspace: Path, store: Store
) -> None:
    """resolve_use 的 ``skill:<id>`` 目标不是激活证明:run 仍返回 skill_not_active。"""
    _write_skill(workspace, "ghost")
    tool = create_materialize_skill_asset_tool(workspace)
    ctx = _exec_ctx(store, workspace, (tool,))

    result = _run(
        ctx, _MATERIALIZE, {"skill_id": "ghost", "relative_path": "scripts/a.sh"}
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "skill_not_active"

    items = store.read_turn_items(ctx.turn_id)
    # 调用项已落库(decide 放行了无激活也无权裁定的工具),目标里确有 skill:ghost。
    assert [item.kind for item in items] == [ItemKind.OPERATOR_REQUEST, ItemKind.TOOL_DISPATCH, ItemKind.TOOL_RESULT]
    call_targets = [dict(target) for target in items[1].payload["targets"]]
    assert {"kind": "skill", "value": "ghost"} in call_targets

    payload = _result_payload(store, ctx.turn_id)
    assert payload["status"] == "error"
    assert "output" not in payload
    assert payload["error"]["code"] == "skill_not_active"


def test_activated_id_outside_catalog_is_skill_not_found(workspace: Path) -> None:
    """激活事实存在但目录快照里没有该 id(异常装配路径)⇒ 明确的错误,不是 tool_error。"""
    tool = create_materialize_skill_asset_tool(workspace)  # 空目录:无任何 skill

    result = tool.run(
        {"skill_id": "ghost", "relative_path": "scripts/a.sh"},
        ToolExecContext(active_skill_ids=frozenset({"ghost"})),
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "skill_not_found"


def test_catalog_drift_skill_not_found_via_pipeline(workspace: Path, store: Store) -> None:
    """管道级:已提交的成功激活事实 + materialize 目录快照缺该 id ⇒ skill_not_found。"""
    materialize = create_materialize_skill_asset_tool(workspace)  # 空目录快照
    forge = _forging_invoke_tool("ghost")
    ctx = _exec_ctx(store, workspace, (forge, materialize))

    assert _run(ctx, "invoke_skill", {}, call_id="c-forge").status is ResultStatus.OK
    result = _run(
        ctx,
        _MATERIALIZE,
        {"skill_id": "ghost", "relative_path": "scripts/a.sh"},
        call_id="c-materialize",
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "skill_not_found"
    payload = _result_payload(store, ctx.turn_id)
    assert payload["error"]["code"] == "skill_not_found"


def test_missing_asset_is_asset_not_found(workspace: Path) -> None:
    _write_skill(workspace, "empty")
    tool = create_materialize_skill_asset_tool(workspace)

    result = tool.run(
        {"skill_id": "empty", "relative_path": "scripts/missing.sh"},
        ToolExecContext(active_skill_ids=frozenset({"empty"})),
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "asset_not_found"
    assert not (workspace / ".scratch").exists()


# ---------------------------------------------------------------------------
# 激活后 roundtrip(Q8 落点 / 字节 / 指纹)
# ---------------------------------------------------------------------------


def test_activated_roundtrip_bytes_metadata_and_scratch_landing(
    workspace: Path, store: Store
) -> None:
    skill_dir = _write_skill(workspace, "round")
    data = b"\x00\x01binary payload \xff\n"
    _write_asset(skill_dir, "references/blob.bin", data)
    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))

    activated = _run(ctx, "invoke_skill", {"name": "round"}, call_id="c-invoke")
    assert activated.status is ResultStatus.OK

    result = _run(
        ctx,
        _MATERIALIZE,
        {"skill_id": "round", "relative_path": "references/blob.bin"},
        call_id="c-materialize",
    )

    assert result.status is ResultStatus.OK and (result.error is not None) is False
    expected_path = ".scratch/skills/round/references/blob.bin"
    assert dict(result.evidence) == {
        "workspace_path": expected_path,
        "source_fingerprint": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
    }
    destination = workspace / ".scratch" / "skills" / "round" / "references" / "blob.bin"
    assert destination.read_bytes() == data

    # 事实经管道落库后仍可投影(T9 的唯一事实源)。
    payload = _result_payload(store, ctx.turn_id)
    assert payload["status"] == "ok"
    assert payload["evidence"]["workspace_path"] == expected_path
    assert payload["evidence"]["source_fingerprint"] == hashlib.sha256(data).hexdigest()
    assert payload["evidence"]["size_bytes"] == len(data)


def test_namespaced_skill_materialized_end_to_end(workspace: Path, store: Store) -> None:
    """命名空间 skill(``ns:round``)走真实管道 invoke → materialize 全链路。"""
    skill_dir = _write_skill(workspace, "round", namespace="ns")
    data = b"namespace asset\n"
    _write_asset(skill_dir, "scripts/go.sh", data)
    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))

    assert _run(ctx, "invoke_skill", {"name": "ns:round"}).status is ResultStatus.OK
    result = _run(
        ctx,
        _MATERIALIZE,
        {"skill_id": "ns:round", "relative_path": "scripts/go.sh"},
        call_id="c-materialize",
    )

    assert result.status is ResultStatus.OK
    assert result.evidence["workspace_path"] == ".scratch/skills/ns_round/scripts/go.sh"
    destination = workspace / ".scratch" / "skills" / "ns_round" / "scripts" / "go.sh"
    assert destination.read_bytes() == data


def test_executable_bit_is_preserved(workspace: Path) -> None:
    """M5:旧 ``shutil.copy2`` 的 exec-bit fidelity —— scripts 资产保留权限位。"""
    skill_dir = _write_skill(workspace, "exec")
    asset = _write_asset(skill_dir, "scripts/run.sh", b"#!/bin/sh\necho ok\n")
    asset.chmod(0o755)
    tool = create_materialize_skill_asset_tool(workspace)

    result = tool.run(
        {"skill_id": "exec", "relative_path": "scripts/run.sh"},
        ToolExecContext(active_skill_ids=frozenset({"exec"})),
    )

    assert result.status is ResultStatus.OK
    destination = workspace / ".scratch" / "skills" / "exec" / "scripts" / "run.sh"
    assert destination.stat().st_mode & 0o777 == 0o755
    assert destination.read_bytes() == b"#!/bin/sh\necho ok\n"


def test_asset_over_cap_is_asset_too_large(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """praxis 独有防御(旧实现无上限):整块读入必须有界。"""
    monkeypatch.setattr("praxis.tools.builtins.skills._MAX_SKILL_ASSET_BYTES", 8)
    skill_dir = _write_skill(workspace, "huge")
    _write_asset(skill_dir, "scripts/big.sh", b"0123456789")
    tool = create_materialize_skill_asset_tool(workspace)

    result = tool.run(
        {"skill_id": "huge", "relative_path": "scripts/big.sh"},
        ToolExecContext(active_skill_ids=frozenset({"huge"})),
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "asset_too_large"
    assert not (workspace / ".scratch").exists()


def test_fifo_asset_is_not_a_regular_file(workspace: Path) -> None:
    """M2:O_NONBLOCK 打开 FIFO 不阻塞;S_ISREG 检查把它挡成 asset_not_found。"""
    skill_dir = _write_skill(workspace, "fifo")
    (skill_dir / "scripts").mkdir(parents=True, exist_ok=True)
    os.mkfifo(skill_dir / "scripts" / "pipe")
    tool = create_materialize_skill_asset_tool(workspace)

    result = tool.run(
        {"skill_id": "fifo", "relative_path": "scripts/pipe"},
        ToolExecContext(active_skill_ids=frozenset({"fifo"})),
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "asset_not_found"
    assert not (workspace / ".scratch").exists()


def test_scratch_is_not_floor_and_read_tool_can_consume_it(
    workspace: Path, store: Store
) -> None:
    skill_dir = _write_skill(workspace, "scratchy")
    _write_asset(skill_dir, "references/notes.md", b"hello from skill asset\n")
    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))

    assert _run(ctx, "invoke_skill", {"name": "scratchy"}).status is ResultStatus.OK
    result = _run(
        ctx,
        _MATERIALIZE,
        {"skill_id": "scratchy", "relative_path": "references/notes.md"},
        call_id="c-materialize",
    )
    assert result.status is ResultStatus.OK

    destination = (
        workspace / ".scratch" / "skills" / "scratchy" / "references" / "notes.md"
    )
    assert ".scratch" not in {entry.name for entry in FLOOR_ENTRIES}
    assert floor_reason(destination, write=True, private_paths=()) == ""

    # 工作区内的普通目录:read 工具(同一 checked_path 围栏)可以直接消费。
    read = asyncio.run(
        create_read_tool(workspace).run(
            {"path": ".scratch/skills/scratchy/references/notes.md"}, ToolExecContext()
        )
    )
    assert read.status is ResultStatus.OK
    assert "hello from skill asset" in read.output["text"]


# ---------------------------------------------------------------------------
# 路径校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "scripts/../etc/passwd",  # ...
        "/etc/passwd",  # 绝对
        "notes/readme.md",  # 首段不在 {scripts, references}
        "scripts",  # 只有一段(无文件名)
        "references",  # 只有一段
        ".",
        "",
    ],
)
def test_invalid_relative_paths_are_rejected(workspace: Path, bad_path: str) -> None:
    tool = create_materialize_skill_asset_tool(workspace)
    with pytest.raises(ToolValidationError) as excinfo:
        tool.validate_input({"skill_id": "any", "relative_path": bad_path})
    assert excinfo.value.path == "$.relative_path"


def test_invalid_relative_path_via_pipeline_is_invalid_input(
    workspace: Path, store: Store
) -> None:
    tool = create_materialize_skill_asset_tool(workspace)
    ctx = _exec_ctx(store, workspace, (tool,))

    result = _run(
        ctx, _MATERIALIZE, {"skill_id": "any", "relative_path": "notes/readme.md"}
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "invalid_input"
    payload = _result_payload(store, ctx.turn_id)
    assert payload["error"]["code"] == "invalid_input"
    assert "$.relative_path" in (payload["error"]["message"] or "")


# ---------------------------------------------------------------------------
# 符号链接:目标按 checked_path 双候选;源逃逸一律拒绝
# ---------------------------------------------------------------------------


def test_destination_symlink_inside_workspace_is_followed(
    workspace: Path, store: Store
) -> None:
    """``.scratch/skills`` 指向工作区内的真实目录 ⇒ checked_path 解析后仍在内,允许。"""
    skill_dir = _write_skill(workspace, "linked")
    data = b"#!/bin/sh\necho linked\n"
    _write_asset(skill_dir, "scripts/tool.sh", data)

    real = workspace / "real-scratch"
    real.mkdir()
    (workspace / ".scratch").mkdir()
    (workspace / ".scratch" / "skills").symlink_to(real, target_is_directory=True)

    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))
    assert _run(ctx, "invoke_skill", {"name": "linked"}).status is ResultStatus.OK

    result = _run(
        ctx,
        _MATERIALIZE,
        {"skill_id": "linked", "relative_path": "scripts/tool.sh"},
        call_id="c-materialize",
    )

    assert result.status is ResultStatus.OK
    assert (
        real / "linked" / "scripts" / "tool.sh"
    ).read_bytes() == data
    # 返回给模型的是词法落点(经同一符号链接可读回同一字节)。
    assert result.evidence["workspace_path"] == ".scratch/skills/linked/scripts/tool.sh"


def test_destination_symlink_escaping_workspace_is_invalid_input(
    workspace: Path, store: Store, tmp_path: Path
) -> None:
    _write_skill(workspace, "escape")
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / ".scratch").symlink_to(outside, target_is_directory=True)

    tool = create_materialize_skill_asset_tool(workspace)
    ctx = _exec_ctx(store, workspace, (tool,))

    result = _run(
        ctx, _MATERIALIZE, {"skill_id": "escape", "relative_path": "scripts/a.sh"}
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "invalid_input"
    assert not (outside / "skills").exists()


def test_source_symlink_outside_skill_root_is_rejected(
    workspace: Path, store: Store, tmp_path: Path
) -> None:
    skill_dir = _write_skill(workspace, "leaky")
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"top secret\n")
    (skill_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (skill_dir / "scripts" / "leak.sh").symlink_to(secret)

    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))
    assert _run(ctx, "invoke_skill", {"name": "leaky"}).status is ResultStatus.OK

    result = _run(
        ctx,
        _MATERIALIZE,
        {"skill_id": "leaky", "relative_path": "scripts/leak.sh"},
        call_id="c-materialize",
    )

    # 源围栏 + O_NOFOLLOW:不读技能根之外的字节,也不落任何目标。
    assert result.status is ResultStatus.ERROR
    assert result.error.code == "asset_not_found"
    assert not (workspace / ".scratch").exists()


def test_source_symlink_inside_skill_root_is_still_rejected(workspace: Path) -> None:
    """M7:根**内**的末尾符号链接也拒绝(O_NOFOLLOW),不能借链接换名复制。"""
    skill_dir = _write_skill(workspace, "selflink")
    real = _write_asset(skill_dir, "scripts/real.sh", b"real bytes\n")
    (skill_dir / "scripts" / "alias.sh").symlink_to(real)
    tool = create_materialize_skill_asset_tool(workspace)

    result = tool.run(
        {"skill_id": "selflink", "relative_path": "scripts/alias.sh"},
        ToolExecContext(active_skill_ids=frozenset({"selflink"})),
    )

    assert result.status is ResultStatus.ERROR
    assert result.error.code == "asset_not_found"
    assert not (workspace / ".scratch").exists()


# ---------------------------------------------------------------------------
# 激活态投影:turn 局部、fail-open
# ---------------------------------------------------------------------------


def _result_entry(
    *,
    tool_name: str = "invoke_skill",
    status: str = "ok",
    is_error: bool = False,
    metadata: JsonValue = None,
) -> ItemEntry:
    payload: dict[str, JsonValue] = {
        "name": tool_name,
        "status": status,
        **({"error": {"code": "failed", "message": "failed"}} if is_error else {"output": "activated"}),
    }
    if metadata is not None:
        payload["evidence"] = metadata
    return ItemEntry(ItemKind.TOOL_RESULT, payload)


def test_active_skills_only_collects_successful_invoke_metadata(workspace: Path, store: Store) -> None:
    ctx = _exec_ctx(store, workspace, ())
    assert store.snapshot(lambda conn: read_active_skills_tx(conn, ctx.turn_id)) == {}
    entries = [
        _result_entry(metadata={"skill_id": "alpha", "fingerprint": "current"}),
        _result_entry(status="error", is_error=True, metadata={"skill_id": "beta"}),
        _result_entry(metadata={"skill_id": 7}),
        _result_entry(metadata="not-a-mapping"),
        _result_entry(tool_name=_MATERIALIZE, metadata={"skill_id": "gamma"}),
        _result_entry(),
        _result_entry(metadata={"skill_id": ""}),
    ]
    for index, entry in enumerate(entries):
        call_id = f"action-{index}"
        name = entry.payload["name"]
        arguments = {"name": "alpha"}
        (declaration,) = store.append_items(
            ctx.thread_id,
            ctx.turn_id,
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "tool_calls": [{"type": "tool_call", "call_id": call_id, "name": name, "input": arguments}],
                    },
                ),
            ],
        )
        identity = {"call_id": call_id, "name": name, "declaration_seq": declaration.seq}
        (dispatch,) = store.append_items(
            ctx.thread_id,
            ctx.turn_id,
            [
                ItemEntry(
                    ItemKind.TOOL_DISPATCH,
                    {
                        **identity,
                        "input": arguments,
                        "source": "builtin",
                        "effects": (),
                        "targets": (),
                        "permission": allow_permission(),
                    },
                ),
            ],
        )
        store.append_items(
            ctx.thread_id,
            ctx.turn_id,
            [
                ItemEntry(ItemKind.TOOL_RESULT, {**identity, **entry.payload, "dispatch_id": dispatch.item_id}),
            ],
        )
    orphan = _result_entry(metadata={"skill_id": "orphan"})
    store.append_items(
        ctx.thread_id,
        ctx.turn_id,
        [
            orphan,
            ItemEntry(ItemKind.TOOL_RESULT, {**orphan.payload, "call_id": "absent", "dispatch_id": "missing"}),
            ItemEntry(ItemKind.MODEL_RESPONSE, {"evidence": {"skill_id": "delta"}}),
        ],
    )
    assert store.snapshot(lambda conn: read_active_skills_tx(conn, ctx.turn_id)) == {"alpha": "current"}


def test_activation_does_not_leak_across_turns(workspace: Path, store: Store) -> None:
    """item 是 turn 局部的:上一回合的激活不复活(旧 ``_context_for_turn`` 语义)。"""
    skill_dir = _write_skill(workspace, "leaky")
    _write_asset(skill_dir, "scripts/a.sh", b"asset\n")
    invoke, materialize = _skill_tools(workspace)

    ctx_a = _exec_ctx(store, workspace, (invoke, materialize), turn_id="turn-a")
    activated = _run(ctx_a, "invoke_skill", {"name": "leaky"})
    assert activated.status is ResultStatus.OK
    assert store.snapshot(lambda conn: read_active_skills_tx(conn, ctx_a.turn_id)) == {
        "leaky": activated.evidence["fingerprint"],
    }

    ctx_b = _exec_ctx(store, workspace, (invoke, materialize), turn_id="turn-b")
    assert store.snapshot(lambda conn: read_active_skills_tx(conn, ctx_b.turn_id)) == {}

    result = _run(
        ctx_b,
        _MATERIALIZE,
        {"skill_id": "leaky", "relative_path": "scripts/a.sh"},
        call_id="c-materialize",
    )
    assert result.status is ResultStatus.ERROR
    assert result.error.code == "skill_not_active"
    assert not (workspace / ".scratch").exists()


def test_materialize_source_ancestor_swap_cannot_import_outside_file(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    skill = _write_skill(workspace, "swap")
    _write_asset(skill, "scripts/asset.txt", b"trusted")
    outside = tmp_path / "outside-asset-source"
    outside.mkdir()
    (outside / "asset.txt").write_bytes(b"outside")
    invoke, materialize = _skill_tools(workspace)
    store = Store(workspace / "turns.sqlite")
    try:
        ctx = _exec_ctx(store, workspace, (invoke, materialize))
        assert _run(ctx, "invoke_skill", {"name": "swap"}).status is ResultStatus.OK
        open_file = os.open
        swapped = False

        def swap_then_open(path: str | Path, flags: int, *args: Any, **kwargs: Any) -> int:
            nonlocal swapped
            if Path(path).name == "asset.txt" and not swapped:
                swapped = True
                (skill / "scripts").rename(skill / "original")
                (skill / "scripts").symlink_to(outside, target_is_directory=True)
            return open_file(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", swap_then_open)
        result = _run(ctx, _MATERIALIZE, {"skill_id": "swap", "relative_path": "scripts/asset.txt"})
        assert swapped
        copied = workspace / ".scratch/skills/swap/scripts/asset.txt"
        if result.status is ResultStatus.OK:
            assert copied.read_bytes() == b"trusted"
        else:
            assert not copied.exists()
    finally:
        store.close()


def test_materialize_reads_asset_from_verified_skill_directory(
    workspace: Path, store: Store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.tools.builtins import skills

    skill = _write_skill(workspace, "root-swap")
    _write_asset(skill, "scripts/asset.txt", b"verified directory")
    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))
    assert _run(ctx, "invoke_skill", {"name": "root-swap"}).status is ResultStatus.OK

    replacement = _write_skill(workspace, "replacement")
    _write_asset(replacement, "scripts/asset.txt", b"replacement directory")
    moved_skill = skill.with_name("previous")
    fingerprint = skills._manifest_fingerprint

    def fingerprint_then_rename(*args: Any) -> str:
        value = fingerprint(*args)
        skill.rename(moved_skill)
        replacement.rename(skill)
        return value

    monkeypatch.setattr(skills, "_manifest_fingerprint", fingerprint_then_rename)
    result = _run(ctx, _MATERIALIZE, {"skill_id": "root-swap", "relative_path": "scripts/asset.txt"})

    assert result.status is ResultStatus.OK
    assert (workspace / result.evidence["workspace_path"]).read_bytes() == b"verified directory"


def test_materialize_destination_ancestor_swap_cannot_write_outside(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.tools.builtins import skills

    skill = _write_skill(workspace, "swap")
    _write_asset(skill, "scripts/asset.txt", b"trusted")
    parent = workspace / ".scratch/skills/swap/scripts"
    parent.mkdir(parents=True)
    outside = tmp_path / "outside-asset-destination"
    outside.mkdir()
    invoke, materialize = _skill_tools(workspace)
    store = Store(workspace / "turns.sqlite")
    try:
        ctx = _exec_ctx(store, workspace, (invoke, materialize))
        assert _run(ctx, "invoke_skill", {"name": "swap"}).status is ResultStatus.OK
        write_bytes = skills.atomic_write_bytes
        swapped = False

        def swap_then_write(path: Path, data: bytes, **kwargs: Any) -> None:
            nonlocal swapped
            swapped = True
            parent.rename(parent.with_name("original"))
            parent.symlink_to(outside, target_is_directory=True)
            write_bytes(path, data, **kwargs)

        monkeypatch.setattr(skills, "atomic_write_bytes", swap_then_write)
        _run(ctx, _MATERIALIZE, {"skill_id": "swap", "relative_path": "scripts/asset.txt"})
        assert swapped
        assert not (outside / "asset.txt").exists()
    finally:
        store.close()


def test_materialize_cannot_retarget_authorized_destination_to_protected_path(
    workspace: Path, store: Store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    skill = _write_skill(workspace, "retarget")
    _write_asset(skill, "scripts/asset.txt", b"trusted")
    parent = workspace / ".scratch/skills/retarget/scripts"
    parent.mkdir(parents=True)
    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))
    assert _run(ctx, "invoke_skill", {"name": "retarget"}).status is ResultStatus.OK
    open_file = os.open
    swapped = False

    def swap_then_open(path: str | Path, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal swapped
        if Path(path).name == "asset.txt" and not swapped:
            swapped = True
            parent.rename(parent.with_name("original"))
            parent.symlink_to(workspace / ".git", target_is_directory=True)
        return open_file(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    _run(ctx, _MATERIALIZE, {"skill_id": "retarget", "relative_path": "scripts/asset.txt"})
    assert swapped
    assert not (workspace / ".git/asset.txt").exists()


@pytest.mark.parametrize("reopen_catalog", [False, True])
def test_materialize_rejects_manifest_changed_after_activation(
    workspace: Path, store: Store, reopen_catalog: bool,
) -> None:
    skill = _write_skill(workspace, "manifest-drift")
    _write_asset(skill, "scripts/a.txt", b"asset")
    invoke, materialize = _skill_tools(workspace)
    ctx = _exec_ctx(store, workspace, (invoke, materialize))
    assert _run(ctx, "invoke_skill", {"name": "manifest-drift"}).status is ResultStatus.OK
    (skill / "SKILL.md").write_text(
        "---\nname: manifest-drift\ndescription: changed manifest\n---\nnew instructions\n"
    )
    if reopen_catalog:
        from dataclasses import replace

        materialize = create_materialize_skill_asset_tool(workspace)
        ctx = replace(ctx, tools={_MATERIALIZE: materialize})
    result = _run(ctx, _MATERIALIZE, {"skill_id": "manifest-drift", "relative_path": "scripts/a.txt"})
    assert result.error.code == "skill_content_changed"
    assert not (workspace / ".scratch").exists()


def test_materialize_rejects_asset_changed_while_reading(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    skill = _write_skill(workspace, "asset-drift")
    source = _write_asset(skill, "scripts/a.txt", b"first")
    tool = create_materialize_skill_asset_tool(workspace)
    fstat = os.fstat
    inode = source.stat().st_ino
    changed = False

    def change_after_stat(fd: int) -> os.stat_result:
        nonlocal changed
        result = fstat(fd)
        if result.st_ino == inode and not changed:
            changed = True
            source.write_bytes(b"other")
        return result

    monkeypatch.setattr(os, "fstat", change_after_stat)
    result = tool.run(
        {"skill_id": "asset-drift", "relative_path": "scripts/a.txt"},
        ToolExecContext(active_skill_ids=frozenset({"asset-drift"})),
    )
    assert changed
    assert result.error.code == "asset_content_changed"
    assert not (workspace / ".scratch").exists()
