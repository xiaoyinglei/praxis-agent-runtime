"""Task 8:策略文件入口 + 权限更新代数(设计 §5.3/§5.12;C5/D6/D10/D9;裁决 R6)。

三层覆盖:
1. apply_update R6 代数(decide 级):session/always 同步扩展 ctx.policy
   (grant 经既有第 1/6 步生效,decide/步骤表零改动)且保留记录层追加;
   once 只进 once_rules(调用域,policy 不动);
2. Session.update_permission(行为级,经真实 submit):always 原子落盘
   .praxis/permissions.json 并跨 close/reopen 生效;session/once 永不落盘;
   once 在下一 _execute 批后清除;
3. composition/SDK 入口:policy 来源序(显式 > 文件 > 默认)、坏文件边界
   拒绝(ValueError,不静默)、mode 正交(C5:bypass 永不进 policy/永不落盘)。

NetworkRule 同时覆盖 URL 工具和显式声明的命令网络目的地。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from praxis.core.permission import apply_update, decide
from praxis.core.statemachine import TurnStatus
from praxis.interfaces import sdk as sdk_pkg
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.permission import (
    PermissionContext,
    PermissionUpdate,
    SandboxAvailability,
)
from praxis.protocol.policy import (
    NetworkPolicy,
    NetworkRule,
    PathRule,
    PermissionPolicy,
    ToolRule,
)
from praxis.protocol.tools import (
    ResolvedUse,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolTarget,
)
from tests.praxis.conftest import make_minimal_tool

_URL = "https://ok.com/x"


# ---------------------------------------------------------------------------
# 脚手架
# ---------------------------------------------------------------------------


@pytest.fixture
def ws(workspace: Path) -> Path:
    """conftest `workspace` 的本文件别名(与 test_permission_pipeline 同名习惯)。"""
    return workspace


def base_ctx(ws: Path) -> PermissionContext:
    return PermissionContext(
        workspace=str(ws),
        policy=PermissionPolicy(),
        mode="on-request",
        sandbox=SandboxAvailability(backend=None, available=False),
    )


def make_named_tool(name: str, effects: frozenset[ToolEffect], targets: tuple[ToolTarget, ...]) -> Tool:
    return make_minimal_tool(
        definition=ToolDefinition(name=name, description=f"{name} task8 tool", input_schema={"type": "object"}),
        static_effects=effects,
        resolve_use=lambda arguments: ResolvedUse(effects=effects, targets=targets),
    )


def probe_tool(name: str = "probe") -> Tool:
    """NETWORK 无 url target:默认策略下第 6 步覆盖不成立 → fallback ask(Task 4 钉死)。"""
    return make_named_tool(name, frozenset({ToolEffect.NETWORK}), ())


def url_tool(name: str = "probe", url: str = _URL) -> Tool:
    return make_named_tool(name, frozenset({ToolEffect.NETWORK}), (ToolTarget(kind="url", value=url),))


def exec_tool(name: str = "bash") -> Tool:
    return make_named_tool(name, frozenset({ToolEffect.EXECUTE_PROCESS}), ())


def write_use(target: str) -> ResolvedUse:
    return ResolvedUse(
        effects=frozenset({ToolEffect.WRITE_WORKSPACE}),
        targets=(ToolTarget(kind="path", value=target),),
    )


def empty_use() -> ResolvedUse:
    return ResolvedUse(effects=frozenset({ToolEffect.NETWORK}), targets=())


def script_call(call_id: str, name: str, arguments: dict[str, object] | None = None) -> ModelResponse:
    return ModelResponse(
        content="",
        tool_calls=(ToolCall(call_id=call_id, name=name, input=arguments or {}),),
        usage=Usage(0, 0),
        finish_reason="tool_calls",
    )


def script_stop(text: str) -> ModelResponse:
    return ModelResponse(content=text, tool_calls=(), usage=Usage(0, 0), finish_reason="stop")


def tool_result_for(session, call_id: str) -> Item:
    matches = [
        item
        for item in session.items()
        if item.kind == ItemKind.TOOL_RESULT and item.payload.get("call_id") == call_id
    ]
    assert matches, f"no tool_result for {call_id!r} in {[i.kind for i in session.items()]}"
    return matches[-1]


def permissions_file(ws: Path) -> Path:
    return ws / ".praxis" / "permissions.json"


# ---------------------------------------------------------------------------
# R6 apply_update 代数(decide 级)
# ---------------------------------------------------------------------------


def test_r6_once_destination_touches_only_once_rules(ws: Path) -> None:
    from dataclasses import replace  # 局部 import 仅限测试(源码头文件已顶层导入)

    ctx = base_ctx(ws)
    rule = ToolRule(pattern="probe", decision="allow")
    out = apply_update(ctx, PermissionUpdate(rule=rule, destination="once"))
    # R6:once 保持纯调用域——policy 恒等,不扩展、revision 不变
    assert out.policy is ctx.policy
    assert out.once_rules == (rule,) and out.session_rules == () and out.always_rules == ()
    # 生效通道仍是既有 _rule_layers(_tool_grant 含 session/once 层)
    assert decide(probe_tool(), empty_use(), out).is_allow
    # 调用域:once 层清空后授权即失效
    assert decide(probe_tool(), empty_use(), replace(out, once_rules=())).is_ask


def test_r6_session_path_grant_extends_policy_and_widens(ws: Path) -> None:
    ctx = base_ctx(ws)
    outside = ws.parent / "outside_data"
    outside.mkdir()
    use = write_use(str(outside / "f.txt"))
    tool = make_named_tool("write", frozenset({ToolEffect.WRITE_WORKSPACE}), ())
    assert decide(tool, use, ctx).is_deny  # 预授权缺口:workspace 外路径第 1 步拒绝
    rule = PathRule(path=str(outside), access="write")
    out = apply_update(ctx, PermissionUpdate(rule=rule, destination="session"))
    # R6:session = policy 扩展(生效通道)+ session_rules 追加(记录)
    assert out.policy.filesystem == (rule,)
    assert out.policy.revision != ctx.policy.revision
    assert ctx.policy.filesystem == ()  # 原 ctx 不变(纯函数)
    assert out.session_rules == (rule,)
    decision = decide(tool, use, out)
    assert decision.is_allow and decision.reason == "policy-grant"


def test_r6_always_tool_grant_extends_policy_and_records_both(ws: Path) -> None:
    ctx = base_ctx(ws)
    rule = ToolRule(pattern="probe", decision="allow")
    out = apply_update(ctx, PermissionUpdate(rule=rule, destination="always"))
    assert out.policy.tools == (rule,)  # R6:policy 扩展
    assert out.policy.revision != ctx.policy.revision
    assert out.always_rules == (rule,) and out.session_rules == (rule,)  # 记录层保留
    assert out.once_rules == ()
    assert decide(probe_tool(), empty_use(), out).is_allow


def test_network_session_grant_allows_the_same_scoped_destination(ws: Path) -> None:
    ctx = replace(base_ctx(ws), sandbox=SandboxAvailability(backend="fake", available=True))
    web = url_tool("web_fetch")
    use = ResolvedUse(effects=frozenset({ToolEffect.NETWORK}), targets=(ToolTarget(kind="url", value=_URL),))
    assert decide(web, use, ctx).is_ask  # 默认 network decision=ask
    rule = NetworkRule(domain="ok.com", decision="allow")
    out = apply_update(ctx, PermissionUpdate(rule=rule, destination="session"))
    assert out.policy.network.rules == (rule,)
    assert out.policy.revision != ctx.policy.revision
    assert out.session_rules == (rule,)
    assert decide(web, use, out).is_allow  # URL 级工具放行(第 6 步 policy-grant)
    exec_use = ResolvedUse(effects=frozenset({ToolEffect.EXECUTE_PROCESS}), targets=())
    assert decide(exec_tool(), exec_use, out).reason == "sandbox"
    for domain, expected in (("ok.com", "allow"), ("other.com", "ask")):
        use = ResolvedUse(
            frozenset({ToolEffect.EXECUTE_PROCESS, ToolEffect.NETWORK}),
            (ToolTarget(kind="network_domain", value=domain),), network_domains=(domain,),
        )
        assert decide(exec_tool(), use, out).verdict == expected


# ---------------------------------------------------------------------------
# R11:policy 扩展后再完整重验——非法 grant 在 UPDATE 时刻抛,内存/磁盘双双不动
# ---------------------------------------------------------------------------


def test_r11_readonly_write_grant_raises_at_update_level(ws: Path) -> None:
    # (b) read-only + session write PathRule → apply_update 即抛(ValidationError ⊂ ValueError);
    # 纯函数:原 ctx 的 policy 与记录层均不变。
    ctx = PermissionContext(
        workspace=str(ws),
        policy=PermissionPolicy(profile="read-only"),
        mode="on-request",
        sandbox=SandboxAvailability(backend=None, available=False),
    )
    bad = PathRule(path=str(ws / "sub"), access="write")
    with pytest.raises(ValueError, match="read-only"):
        apply_update(ctx, PermissionUpdate(rule=bad, destination="session"))
    assert ctx.policy.filesystem == () and ctx.session_rules == ()
    with pytest.raises(ValueError, match="read-only"):
        apply_update(ctx, PermissionUpdate(rule=bad, destination="always"))
    assert ctx.always_rules == ()


def test_r11_valid_extensions_still_work(ws: Path) -> None:
    # (c) 合法扩展不因重验而改变行为:workspace profile + write PathRule;
    # read-only + READ PathRule(read 授权不放宽写)。
    ctx = base_ctx(ws)
    rule = PathRule(path=str(ws / "sub"), access="write")
    out = apply_update(ctx, PermissionUpdate(rule=rule, destination="session"))
    assert out.policy.filesystem == (rule,) and out.session_rules == (rule,)

    ro_ctx = PermissionContext(
        workspace=str(ws),
        policy=PermissionPolicy(profile="read-only"),
        mode="on-request",
        sandbox=SandboxAvailability(backend=None, available=False),
    )
    (ws / "sub").mkdir(exist_ok=True)
    read_rule = PathRule(path=str(ws / "sub"), access="read")
    ro_out = apply_update(ro_ctx, PermissionUpdate(rule=read_rule, destination="always"))
    assert ro_out.policy.filesystem == (read_rule,)
    assert ro_out.policy.profile == "read-only" and ro_out.policy.revision != ro_ctx.policy.revision
    wt = make_named_tool("write", frozenset({ToolEffect.WRITE_WORKSPACE}), ())
    assert decide(wt, write_use(str(ws / "sub" / "f.txt")), ro_out).is_deny  # 写仍被 profile 拒绝
    assert decide(wt, write_use(str(ws / "sub" / "f.txt")), ro_ctx).is_deny


# ---------------------------------------------------------------------------
# Session.update_permission 行为层(经真实 submit)
# ---------------------------------------------------------------------------


def test_policy_file_loaded_denies_bash(ws: Path) -> None:
    praxis_dir = ws / ".praxis"
    praxis_dir.mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="bash", decision="deny"),))
    (praxis_dir / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    session = open_session(
        ws, ScriptedAdapter([script_call("c1", "bash", {"command": "echo hi"}), script_stop("done")])
    )
    try:
        result = asyncio.run(session.submit("run it"))
        assert result.status is TurnStatus.COMPLETED
        item = tool_result_for(session, "c1")
        assert item.payload["status"] == "denied"
        assert "rule: tool 'bash' denied" in str(item.payload.get("error", {}).get("message"))
    finally:
        session.close()


def test_always_update_persists_and_roundtrips(ws: Path) -> None:
    adapter = [script_call("c1", "bash", {"command": "echo hi"}), script_stop("done")]
    session = open_session(ws, ScriptedAdapter(adapter))
    try:
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="bash", decision="deny"), destination="always")
        )
        result = asyncio.run(session.submit("run it"))
        assert result.status is TurnStatus.COMPLETED
        assert tool_result_for(session, "c1").payload["status"] == "denied"
    finally:
        session.close()
    path = permissions_file(ws)
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["approval"] == "on-request"
    assert {"pattern": "bash", "decision": "deny"} in data["tools"]
    # 重新打开:文件即策略声明,bash 依旧 denied(无需再授权)
    session2 = open_session(ws, ScriptedAdapter(adapter))
    try:
        result2 = asyncio.run(session2.submit("run it again"))
        assert result2.status is TurnStatus.COMPLETED
        item2 = tool_result_for(session2, "c1")
        assert item2.payload["status"] == "denied"
        assert "rule: tool 'bash' denied" in str(item2.payload.get("error", {}).get("message"))
    finally:
        session2.close()


def test_session_update_not_persisted(ws: Path) -> None:
    session = open_session(
        ws, ScriptedAdapter([script_call("c1", "bash", {"command": "echo hi"}), script_stop("done")])
    )
    try:
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="bash", decision="deny"), destination="session")
        )
        result = asyncio.run(session.submit("run it"))
        assert result.status is TurnStatus.COMPLETED
        assert tool_result_for(session, "c1").payload["status"] == "denied"  # 本会话生效
    finally:
        session.close()
    assert not permissions_file(ws).exists()  # session 授权永不落盘


def test_r11_readonly_always_write_grant_no_file_session_still_usable(ws: Path) -> None:
    # (a) 行为级:read-only + always write PathRule → 抛 ValueError 且**不写文件**
    # (持久化在 apply_update 返回之后,异常使落盘整体跳过);会话不砖化,
    # 随后的合法 always 更新照常生效并落盘。
    session = open_session(
        ws,
        ScriptedAdapter([script_call("c1", "bash", {"command": "echo hi"}), script_stop("done")]),
        policy=PermissionPolicy(profile="read-only"),
    )
    try:
        with pytest.raises(ValueError, match="read-only"):
            session.update_permission(
                PermissionUpdate(rule=PathRule(path=str(ws / "sub"), access="write"), destination="always")
            )
        assert not permissions_file(ws).exists()
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="bash", decision="deny"), destination="always")
        )
        result = asyncio.run(session.submit("run it"))
        assert result.status is TurnStatus.COMPLETED
        assert tool_result_for(session, "c1").payload["status"] == "denied"
    finally:
        session.close()
    data = json.loads(permissions_file(ws).read_text(encoding="utf-8"))
    assert data["profile"] == "read-only"
    assert data["filesystem"] == []  # 被拒的 write grant 既不在内存也不在盘
    assert {"pattern": "bash", "decision": "deny"} in data["tools"]
    # 重开(含只读面):文件合法可加载,工作区未被砖化
    session2 = open_session(ws, ScriptedAdapter([]))
    session2.close()


def test_r13_session_grant_never_persisted_when_always_follows(ws: Path) -> None:
    # (a) 混合序列:session 授权(ToolRule allow + PathRule read)先,always 授权后——
    # 落盘文件必须只含 always 规则;重开后 session 授权随会话消亡(always 仍在)。
    script = [script_call("c1", "probe"), script_stop("t1")]
    session = open_session(ws, ScriptedAdapter(script), tools=(probe_tool(),))
    try:
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="probe", decision="allow"), destination="session")
        )
        session.update_permission(
            PermissionUpdate(rule=PathRule(path=str(ws / "sub"), access="read"), destination="session")
        )
        assert not permissions_file(ws).exists()  # session-only:不写文件
        r1 = asyncio.run(session.submit("go"))
        assert r1.status is TurnStatus.COMPLETED
        assert tool_result_for(session, "c1").payload["status"] == "ok"  # session 授权内存生效
        session.update_permission(
            PermissionUpdate(rule=NetworkRule(domain="ok.com", decision="allow"), destination="always")
        )
    finally:
        session.close()
    data = json.loads(permissions_file(ws).read_text(encoding="utf-8"))
    assert data["tools"] == []  # R13:session ToolRule 授权绝不静默升级落盘
    assert data["filesystem"] == []  # session PathRule 授权同样不上盘
    assert data["network"]["rules"] == [{"domain": "ok.com", "decision": "allow"}]  # always 在
    session2 = open_session(ws, ScriptedAdapter(script), tools=(probe_tool(),))
    try:
        r2 = asyncio.run(session2.submit("go after reopen"))
        assert r2.status is TurnStatus.PAUSED  # session 授权随会话消亡:probe 回到 fallback ask
        assert [a.call_id for a in r2.pending_approvals] == ["c1"]
    finally:
        session2.close()


def test_r13_always_rules_fold_in_order_with_session_between(ws: Path) -> None:
    # (d) 多条 always 按序折叠;夹在中间的 session 授权不出现在文件。
    session = open_session(ws, ScriptedAdapter([]))
    try:
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="bash", decision="deny"), destination="always")
        )
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="write", decision="deny"), destination="session")
        )
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="read", decision="ask"), destination="always")
        )
    finally:
        session.close()
    data = json.loads(permissions_file(ws).read_text(encoding="utf-8"))
    assert data["tools"] == [
        {"pattern": "bash", "decision": "deny"},
        {"pattern": "read", "decision": "ask"},
    ]  # 顺序 = always_rules 折叠序;session 的 write-deny 不在盘上


def test_once_grant_effective_cleared_after_batch(ws: Path) -> None:
    adapter = [
        script_call("c1", "probe"),
        script_stop("turn1 done"),
        script_call("c2", "probe"),
        script_stop("turn2 never reached"),
    ]
    session = open_session(ws, ScriptedAdapter(adapter), tools=(probe_tool(),))
    try:
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="probe", decision="allow"), destination="once")
        )
        r1 = asyncio.run(session.submit("go 1"))
        assert r1.status is TurnStatus.COMPLETED  # once 授权:本批放行
        assert tool_result_for(session, "c1").payload["status"] == "ok"
        r2 = asyncio.run(session.submit("go 2"))  # _execute finally 已清除 once
        assert r2.status is TurnStatus.PAUSED
        assert [approval.call_id for approval in r2.pending_approvals] == ["c2"]
        assert not permissions_file(ws).exists()  # once 永不落盘
    finally:
        session.close()


def test_mode_bypass_orthogonal_rules_survive(ws: Path) -> None:
    # C5:mode=bypass 不改 policy.approval、不碰预授权规则;bypass 免疫规则 deny(第 1 步先)。
    policy = PermissionPolicy(tools=(ToolRule(pattern="probe", decision="deny"),))
    session = open_session(
        ws, ScriptedAdapter([script_call("c1", "probe"), script_stop("x")]), tools=(probe_tool(),),
        policy=policy, mode="bypass",
    )
    try:
        result = asyncio.run(session.submit("go"))
        assert result.status is TurnStatus.COMPLETED
        assert tool_result_for(session, "c1").payload["status"] == "denied"
        session.update_permission(
            PermissionUpdate(rule=NetworkRule(domain="ok.com", decision="allow"), destination="always")
        )
    finally:
        session.close()
    data = json.loads(permissions_file(ws).read_text(encoding="utf-8"))
    assert data["approval"] == "on-request"  # bypass 永不进 policy/永不落盘
    assert {"pattern": "probe", "decision": "deny"} in data["tools"]  # 预授权规则保持
    assert {"domain": "ok.com", "decision": "allow"} in data["network"]["rules"]
    # 切回默认(on-request)重开:deny 规则依旧生效
    session2 = open_session(
        ws, ScriptedAdapter([script_call("c2", "probe"), script_stop("y")]), tools=(probe_tool(),)
    )
    try:
        result2 = asyncio.run(session2.submit("go again"))
        assert result2.status is TurnStatus.COMPLETED
        assert tool_result_for(session2, "c2").payload["status"] == "denied"
    finally:
        session2.close()


def test_explicit_policy_param_overrides_file(ws: Path) -> None:
    praxis_dir = ws / ".praxis"
    praxis_dir.mkdir()
    (praxis_dir / "permissions.json").write_text(
        PermissionPolicy(network=NetworkPolicy(decision="deny")).model_dump_json(), encoding="utf-8"
    )

    def adapter() -> ScriptedAdapter:
        return ScriptedAdapter([script_call("c1", "probe", {"url": _URL}), script_stop("done")])

    session_a = open_session(ws, adapter(), tools=(url_tool(),))
    try:
        result_a = asyncio.run(session_a.submit("fetch"))
        assert result_a.status is TurnStatus.COMPLETED
        item = tool_result_for(session_a, "c1")
        assert item.payload["status"] == "denied"  # 文件策略:network deny 生效
        assert "network denied" in str(item.payload.get("error", {}).get("message"))
    finally:
        session_a.close()
    session_b = open_session(ws, adapter(), tools=(url_tool(),), policy=PermissionPolicy())
    try:
        result_b = asyncio.run(session_b.submit("fetch"))
        assert result_b.status is TurnStatus.PAUSED  # 显式参数 > 文件:默认 ask
    finally:
        session_b.close()


@pytest.mark.parametrize("bad_text", ["{ not json", '{"profile": "turbo"}', '{"nope": 1}', "[]"])
def test_bad_policy_file_rejected_at_boundary(ws: Path, bad_text: str) -> None:
    praxis_dir = ws / ".praxis"
    praxis_dir.mkdir()
    (praxis_dir / "permissions.json").write_text(bad_text, encoding="utf-8")
    with pytest.raises(ValueError):
        open_session(ws, ScriptedAdapter([]))


def test_invalid_mode_rejected(ws: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        open_session(ws, ScriptedAdapter([]), mode="turbo")


# ---------------------------------------------------------------------------
# SDK 出口(R6-7)
# ---------------------------------------------------------------------------


def test_sdk_reexports_update_surface() -> None:
    for name in ("PermissionUpdate", "PathRule", "ToolRule", "NetworkRule", "PermissionMode", "apply_update"):
        assert name in sdk_pkg.__all__, f"sdk.__all__ missing {name}"
        assert hasattr(sdk_pkg, name), f"sdk missing attribute {name}"


# ---------------------------------------------------------------------------
# T15:always 落盘批量化——一批 always 只写一次文件;预验全覆盖;IO 失败回滚
# ---------------------------------------------------------------------------


def _counting_writes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """计数探针:monkeypatch 原子写助手(控制器裁决的钉法),透传真实写。"""
    from praxis.core import session as session_module

    writes: list[Path] = []
    real = session_module._atomic_write_text

    def probe(path: Path, content: str) -> None:
        writes.append(path)
        real(path, content)

    monkeypatch.setattr(session_module, "_atomic_write_text", probe)
    return writes


def test_always_batch_persists_once_and_roundtrips(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # brief ①:一批 3 条 always NetworkRule → 文件写次数=1,终态与逐条应用等价。
    writes = _counting_writes(monkeypatch)
    script = [script_call("c1", "probe"), script_stop("done")]
    session = open_session(ws, ScriptedAdapter(script), tools=(probe_tool(),))
    try:
        paused = asyncio.run(session.submit("go"))
        assert paused.status is TurnStatus.PAUSED
        updates = [
            PermissionUpdate(rule=NetworkRule(domain=f"d{i}.com", decision="allow"), destination="always")
            for i in range(3)
        ]
        result = asyncio.run(
            session.resume(paused.turn_id, approval={"c1": "allow"}, permission_updates=updates)
        )
        assert result.status is TurnStatus.COMPLETED
        assert len(writes) == 1  # 批尾单次 _persist_policy(旧实现逐条写 3 次)
        assert result.notices == ()
        # 终态与逐条 apply_update 折叠等价(纯代数参照)。
        reference = base_ctx(ws)
        for update in updates:
            reference = apply_update(reference, update)
        assert session.permissions.policy.network.rules == reference.policy.network.rules
        assert session.permissions.always_rules == reference.always_rules
        notice_items = [item for item in session.items() if item.kind == "permission_notice"]
        assert not notice_items
        assert session.result(paused.turn_id).notices == result.notices
    finally:
        session.close()
    data = json.loads(permissions_file(ws).read_text(encoding="utf-8"))
    assert data["network"]["rules"] == [
        {"domain": f"d{i}.com", "decision": "allow"} for i in range(3)
    ]
    # round-trip 重开:文件即声明,三条规则原序生效。
    session2 = open_session(ws, ScriptedAdapter([script_stop("x")]), tools=(probe_tool(),))
    try:
        assert session2.permissions.policy.network.rules == reference.policy.network.rules
    finally:
        session2.close()


def test_always_batch_second_invalid_zero_writes_zero_memory(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # brief ②:批中第 2 条非法(read-only + write PathRule)→ 预验全覆盖,
    # 零落盘零内存变更零 transition(校验先于 transition 的既有纪律)。
    writes = _counting_writes(monkeypatch)
    session = open_session(
        ws,
        ScriptedAdapter([script_call("c1", "probe"), script_stop("done")]),
        tools=(probe_tool(),),
        policy=PermissionPolicy(profile="read-only"),
    )
    try:
        paused = asyncio.run(session.submit("go"))
        assert paused.status is TurnStatus.PAUSED
        before = session.permissions
        updates = [
            PermissionUpdate(rule=NetworkRule(domain="ok.com", decision="allow"), destination="always"),
            PermissionUpdate(rule=PathRule(path=str(ws / "sub"), access="write"), destination="always"),
        ]
        with pytest.raises(ValueError, match="read-only"):
            asyncio.run(
                session.resume(paused.turn_id, approval={"c1": "allow"}, permission_updates=updates)
            )
        assert writes == []
        assert session.permissions is before  # 零内存变更(第一条合法也不生效)
        assert not permissions_file(ws).exists()
        assert session.status(paused.turn_id).status == "paused"  # 零 transition
    finally:
        session.close()


def test_always_batch_persist_io_failure_rolls_back_memory(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # brief ③:内存 apply 成功后落盘失败(IO 注错)→ 回滚到调用前内存 ctx,
    # 无"内存已放宽、文件没记住"分叉。turn 留在 RUNNING 孤儿(校验序:
    # transition 先于授权落地),由下次 open_session 的 sweep 收编 interrupted。
    from praxis.core import session as session_module

    real = session_module._atomic_write_text

    def boom(path: Path, content: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(session_module, "_atomic_write_text", boom)
    session = open_session(
        ws, ScriptedAdapter([script_call("c1", "probe"), script_stop("done")]), tools=(probe_tool(),)
    )
    try:
        paused = asyncio.run(session.submit("go"))
        assert paused.status is TurnStatus.PAUSED
        before = session.permissions
        with pytest.raises(OSError, match="disk full"):
            asyncio.run(
                session.resume(
                    paused.turn_id,
                    approval={"c1": "allow"},
                    permission_updates=[
                        PermissionUpdate(rule=NetworkRule(domain="ok.com", decision="allow"), destination="always")
                    ],
                )
            )
        assert not any(item.kind == "permission_notice" for item in session.items())
        assert session.permissions is before  # 回滚:身份级还原
        assert not permissions_file(ws).exists()
        # 会话不砖化:IO 恢复后合法 always 更新照常生效并落盘。
        monkeypatch.setattr(session_module, "_atomic_write_text", real)
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="probe", decision="allow"), destination="always")
        )
        assert permissions_file(ws).exists()
    finally:
        session.close()


def test_update_permission_persist_false_defers_disk(ws: Path) -> None:
    # 公开面 persist=False:内存生效 + D9 披露照常,落盘由调用方(批尾)负责。
    session = open_session(ws, ScriptedAdapter([]))
    try:
        rule = NetworkRule(domain="ok.com", decision="allow")
        notice = session.update_permission(
            PermissionUpdate(rule=rule, destination="always"), persist=False
        )
        assert notice is None
        assert session.permissions.policy.network.rules == (rule,)
        assert session.permissions.always_rules == (rule,)
        assert not permissions_file(ws).exists()
    finally:
        session.close()


def test_mode_switch_preserves_rules_and_rechecks_the_current_approval(ws: Path) -> None:
    declared = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    initial = permissions_file(ws)
    initial.parent.mkdir(parents=True, exist_ok=True)
    initial.write_text(declared.model_dump_json(), encoding="utf-8")
    disk = initial.read_bytes()
    call = ToolCall("pending-write", "write", {"path": "denied.txt", "content": "no"})
    responses = [
        ModelResponse("", (call,), Usage(1, 1), "tool_calls"),
        ModelResponse("handled", (), Usage(1, 1), "stop"),
    ]
    session = open_session(ws, ScriptedAdapter(responses))
    try:
        session.update_permission(
            PermissionUpdate(rule=ToolRule(pattern="read", decision="allow"), destination="session"),
        )
        paused = asyncio.run(session.submit("Write it."))
        request, = paused.pending_approvals
        session.record_approval(paused.turn_id, request.request_seq, "allow")
        before = session.permissions
        assert session.set_permission_mode("never") == "never"
        assert session.permissions.policy is before.policy
        assert session.permissions.session_rules == before.session_rules
        with pytest.raises(ValueError, match="permission mode"):
            session.set_permission_mode("always")
        assert session.permissions.mode == "never"
        result = asyncio.run(session.resume(paused.turn_id))
        assert result.status is TurnStatus.COMPLETED and result.output == "handled"
        assert not (ws / "denied.txt").exists()
        consumed = [item.payload for item in session.items() if item.kind == ItemKind.APPROVAL_CONSUMED]
        assert consumed[0]["outcome"] == "stale_revision"
        assert session.set_permission_mode("bypass") == "bypass"
        assert session.set_permission_mode("on-request") == "on-request"
        assert session.permissions.session_rules == before.session_rules
        assert initial.read_bytes() == disk
    finally:
        session.close()
