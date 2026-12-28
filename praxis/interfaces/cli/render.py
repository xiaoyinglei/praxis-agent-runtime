"""CLI 读端渲染:Item 日志 → 一行人读文本,fail-open,永不抛(B1 读端最后一环)。

kind 是开放集合(protocol/items.py):未知 kind 不报错、不丢弃,降级为
``[kind] payload keys: [...]`` 摘要;已知 kind 遇畸形 payload 同样降级。
log/status 等展示路径因此永远不会因一条脏记录报废整个会话。
"""

from __future__ import annotations

from collections.abc import Mapping

from praxis.interfaces.sdk import Item, ItemKind, ToolPreview
from praxis.protocol.json import canonical_json

_PREVIEW_LIMIT = 100


def render_tool_preview(preview: ToolPreview, *, queried: bool) -> str:
    """Show publication and discovery separately from runtime authorization."""
    lines = [
        f"Offline initial request · {preview.tool_mode} · approval {preview.permission_mode}",
        f"{len(preview.published)} published · {preview.openai_tool_bytes:,} bytes of OpenAI tool definitions",
        "Before MCP discovery and model limits. Targets still require permission.",
        "",
        f"{'Tool':<28} {'Source':<10} {'Group':<14} Reason",
    ]
    for tool in preview.tools:
        lines.append(f"{tool.name:<28} {tool.source:<10} {tool.group or '-':<14} {tool.reason}")
    for server in preview.mcp_servers:
        lines.append(f"{server.name:<28} {'mcp':<10} {server.transport:<14} {server.state}")
    page = preview.search
    if page is not None:
        lines.extend(("", "Next request    " + (", ".join(page.next_request) or "no new definitions")))
        if page.already_available:
            lines.append("Already visible " + ", ".join(page.already_available))
        if page.unmatched:
            lines.append("Unmatched       " + ", ".join(repr(name) for name in page.unmatched))
        if page.next_offset is not None:
            lines.append(f"More results    --offset {page.next_offset}")
    elif queried:
        lines.append("Discovery is unavailable. All allowed local definitions are already published.")
    return "\n".join(lines)


def render_item(item: Item, *, tool_details: bool = False) -> str:
    """单条 item 的安全渲染:任何输入都返回字符串,绝不向上抛。"""
    try:
        title = f"{item.seq:>6}  {_dispatch(item)}"
        if tool_details and item.kind == ItemKind.TOOL_RESULT and (detail := _result_text(item.payload)):
            return title + "\n" + detail
        return title
    except Exception:  # noqa: BLE001 — B1 读端契约:渲染失败降级,不炸调用方
        return f"{item.seq:>6}  {_fallback(item)}"


def _fallback(item: Item) -> str:
    """未知 kind / 渲染异常的统一降级:kind + payload 键名摘要。"""
    try:
        kind = str(item.kind)
    except Exception:  # noqa: BLE001
        kind = "?"
    try:
        keys = sorted(str(key) for key in item.payload)
    except Exception:  # noqa: BLE001
        keys = []
    body = f"payload keys: [{', '.join(keys)}]" if keys else "(no payload keys)"
    return f"[{kind}] {body}"


def _dispatch(item: Item) -> str:
    payload = item.payload
    kind = item.kind
    if kind == ItemKind.USER_MESSAGE:
        return f"user: {_preview(_str_field(payload, 'text'))}"
    if kind == ItemKind.STEERING:
        return f"steer: {_preview(_str_field(payload, 'text'))}"
    if kind in (ItemKind.CHILD_ALLOCATION, ItemKind.CHILD_RESULT):
        state = "allocated" if kind == ItemKind.CHILD_ALLOCATION else _str_field(payload, "status", "?")
        return (
            f"subagent {_str_field(payload, 'child_thread_id')} [{state}] "
            f"mode={_str_field(payload, 'workspace_mode')} turn={_str_field(payload, 'child_root_turn_id')}"
        )
    if kind == ItemKind.MODEL_RESPONSE:
        return _render_model_response(payload)
    if kind in (ItemKind.MODEL_BUDGET_CLAIM, ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED):
        return _render_model_budget(item)
    if kind == ItemKind.TOOL_DISPATCH:
        return (
            f"tool_dispatch {_str_field(payload, 'name')} call={_str_field(payload, 'call_id')} "
            f"digest={_short_digest(payload)}"
        )
    if kind == ItemKind.TOOL_RESULT:
        meta = payload.get("evidence")
        if (
            payload.get("name") == "integrate_child_workspace"
            and isinstance(meta, Mapping)
            and meta.get("action") == "inspect"
            and isinstance(meta.get("bundle_id"), str)
            and isinstance(paths := meta.get("paths"), tuple)
            and isinstance(conflicts := meta.get("parent_conflicts"), tuple)
        ):
            return (
                f"tool_result integrate_child_workspace call={_str_field(payload, 'call_id')} "
                f"[{_str_field(payload, 'status', '?')}] inspect {_str_field(meta, 'child_thread_id')} "
                f"bundle={meta['bundle_id']} paths={len(paths)} "
                f"parent_conflicts={len(conflicts)}"
            )
        return (
            f"tool_result {_str_field(payload, 'name')} call={_str_field(payload, 'call_id')} "
            f"[{_str_field(payload, 'status', '?')}] {_preview(_result_text(payload))}"
        )
    if kind == ItemKind.TURN_STATUS:
        reason = _str_field(payload, "reason")
        tail = f" ({reason})" if reason else ""
        return f"turn {_str_field(payload, 'from', '?')}→{_str_field(payload, 'to', '?')}{tail}"
    if kind == ItemKind.APPROVAL_REQUEST:
        effects = _str_field(payload, "effects", "") or _joined_effects(payload)
        tail = f" effects={effects}" if effects else ""
        return (
            f"approval_request {_str_field(payload, 'name')} "
            f"call={_str_field(payload, 'call_id')} digest={_short_digest(payload)}{tail}"
        )
    if kind == ItemKind.APPROVAL_REVIEW:
        phase = _str_field(payload, "phase")
        request_seq = payload.get("request_seq")
        if phase == "started":
            return f"automatic review request=#{request_seq} started"
        verdict = _str_field(payload, "decision", "?")
        model = _str_field(payload, "model", "reviewer")
        reason = _preview(_str_field(payload, "reason"))
        return f"automatic review request=#{request_seq} [{model}: {verdict}] {reason}"
    if kind == ItemKind.APPROVAL_DECISION:
        return (
            f"approval_decision call={_str_field(payload, 'call_id')} "
            f"verdict={_str_field(payload, 'decision', '?')} source={_str_field(payload, 'source', 'human')}"
        )
    if kind == ItemKind.PERMISSION_NOTICE:
        return f"notice: {_str_field(payload, 'text')}"
    if kind == ItemKind.APPROVAL_CONSUMED:
        return f"approval_consumed request_seq={payload.get('request_seq')} outcome={_str_field(payload, 'outcome')}"
    if kind == ItemKind.SUMMARY:
        return f"summary: {_preview(_str_field(payload, 'text'))}"
    if kind == ItemKind.COMPACTION_BOUNDARY:
        low = payload.get("covered_from")
        high = payload.get("covered_to")
        if isinstance(low, int) and isinstance(high, int) and not isinstance(low, bool):
            return f"compaction_boundary covers seq {low}..{high}"
        return _fallback(item)
    return _fallback(item)


def _render_model_budget(item: Item) -> str:
    payload = item.payload
    claim_id = _str_field(payload, "claim_id")
    if len(claim_id) != 32 or any(char not in "0123456789abcdef" for char in claim_id):
        return _fallback(item)
    prefix = f"budget claim={claim_id}"
    if item.kind == ItemKind.MODEL_BUDGET_DISPATCH:
        return f"{prefix} dispatch committed, usage pending"

    outcome = payload.get("outcome")
    if item.kind == ItemKind.MODEL_BUDGET_SETTLED:
        if outcome == "unknown":
            return f"{prefix} usage unknown, reservation retained"
        if outcome == "not_sent":
            return f"{prefix} request stayed local, reservation released"
        if outcome != "settled":
            return _fallback(item)

    tokens, cost = payload.get("tokens"), payload.get("cost_micros")
    if type(tokens) is not int or type(cost) is not int or tokens < 0 or cost < 0:
        return _fallback(item)
    amounts = f"tokens={tokens} cost_micros={cost}"
    if item.kind == ItemKind.MODEL_BUDGET_SETTLED:
        return f"{prefix} usage settled {amounts}"
    purpose = _str_field(payload, "purpose")
    if purpose not in ("sampling", "compaction"):
        return _fallback(item)
    model = _preview(" ".join(_str_field(payload, "model").split())) or "?"
    claim = f"{prefix} {purpose} model={model} reserved {amounts}"
    source = payload.get("source")
    if source not in ("scripted", "bpe", "utf8_bytes", "unbounded_metrics"):
        return claim
    claim += f" source={source}"
    for field in ("input_tokens", "output_tokens"):
        value = payload.get(field)
        if type(value) is int and value >= 0:
            claim += f" {field}={value}"
    return claim


def _render_model_response(payload: Mapping[str, object]) -> str:
    content = _preview(_str_field(payload, "content")) or "(no text)"
    calls = _tool_call_names(payload)
    if calls:
        return f"model: {content} → calls: {', '.join(calls)}"
    return f"model: {content}"


def _tool_call_names(payload: Mapping[str, object]) -> list[str]:
    """model_response.tool_calls → ["name(call_id)"];畸形条目跳过(B1:读端不校验)。"""
    raw_calls = payload.get("tool_calls")
    names: list[str] = []
    if isinstance(raw_calls, (list, tuple)):
        for entry in raw_calls:
            if not isinstance(entry, Mapping):
                continue
            call_id = entry.get("call_id")
            name = entry.get("name")
            if isinstance(name, str):
                names.append(f"{name}({call_id})" if isinstance(call_id, str) else name)
    return names


def _joined_effects(payload: Mapping[str, object]) -> str:
    raw_effects = payload.get("effects")
    if isinstance(raw_effects, (list, tuple)):
        return ",".join(str(effect) for effect in raw_effects)
    return ""


def _result_text(payload: Mapping[str, object]) -> str:
    parts = []
    if "output" in payload:
        output = payload["output"]
        parts.append(output if isinstance(output, str) else canonical_json(output))
    error = payload.get("error")
    if isinstance(error, Mapping):
        parts.append(f"{error.get('code')}: {error.get('message')}")
    return " | ".join(parts)


def _str_field(payload: Mapping[str, object], key: str, default: str = "") -> str:
    value = payload.get(key)
    return value if isinstance(value, str) else default


def _short_digest(payload: Mapping[str, object]) -> str:
    digest = _str_field(payload, "input_hash")
    return digest[:12] if digest else "?"


def _preview(text: str, limit: int = _PREVIEW_LIMIT) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"
