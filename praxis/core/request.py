"""Build exactly the messages and tool definitions measured by the selected adapter."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from praxis.core.context import (
    append_memory_navigation,
    append_skill_catalog,
    build_context,
    elide_old_tool_outputs,
    to_messages,
)
from praxis.core.instructions import known_scopes, project_instructions
from praxis.core.observations import ReadObservations
from praxis.core.permission import tool_visible, visible_tools
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json
from praxis.protocol.models import ModelMessage
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    ResultStatus,
    Tool,
    ToolContentBlock,
    ToolDefinition,
    ToolResult,
    json_schema_input,
)

if TYPE_CHECKING:
    from praxis.core.turn import TurnDeps


def request_inputs(
    deps: TurnDeps, turn_id: str, items: Sequence[Item], plan_item: Item | None, reads: ReadObservations,
) -> tuple[list[ModelMessage], list[ToolDefinition], dict[str, JsonValue]]:
    permissions = deps.refresh_permissions() if deps.refresh_permissions else deps.permissions
    instructions, facts = project_instructions(
        deps.workspace, deps.tools.get("read"), permissions, known_scopes(items, turn_id),
    )
    visible = elide_old_tool_outputs(build_context(items, active_turn_id=turn_id))
    repeated = reads.project(visible)
    messages = [
        ModelMessage(role="system", content=deps.system_prompt + instructions),
        # D11 读侧固定链:先按 boundary 折叠,再省略旧工具输出,最后投影。
        *to_messages(
            visible,
            attachment_content=deps.attachment_content,
            plan_item=plan_item,
        ),
    ]
    # R-T7-1:skill 目录注入是本轮消息组装的**唯一** application point。
    # 同一份 enriched messages 既进 build_request,也进下面的压缩判定
    # (measure_request 测的就是真实出站体,不存在阈值盲区)。
    if deps.skills_catalog is not None:
        messages = list(append_skill_catalog(messages, deps.skills_catalog))
    # T12:memory 导航同纪律——append_skill_catalog 之后的唯一注入点。
    navigation = deps.memory_navigation
    if callable(navigation):
        navigation = navigation()
    if navigation is not None:
        messages = list(append_memory_navigation(messages, navigation))
    deferred = deps.defer_extensions
    known: dict[str, JsonValue] = {}
    if deferred:
        for item in items:
            if item.turn_id != turn_id:
                continue
            basis = item.payload.get("request_basis")
            if item.kind == ItemKind.MODEL_RESPONSE and isinstance(basis, Mapping):
                prior = basis.get("discovered")
                if isinstance(prior, Mapping):
                    known.update(prior)
            meta = item.payload.get("metadata")
            if (item.kind == ItemKind.TOOL_RESULT and item.payload.get("tool_name") == "discover_tools"
                    and item.payload.get("status") == "ok" and isinstance(meta, Mapping)
                    and isinstance(name := meta.get("extension"), str)):
                known[name] = meta.get("revision")
    available = visible_tools(deps.tools, permissions)
    definitions = []
    revisions: dict[str, JsonValue] = {}
    for tool in available:
        name = tool.definition.name
        if deferred and tool.source == "mcp" and known.get(name) != tool_revision(tool):
            continue
        definitions.append(tool.definition)
        revisions[name] = tool_revision(tool)
    return messages, definitions, {
        "version": 1, "instructions": facts, "published": revisions,
        **({"repeated_reads": repeated} if repeated else {}),
        "discovered": {name: rev for name, rev in known.items() if revisions.get(name) == rev},
    }


def tool_revision(tool: Tool) -> str:
    definition = tool.definition
    return hashlib.sha256(canonical_json((
        tool.source.value, definition.name, definition.description, definition.input_schema,
        sorted(effect.value for effect in tool.static_effects), tool.idempotent, tool.approval_binding,
    )).encode()).hexdigest()


def same_tool(basis: Mapping[str, JsonValue], tool: Tool) -> bool:
    catalog = basis.get("published")
    return (basis.get("version") == 1 and isinstance(catalog, Mapping)
            and catalog.get(tool.definition.name) == tool_revision(tool))


def discovery_tool(pool: Mapping[str, Tool]) -> Tool:
    schema: dict[str, JsonValue] = {
        "type": "object", "properties": {"name": {"type": "string", "minLength": 1}},
        "additionalProperties": False,
    }

    async def discover(args: Mapping[str, JsonValue], ctx: ToolExecContext) -> ToolResult:
        permissions = ctx.permissions
        choices = {name: tool for name, tool in pool.items() if tool.source == "mcp"
                   and permissions is not None and tool_visible(tool, permissions)}
        name = args.get("name")
        if name is None:
            text = canonical_json(sorted(choices))
            metadata: dict[str, JsonValue] = {}
        elif isinstance(name, str) and name in choices:
            tool = choices[name]
            metadata = {"extension": name, "revision": tool_revision(tool), "source": tool.source.value}
            text = canonical_json({**metadata, "description": tool.definition.description})
        else:
            return ToolResult("pending", "discover_tools", status=ResultStatus.ERROR, is_error=True,
                              error_code="unavailable", error_message="Extension unavailable")
        return ToolResult("pending", "discover_tools", (ToolContentBlock("text", {"text": text}),), metadata=metadata)

    return Tool(
        ToolDefinition("discover_tools", "List allowed MCP names with {}. Pass name to load its schema next step.",
                       schema),
        json_schema_input(schema), discover, frozenset(), lambda _: ResolvedUse(frozenset(), ()),
        idempotent=True, concurrency_safe=False, cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.CANCEL, timeout_seconds=5, max_model_output_bytes=8192,
    )
