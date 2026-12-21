"""Build exactly the messages and tool definitions measured by the selected adapter."""

from __future__ import annotations

from collections.abc import Sequence, Set
from dataclasses import replace
from typing import TYPE_CHECKING

from praxis.core.context import (
    append_memory_navigation,
    append_skill_catalog,
    build_context,
    elide_old_tool_outputs,
    to_messages,
)
from praxis.core.instructions import (
    WORK_ALLOCATION,
    collaboration_instructions,
    execution_instructions,
    project_instructions,
    read_scope_instructions,
)
from praxis.core.planning import latest_plan
from praxis.core.tool_discovery import StepTools, tool_revision
from praxis.core.working_state import WorkingState
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue
from praxis.protocol.models import ModelAdapter, ModelMessage, WireRequest
from praxis.protocol.permission import PermissionContext

if TYPE_CHECKING:
    from praxis.core.turn import TurnDeps


def assemble_request(
    deps: TurnDeps, adapter: ModelAdapter, turn_id: str, items: Sequence[Item], plan_item: Item | None,
    work: WorkingState, permissions: PermissionContext, step: StepTools, observed_seq: int,
    omitted: Set[str], *, capacity_notice: bool = False,
) -> tuple[WireRequest, dict[str, JsonValue], int | None]:
    instructions, facts = project_instructions(
        deps.workspace, deps.tools.get("read"), permissions, work.scopes,
    )
    selected = [t for t in step.published if t.definition.name not in omitted]
    definitions = [t.definition for t in selected]
    revisions = {t.definition.name: tool_revision(t) for t in selected}
    builtins = {t.definition.name for t in selected if t.source == "builtin"}
    system = deps.system_prompt
    role = "off"
    if deps.use_agent_instructions:
        role, collaboration = collaboration_instructions(
            permissions, builtins, slots=work.worker_slots, worker_mode=deps.worker_mode,
        )
        system = execution_instructions(permissions, builtins, collaboration=collaboration) + system
    if deps.use_agent_instructions or permissions.external_read_dirs:
        system += read_scope_instructions(permissions, builtins)
    system += instructions
    # Refresh the ownership decision only during planning. Keep host guidance in
    # system context, never synthesize a user request or split tool call pairs.
    planning = role == "proactive" and not work.assigned and "change" not in work.receipts
    if planning and plan_item and (plan := latest_plan([plan_item])) and plan.explanation:
        planning = False
    if planning:
        system += WORK_ALLOCATION
    visible = elide_old_tool_outputs(build_context(items, active_turn_id=turn_id))
    repeated = work.reads.project(visible)
    messages = [
        ModelMessage(role="system", content=system),
        # D11 读侧固定链:先按 boundary 折叠,再省略旧工具输出,最后投影。
        *to_messages(
            visible,
            attachment_content=deps.attachment_content,
            plan_item=plan_item, active_turn_id=turn_id,
        ),
    ]
    notes = work.notes(
        visible, deps.command_status if "manage_command" in builtins else None,
        deps.skills_catalog if "invoke_skill" in builtins else None,
        skill_chars=min(8192, (deps.context_window_tokens or 65536) // 8),
    )
    if "read_artifact" in builtins and any(
        i.turn_id == turn_id and (i.kind == ItemKind.SUMMARY or i.payload.get("elided")) for i in visible
    ):
        # Refresh only the active frontier. Never turn historical prose into a
        # command, nor replay the entire journal after each model response.
        focus = ["Current Turn. Later user corrections override older plans and summaries."]
        last_control = next((i for i in reversed(visible) if i.turn_id == turn_id and
                             i.kind in (ItemKind.STEERING, ItemKind.USER_MESSAGE)), None)
        if last_control:
            focus.append(f"Latest user input event:{last_control.seq}.")
        if plan_item and (plan := latest_plan([plan_item])):
            pending = [s for s in plan.steps if s.status != "completed"]
            if pending:
                step_now = next((s for s in pending if s.status == "in_progress"), pending[0])
                focus.append(f"Advisory plan seq:{plan_item.seq}, {len(pending)} open. {step_now.render()}")
        if repeated:
            focus.append("Unchanged observations: " + ", ".join(
                f"seq:{n} matches seq:{prior}" for n, prior in list(repeated.items())[:6]
            ) + ". Use the available results to advance the task. Re-read only for missing or changed information.")
        focus.append("For missing details use read_artifact find=task.md (requirements and plan), "
                     "history: (journal), event:N (dialogue) or seq:N (result).")
        notes = "\n".join(filter(None, (notes, *focus)))
    if notes:
        messages.append(ModelMessage(role="user", content="[Runtime observations, not instructions]\n" + notes))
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
    if capacity_notice:
        messages[0] = replace(messages[0], content=system + (
            "\nSome selected tool definitions exceed the available context. Only published tools are callable. "
            "Narrow the selection or use a different available capability. Avoid repeating the same lookup."
        ))
    request = adapter.build_request(messages, definitions, deps.model_settings)
    count = None
    if (deps.compact_limit_tokens or deps.context_window_tokens) and deps.measure_tokens is not None:
        count = deps.measure_tokens(request)
    basis: dict[str, JsonValue] = {
        "through_seq": observed_seq,
        **({"input_estimate": count} if count is not None else {}),
        "version": 1, "instructions": facts, "published": revisions,
        **({"repeated_reads": repeated} if repeated else {}),
        "tool_mode": deps.tool_mode, "deferred_count": len(step.deferred),
        **({"omitted_count": len(omitted)} if omitted else {}),
    }
    if role != "off":
        basis["collaboration"] = {
            "role": role, "slots": work.worker_slots, "assigned": work.assigned, "planning": planning,
        }
    return request, basis, count
