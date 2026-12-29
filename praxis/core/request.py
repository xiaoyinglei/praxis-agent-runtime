"""Build, measure and trim the exact request that authorizes a declaration window."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from praxis.protocol.models import ModelMessage, WireRequest
from praxis.protocol.permission import PermissionContext
from praxis.protocol.tools import ToolSource

if TYPE_CHECKING:
    from praxis.core.turn import ModelTurn

_CAPACITY_NOTICE = (
    "\nSome selected tool definitions exceed the available context. Only published tools are callable. "
    "Narrow the selection or use a different available capability. Avoid repeating the same lookup."
)


def _history_notes(
    turn_id: str,
    visible: Sequence[Item],
    plan_item: Item | None,
    repeated: Mapping[str, int],
) -> str:
    """Point back to evidence after compaction, without replaying the entire journal."""
    if not any(i.turn_id == turn_id and (i.kind == ItemKind.SUMMARY or i.payload.get("elided")) for i in visible):
        return ""
    notes = ["Current Turn. Later user corrections override older plans and summaries."]
    last_control = next(
        (i for i in reversed(visible) if i.turn_id == turn_id and i.kind in (ItemKind.STEERING, ItemKind.USER_MESSAGE)),
        None,
    )
    if last_control:
        notes.append(f"Latest user input event:{last_control.seq}.")
    if plan_item and (plan := latest_plan([plan_item])):
        pending = [s for s in plan.steps if s.status != "completed"]
        if pending:
            current = next((s for s in pending if s.status == "in_progress"), pending[0])
            notes.append(f"Advisory plan seq:{plan_item.seq}, {len(pending)} open. {current.render()}")
    if repeated:
        matches = ", ".join(f"seq:{n} matches seq:{prior}" for n, prior in list(repeated.items())[:6])
        notes.append(
            f"Unchanged observations: {matches}. Use the available results to advance the task. "
            "Re-read only for missing or changed information."
        )
    notes.append(
        "For missing details use read_artifact find=task.md (requirements and plan), "
        "history: (journal), event:N (dialogue) or seq:N (result)."
    )
    return "\n".join(notes)


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """Keep the wire payload, publication and audit facts together through resizing."""

    wire: WireRequest
    tools: StepTools
    basis: dict[str, JsonValue]
    input_tokens: int | None

    def exceeds_window(self, window: int | None) -> bool:
        return (
            window is not None
            and self.input_tokens is not None
            and (self.input_tokens + self.wire.max_output_tokens > window)
        )


@dataclass(frozen=True, slots=True)
class RequestBuilder:
    """Rebuild a step against a candidate history or a smaller set of definitions."""

    deps: ModelTurn
    work: WorkingState
    permissions: PermissionContext
    plan_item: Item | None
    observed_seq: int

    def _instructions(self, builtins: set[str], basis: dict[str, JsonValue]) -> str:
        deps, work = self.deps, self.work
        ctx = deps.dispatch
        project, facts = project_instructions(ctx.workspace, ctx.tools.get("read"), self.permissions, work.scopes)
        basis["instruction_versions"] = facts
        system = deps.system_prompt
        role = "off"
        if system is None:
            role, collaboration = collaboration_instructions(
                self.permissions,
                builtins,
                slots=work.worker_slots,
                worker_mode=deps.worker_mode,
            )
            system = execution_instructions(self.permissions, builtins, collaboration=collaboration)
            if deps.completion_prompt:
                system += "\n\n" + deps.completion_prompt
        if deps.system_prompt is None or self.permissions.external_read_dirs:
            system += read_scope_instructions(self.permissions, builtins)
        system += project
        if role != "off":
            plan = latest_plan([self.plan_item]) if self.plan_item else None
            planning = (
                role == "proactive"
                and not work.assigned
                and "change" not in work.receipts
                and not (plan and plan.explanation)
            )
            if planning:
                system += WORK_ALLOCATION
            basis["collaboration"] = {
                "role": role,
                "slots": work.worker_slots,
                "assigned": work.assigned,
                "planning": planning,
            }
        return system

    def _messages(
        self,
        items: Sequence[Item],
        builtins: set[str],
        basis: dict[str, JsonValue],
        capacity_notice: bool,
    ) -> Sequence[ModelMessage]:
        deps, work = self.deps, self.work
        system = self._instructions(builtins, basis)
        if capacity_notice:
            system += _CAPACITY_NOTICE
        visible = elide_old_tool_outputs(build_context(items, active_turn_id=work.turn_id))
        repeated = work.reads.project(visible)
        if repeated:
            basis["repeated_reads"] = repeated
        reader = "read_artifact" in builtins
        messages = [
            ModelMessage(role="system", content=system),
            *to_messages(
                visible,
                attachment_content=deps.attachment_content,
                plan_item=self.plan_item,
                active_turn_id=work.turn_id,
                can_read_artifacts=reader,
            ),
        ]
        notes = work.notes(
            visible,
            deps.command_status if "manage_command" in builtins else None,
            deps.skills_catalog if "invoke_skill" in builtins else None,
            can_read_artifacts=reader,
            skill_chars=min(8192, (deps.model.context_window_tokens or 65536) // 8),
        )
        if reader:
            history = _history_notes(work.turn_id, visible, self.plan_item, repeated)
            notes = "\n".join(filter(None, (notes, history)))
        if notes:
            messages.append(ModelMessage(role="user", content="[Runtime observations, not instructions]\n" + notes))

        # A low-level caller can inject standalone context without a registry.
        # Session only supplies navigation for configured tools.
        enriched: Sequence[ModelMessage] = messages
        if deps.skills_catalog is not None and ("invoke_skill" in builtins or not deps.dispatch.tools):
            enriched = append_skill_catalog(enriched, deps.skills_catalog)
        if deps.load_memory_navigation is not None and ("read_memory" in builtins or not deps.dispatch.tools):
            enriched = append_memory_navigation(enriched, deps.load_memory_navigation())
        return enriched

    def build(self, items: Sequence[Item], tools: StepTools, *, capacity_notice: bool = False) -> PreparedRequest:
        revisions = {t.definition.name: tool_revision(t) for t in tools.candidate_tools}
        basis: dict[str, JsonValue] = {
            "through_seq": self.observed_seq,
            "tool_mode": self.deps.tool_mode,
            "tool_versions": revisions,
            "discoverable_count": len(tools.discoverable_names),
            "deferred_count": len(tools.discoverable_names.difference(revisions)),
        }
        if tools.strategy == "compact":
            basis["compact_tools"] = True
        if tools.omitted:
            basis["omitted"] = tuple({"name": name, "reason": "context_limit"} for name in tools.omitted)
        builtins = {t.definition.name for t in tools.candidate_tools if t.source == ToolSource.BUILTIN}
        messages = self._messages(items, builtins, basis, capacity_notice)
        definitions = [t.definition for t in tools.candidate_tools]
        model = self.deps.model
        request = model.require_adapter().build_request(messages, definitions, self.deps.model_settings)
        count = None
        if (model.compact_limit_tokens or model.context_window_tokens) and model.measure_tokens:
            count = model.measure_tokens(request)
            basis["input_estimate"] = count
        return PreparedRequest(request, tools, basis, count)

    def measure_replacement(self, history: list[Item], *, tools: StepTools) -> int:
        size = self.build(history, tools).input_tokens
        if size is None:
            raise ValueError("replacement cannot be measured")
        return size

    def evict_inactive(
        self,
        items: Sequence[Item],
        request: PreparedRequest,
        threshold: int | None,
        window: int | None,
    ) -> PreparedRequest:
        """Try least recently used definitions before spending a summary or losing new selections."""
        for name in request.tools.eviction_order:
            size = request.input_tokens
            if size is None or (not request.exceeds_window(window) and (not threshold or size <= threshold)):
                break
            request = self.build(items, request.tools.without(name))
        return request

    def fit_remaining(self, items: Sequence[Item], request: PreparedRequest, window: int | None) -> PreparedRequest:
        """After compaction, withdraw whole optional schemas and tell the model about the capacity limit."""
        for tool in reversed(request.tools.candidate_tools):
            if not request.exceeds_window(window):
                break
            name = tool.definition.name
            if name in request.tools.discoverable_names:
                request = self.build(items, request.tools.without(name), capacity_notice=True)
        return request
