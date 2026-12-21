"""update_plan 内置工具（B16：无截断计划投影）。

写侧规范化工具；读侧投影 praxis.core.planning.latest_plan。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast, get_args

from praxis.protocol.json import JsonValue, thaw_json
from praxis.protocol.plan import (
    MAX_PLAN_STEPS,
    MAX_PLAN_SUMMARY_CHARS,
    MAX_STEP_TITLE_CHARS,
    PlanStatus,
    PlanStep,
)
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
    ToolValidationError,
    json_schema_input,
)
from praxis.tools.builtins.filesystem import PENDING_TOOL_CALL_ID

# Derive status enum for JSON Schema — single source of truth with read side.
_STATUS_VALUES = list(get_args(PlanStatus))


# ---------------------------------------------------------------------------
# 输入校验器
# ---------------------------------------------------------------------------

_UPDATE_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plan": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_PLAN_STEPS,
            "items": {
                "type": "object",
                "properties": {
                    "step_id": {"type": "string", "maxLength": 80},
                    "step": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_STEP_TITLE_CHARS,
                    },
                    "status": {"enum": _STATUS_VALUES},
                },
                "required": ["status", "step"],
                "additionalProperties": False,
            },
        },
        "explanation": {
            "type": "string",
            "description": (
                "Briefly explain ownership, independent work that can start now, "
                "or a dependency that requires local execution."
            ),
            "maxLength": MAX_PLAN_SUMMARY_CHARS,
        },
    },
    "required": ["plan"],
    "additionalProperties": False,
}

_validate_schema = json_schema_input(_UPDATE_INPUT_SCHEMA)


def _validate_plan_input(
    arguments: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    args = _validate_schema(arguments)
    # Thaw before mutating: json_schema_input returns frozen mappingproxy/tuple
    raw_plan = list(thaw_json(args["plan"]))  # type: ignore[arg-type]
    if not isinstance(raw_plan, list):
        raise ToolValidationError(path="$.plan", message="plan must be a list")

    # Count in_progress steps (on the thawed view)
    in_progress_count = 0
    for entry in raw_plan:
        s = entry.get("status") if isinstance(entry, dict) else None
        if s == "in_progress":
            in_progress_count += 1
    if in_progress_count > 1:
        raise ToolValidationError(
            path="$.plan",
            message="At most one step can be in_progress at a time",
        )

    # Assign deterministic step_ids where missing
    for idx, entry in enumerate(raw_plan):
        if isinstance(entry, dict) and entry.get("step_id") is None:
            entry["step_id"] = f"step_{idx + 1}"

    # Replace the plan key with our thawed/mutated version
    result: dict[str, JsonValue] = dict(args)
    result["plan"] = raw_plan  # type: ignore[assignment]
    return result


# ---------------------------------------------------------------------------
# 工具构造
# ---------------------------------------------------------------------------

def create_update_plan_tool() -> Tool:
    """创建 update_plan 内置工具。"""

    async def run(
        arguments: Mapping[str, JsonValue],
        exec_ctx: ToolExecContext,  # noqa: ARG001 — unused, advisory-only tool
    ) -> ToolResult:
        validated = _validate_plan_input(arguments)
        plan = cast("list[dict[str, Any]]", validated["plan"])

        step_dicts: list[dict[str, str]] = []
        for e in plan:
            entry: dict[str, str] = {
                "step_id": cast("str", e.get("step_id")),
                "step": cast("str", e.get("step")),
                "status": cast("str", e.get("status")),
            }
            step_dicts.append(entry)

        metadata: dict[str, JsonValue] = {
            "accepted": True,
            "revision": len(plan),
            "authority": "advisory",
            "step_count": len(plan),
            "plan": step_dicts,  # type: ignore[dict-item]
        }
        explanation = validated.get("explanation")
        if isinstance(explanation, str) and explanation.strip():
            # Schema already enforces ≤800 chars; no truncation needed.
            metadata["explanation"] = explanation

        content_lines = [f"[update_plan] {len(plan)} steps"]
        if isinstance(explanation, str) and explanation.strip():
            content_lines.append(explanation)
        content_lines.extend(
            PlanStep(entry["step_id"], entry["step"], cast(PlanStatus, entry["status"])).render()
            for entry in step_dicts
        )

        text = "\n".join(content_lines)

        return ToolResult(
            tool_call_id=PENDING_TOOL_CALL_ID,
            tool_name="update_plan",
            content=(ToolContentBlock(type="text", data={"text": text}),),
            status=ResultStatus.OK,
            metadata=metadata,
        )

    return Tool(
        definition=ToolDefinition(
            name="update_plan",
            description=(
                "Update the current execution plan: record progress, "
                "mark steps as completed, and set at most one step to in_progress (the current focus). "
                "Independent work can proceed in parallel. A plan does not launch workers. "
                "Returns an advisory snapshot; ``revision`` is the step count of this "
                "submission (recency judgement uses item seq, not revision)."
            ),
            input_schema=_UPDATE_INPUT_SCHEMA,
        ),
        validate_input=lambda a: _validate_plan_input(a),
        run=run,
        static_effects=frozenset(),
        resolve_use=lambda _a: ResolvedUse(frozenset(), ()),
        idempotent=True,
        concurrency_safe=False,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.FINISH_CURRENT,
        timeout_seconds=5.0,
        max_model_output_bytes=50_000,
    )
