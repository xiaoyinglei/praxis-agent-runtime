"""core.compaction:自动压缩(Task 9 / D11/D15;B22 读侧收口;R-T9-2 声明窗口保护)。

钉死:
- 未超阈值 → 不写任何 item;
- 超阈值 → 只写 ``summary`` + ``compaction_boundary`` 两条,正文绝不复制(B22);
- **R-T9-2**:覆盖上界不得切断未闭合的声明窗口(否则后续结果会成为孤儿);
- 摘要模型异常/空摘要 → 返回 ``None`` 且绝不 fail turn;
- 同一个 Turn 可跨多个窗口，自动提交必须缩小实际请求。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from praxis.adapters.models.scripted import ScriptedAdapter
from praxis.adapters.models.tokenization import measure_request
from praxis.core.compaction import (
    COMPACT_VERSION,
    SUMMARY_MAX_OUTPUT_TOKENS,
    SUMMARY_PROMPT_MAX_CHARS,
    CompactionOutcome,
    default_compact_limit,
    default_summary_max_output_tokens,
    default_summary_prompt_max_chars,
    find_compacted_evidence,
    maybe_compact,
)
from praxis.core.context import build_context, checkpoint_digest, elide_old_tool_outputs, retained_digest, to_messages
from praxis.core.context_window import ContextWindow
from praxis.core.events import EventBus
from praxis.core.recovery import classify_pending
from praxis.core.statemachine import TurnStatus
from praxis.core.turn import TurnDeps, TurnState, run_turn
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import thaw_json
from praxis.protocol.models import (
    ModelMessage,
    ModelResponse,
    ModelSettings,
    ModelSpec,
    Usage,
    WireRequest,
)
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.tools import ToolDefinition
from praxis.store.artifacts import ArtifactStore
from praxis.store.log import ItemEntry, Store
from praxis.store.turns import create_turn
from tests.praxis.tool_facts import allow_permission, append_history

THREAD = "thread-1"
TURN = "turn-1"
LONG_BODY = "LONG-TOOL-OUTPUT-BODY " + "x" * 4096


def _measure(req: WireRequest) -> int:
    return measure_request(req).count


def _response(text: str) -> ModelResponse:
    return ModelResponse(
        content=text,
        tool_calls=(),
        usage=Usage(input_tokens=11, output_tokens=7),
        finish_reason="stop",
    )


def _summary_adapter(text: str = "SUMMARY-TEXT") -> ScriptedAdapter:
    return ScriptedAdapter([_response(text)])


def _seed(store: Store, entries: Sequence[ItemEntry], *, thread_id: str = THREAD) -> list[Item]:
    store.ensure_thread(thread_id)
    append_history(store, thread_id, "previous", entries)
    return store.read_items(thread_id)


def _basic_history() -> list[ItemEntry]:
    return [
        ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "hello"}),
        ItemEntry(
            kind=ItemKind.MODEL_RESPONSE,
            payload={
                "content": "use c1",
                "tool_calls": [{"type": "tool_call", "call_id": "c1", "name": "bash", "input": {}}],
            },
        ),
        ItemEntry(
            kind=ItemKind.TOOL_RESULT,
            payload={
                "call_id": "c1",
                "name": "bash",
                "output": LONG_BODY,
            },
        ),
        ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "again"}),
        ItemEntry(
            kind=ItemKind.MODEL_RESPONSE,
            payload={
                "content": "use c2",
                "tool_calls": [{"type": "tool_call", "call_id": "c2", "name": "read", "input": {}}],
            },
        ),
        ItemEntry(
            kind=ItemKind.TOOL_RESULT,
            payload={
                "call_id": "c2",
                "name": "read",
                "output": "short result",
            },
        ),
        ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "third"}),
        ItemEntry(kind=ItemKind.MODEL_RESPONSE, payload={"content": "final answer"}),
    ]


# ---------------------------------------------------------------------------
# 阈值(tests below limit)与 payload 形状
# ---------------------------------------------------------------------------


def test_below_limit_writes_nothing(store: Store, bus: EventBus) -> None:
    before = _seed(store, _basic_history())

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=_summary_adapter(),
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10**9,
            measure_tokens=_measure,
        )

    assert asyncio.run(run()) is None
    assert store.read_items(THREAD) == before


def test_writes_summary_and_boundary_only_and_never_copies_body(
    store: Store, bus: EventBus
) -> None:
    before = _seed(store, _basic_history())
    adapter = _summary_adapter("SUMMARY-TEXT")

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=2,
            measure_tokens=_measure,
        )

    outcome = asyncio.run(run())
    assert outcome is not None
    assert outcome.covered_from == 1
    assert outcome.covered_to == 8
    assert outcome.covered_from < outcome.covered_to
    assert outcome.summary_chars == len("SUMMARY-TEXT")
    assert outcome.usage is not None and outcome.usage.output_tokens == 7

    after = store.read_items(THREAD)
    assert len(after) == len(before) + 2
    summary, boundary = after[-2], after[-1]
    assert (summary.kind, boundary.kind) == (ItemKind.SUMMARY, ItemKind.COMPACTION_BOUNDARY)
    window_id = summary.payload["window_id"]
    assert isinstance(window_id, str) and len(window_id) == 32
    assert summary.payload == {
        "window_id": window_id,
        "text": "SUMMARY-TEXT",
        "covered_from": 1,
        "covered_to": 8,
        "source_through_seq": 10,
        "compact_version": COMPACT_VERSION,
        "model_id": "scripted",
        # H-1:摘要调用的 usage 随摘要 item 落库(D2 完整形状)。
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "cached_input_tokens": 0,
            "reasoning_tokens": 0,
            "source": "provider",
        },
    }
    assert boundary.payload == {
        "window_id": window_id,
        "previous_window_id": None,
        "algorithm_version": "v4",
        "retained_digest": retained_digest(before[8:]),
        "checkpoint_digest": checkpoint_digest(summary.payload, boundary.payload),
        "covered_from": 1,
        "covered_to": 8,
        "source_through_seq": 10,
        "retained_seqs": (9, 10),
        "covered_seqs": tuple(range(1, 9)),
    }

    # B22:压缩只新增 summary + boundary;长正文只留在原 item,绝不复制进新条目。
    new_payloads = json.dumps(
        [thaw_json(summary.payload), thaw_json(boundary.payload)], ensure_ascii=False
    )
    assert "LONG-TOOL-OUTPUT-BODY" not in new_payloads
    assert before[3].payload["output"] == LONG_BODY  # 原 item 未改

    # 读端折叠后:被覆盖的 1..8 不可见,tail 9/10 与 summary/boundary 保留。
    assert [item.seq for item in build_context(after)] == [9, 10, 11, 12]


def test_default_compact_limit_from_spec_or_override() -> None:
    spec = ModelSpec(model_id="m", context_window_tokens=100_000, max_output_tokens=8_000)
    assert default_compact_limit(spec) == 100_000 - 8_000 - 8192
    assert default_compact_limit(spec, reserve_output=1_000) == 100_000 - 8_000 - 1_000
    overridden = ModelSpec(
        model_id="m",
        context_window_tokens=100_000,
        max_output_tokens=8_000,
        auto_compact_token_limit=50_000,
    )
    assert default_compact_limit(overridden) == 50_000
    # 显式 0 是合法值("预算耗尽"),不得被 `or` 当成"没配"回落到窗口值。
    disabled = ModelSpec(
        model_id="m",
        context_window_tokens=100_000,
        max_output_tokens=8_000,
        auto_compact_token_limit=0,
    )
    assert default_compact_limit(disabled) == 0
    # 窗口预算耗尽 → 0(调用方把 0/None 都视为"不自动压缩")
    tiny = ModelSpec(model_id="m", context_window_tokens=10_000, max_output_tokens=9_000)
    assert default_compact_limit(tiny) == 0


def test_default_summary_max_output_tokens_respects_small_windows() -> None:
    big = ModelSpec(model_id="m", context_window_tokens=100_000, max_output_tokens=8_000)
    assert default_summary_max_output_tokens(big) == SUMMARY_MAX_OUTPUT_TOKENS
    small = ModelSpec(model_id="m", context_window_tokens=4_000, max_output_tokens=1_024)
    assert default_summary_max_output_tokens(small) == 1_024


def test_default_summary_prompt_max_chars_follows_context_window() -> None:
    """K-4:摘要提示词上限按窗口推导,小窗口模型不再被 16k 常量撑爆。"""
    big = ModelSpec(model_id="m", context_window_tokens=200_000, max_output_tokens=8_000)
    assert default_summary_prompt_max_chars(big) == SUMMARY_PROMPT_MAX_CHARS
    small = ModelSpec(model_id="m", context_window_tokens=4_000, max_output_tokens=1_024)
    assert default_summary_prompt_max_chars(small) == 1_000
    tiny = ModelSpec(model_id="m", context_window_tokens=3, max_output_tokens=2)
    assert default_summary_prompt_max_chars(tiny) == 1  # 不产生空 prompt


def test_shared_measurement_uses_turn_request_with_tools(store: Store) -> None:
    """K-1:turn 已测得的真实请求(含 tools)必须与压缩判定同口径。

    构造一个只有 tools 才超限的请求:旧实现内部重测"无 tools、无 system"的
    投影 → 判不超限 → 返回 None,而真实出站请求照发。现在传入 request 后必须
    在同一口径下压缩。
    """
    before = _seed(store, _basic_history())
    adapter = _summary_adapter("SUMMARY-TEXT")
    huge_tool = ToolDefinition(
        name="huge",
        description="x" * 60_000,  # 单凭 tools 就把请求撑过 limit
        input_schema={"type": "object", "properties": {}},
    )
    messages = to_messages(elide_old_tool_outputs(build_context(before)))
    projection = adapter.build_request(messages, (), ModelSettings())
    limit = _measure(projection)
    request = adapter.build_request(messages, [huge_tool], ModelSettings())
    measured = _measure(request)
    assert measured > limit

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=limit,
            keep_tail_items=2,
            measure_tokens=_measure,
            request=request,
            measured_tokens=measured,
        )

    outcome = asyncio.run(run())
    assert outcome is not None and outcome.compacted
    assert [i.kind for i in store.read_items(THREAD)].count(ItemKind.SUMMARY) == 1


def test_no_coverable_range_reports_skipped_without_writing(store: Store) -> None:
    """K-1:超限但无可覆盖区间 → compacted=False 的 outcome(不是 None),不写 item。"""
    before = _seed(
        store, [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "only"})]
    )
    adapter = _summary_adapter("UNUSED")
    request = adapter.build_request(
        [ModelMessage(role="user", content="x" * 100)], (), ModelSettings()
    )

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=1,
            keep_tail_items=8,  # 唯一 item 在保留尾部 → 无候选
            measure_tokens=_measure,
            request=request,
            measured_tokens=_measure(request),
        )

    outcome = asyncio.run(run())
    assert outcome is not None and outcome.compacted is False
    assert store.read_items(THREAD) == before


def test_summary_prompt_respects_injected_char_limit(store: Store) -> None:
    """K-4:composition 注入的字符上限原样生效(小窗口模型)。"""
    before = _seed(
        store,
        [
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "fits"}),
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "Z" * 50_000}),
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "after"}),
        ],
    )
    adapter = _summary_adapter()

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=0,
            summary_prompt_max_chars=256,
            measure_tokens=_measure,
        )

    outcome = asyncio.run(run())
    assert outcome is not None and outcome.compacted and outcome.covered_to == 1
    assert adapter.last_request is not None
    assert len(adapter.last_request.messages[0].content) <= 256


def test_compaction_keeps_unsent_history_and_active_user_input(store: Store) -> None:
    store.ensure_thread(THREAD)
    old, huge = store.append_items(THREAD, "previous", [
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "Small earlier observation."}),
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "Still needed: " + "Z" * 20_000}),
    ])
    (active,) = append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Preserve the original configuration byte for byte."}),
        ],
    )
    adapter = _summary_adapter()

    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=store.read_items(THREAD),
        limit_tokens=10, keep_tail_items=0, summary_prompt_max_chars=256, measure_tokens=_measure,
    ))
    assert result is not None and result.compacted
    assert (result.covered_from, result.covered_to) == (old.seq, old.seq)
    assert adapter.last_request is not None
    assert "Small earlier observation." in adapter.last_request.messages[0].content
    retained = {item.seq for item in build_context(store.read_items(THREAD), active_turn_id=TURN)}
    assert {huge.seq, active.seq} <= retained


@pytest.mark.parametrize("code", [0, 7])
def test_elided_command_preserves_exit_status_and_evidence_sequence(store: Store, code: int) -> None:
    items = _seed(
        store,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "test",
                            "name": "bash",
                            "input": {"command": "run-checks"},
                        }
                    ]
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "test",
                    "name": "bash",
                    "status": "ok",
                    "evidence": {"private": "do-not-copy"},
                    "output": {"text": LONG_BODY, "exit_code": code, "timed_out": False},
                },
            ),
        ],
    )
    adapter = _summary_adapter()
    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=items,
        limit_tokens=1, keep_tail_items=0, measure_tokens=_measure,
    ))
    assert result and result.compacted and adapter.last_request
    prompt = adapter.last_request.messages[0].content
    assert f"exit_code={code}" in prompt and f"seq:{items[-1].seq}" in prompt
    assert "do-not-copy" not in prompt and LONG_BODY not in prompt


def test_summary_input_keeps_exact_target_and_matching_tool_result_id(store: Store) -> None:
    items = _seed(
        store,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "write-1",
                            "name": "write",
                            "input": {"content": "x" * 10_000, "path": "src/new.py"},
                        }
                    ]
                },
            ),
            ItemEntry(ItemKind.TOOL_RESULT, {"call_id": "write-1", "name": "write", "output": "written"}),
        ],
    )
    adapter = _summary_adapter()
    outcome = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=items,
        limit_tokens=1, keep_tail_items=0, measure_tokens=_measure,
    ))
    assert outcome is not None and outcome.compacted and adapter.last_request is not None
    prompt = adapter.last_request.messages[0].content
    assert 'write[write-1]' in prompt and '"path": "src/new.py"' in prompt
    assert 'tool[write-1]: written' in prompt


def test_an_oversized_earlier_message_does_not_block_compaction_of_later_work(store: Store) -> None:
    items = _seed(store, [
        ItemEntry(ItemKind.USER_MESSAGE, {"text": "Z" * 20_000}),
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "Later independent check."}),
    ])
    outcome = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter(), thread_id=THREAD, turn_id=TURN, items=items,
        limit_tokens=1, keep_tail_items=0, summary_prompt_max_chars=256, measure_tokens=_measure,
    ))
    assert outcome is not None and outcome.compacted
    assert (outcome.covered_from, outcome.covered_to) == (2, 2)
    messages = to_messages(build_context(store.read_items(THREAD)))
    assert messages[0].content == items[0].payload["text"]
    assert "Historical events 2–2" in messages[1].content


def test_compaction_of_intervening_turn_keeps_late_receipt_paired(store: Store) -> None:
    store.ensure_thread(THREAD)
    (declaration,) = store.append_items(
        THREAD,
        "suspended",
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [{"type": "tool_call", "call_id": "late", "name": "read", "input": {}}],
                },
            )
        ],
    )
    (attempt,) = store.append_items(
        THREAD,
        "suspended",
        [
            ItemEntry(
                ItemKind.TOOL_DISPATCH,
                {"permission": allow_permission(), "call_id": "late", "name": "read", "declaration_seq": declaration.seq, "input": {}},
            )
        ],
    )
    store.append_items(THREAD, "intervening", [
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": f"Independent observation {i}"}) for i in range(12)
    ])
    (receipt,) = store.append_items(
        THREAD,
        "suspended",
        [
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "late",
                    "declaration_seq": declaration.seq,
                    "status": "ok",
                    "output": "late evidence",
                    "dispatch_id": attempt.item_id,
                },
            )
        ],
    )
    result = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter(), thread_id=THREAD, turn_id=TURN, items=store.read_items(THREAD),
        limit_tokens=1, keep_tail_items=2, measure_tokens=_measure,
    ))
    assert result is not None and result.compacted
    window = build_context(store.read_items(THREAD), active_turn_id=TURN)
    assert {declaration.seq, receipt.seq} <= {item.seq for item in window}
    assert [(msg.result.call_id, msg.content) for msg in to_messages(window) if msg.role == "tool"] == [
        ("late", "late evidence"),
    ]


def test_child_result_survives_compaction_and_reopen_only_for_its_parent_turn(store: Store) -> None:
    store.ensure_thread(THREAD)
    append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "coordinate"}),
            ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "starting"}),
            ItemEntry(
                ItemKind.CHILD_RESULT,
                {
                    "child_thread_id": "worker",
                    "status": "completed",
                    "conclusion": "unique child report",
                },
            ),
            ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "reviewing"}),
        ],
    )
    adapter = _summary_adapter()
    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN,
        items=store.read_items(THREAD), limit_tokens=1, keep_tail_items=0, measure_tokens=_measure,
    ))
    assert result is not None and result.compacted
    assert adapter.last_request is not None
    assert all("unique child report" not in m.content for m in adapter.last_request.messages)
    reopened = ContextWindow(THREAD)
    for turn, count in ((TURN, 1), ("other", 0), (TURN, 1)):
        visible, _ = store.snapshot(lambda conn, current=turn: reopened.advance(conn, current))
        messages = to_messages(visible, active_turn_id=turn)
        assert sum("unique child report" in m.content for m in messages) == count


def test_window_reads_retained_rows_and_concurrent_suffix_after_reopen(
    store: Store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.store import log

    store.ensure_thread(THREAD)
    store.append_items(THREAD, "previous", [
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": f"Archived output {i}."}) for i in range(2_000)
    ])
    protected, = store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "original requirement"})])
    window = ContextWindow(THREAD)
    items, through = store.snapshot(lambda conn: window.advance(conn, TURN))

    class SteeringDuringSummary(ScriptedAdapter):
        async def complete(self, req: WireRequest) -> ModelResponse:
            store.append_items(THREAD, TURN, [ItemEntry(ItemKind.STEERING, {"text": "late steering"})])
            return await super().complete(req)

    result = asyncio.run(maybe_compact(
        store=store, adapter=SteeringDuringSummary([_response("compact evidence")]), thread_id=THREAD,
        turn_id=TURN, items=items, limit_tokens=10, keep_tail_items=0, summary_prompt_max_chars=100_000,
        measure_tokens=_measure, source_window=items, source_through_seq=through,
    ))
    assert result is not None and result.compacted and result.covered_to == protected.seq - 1
    expected = to_messages(build_context(store.read_items(THREAD), active_turn_id=TURN))
    reopened = ContextWindow(THREAD)
    decoded: list[int] = []
    original = log.item_from_row

    def count(row):
        item = original(row)
        decoded.append(item.seq)
        return item

    monkeypatch.setattr(log, "item_from_row", count)
    cold, _ = store.snapshot(lambda conn: reopened.advance(conn, TURN))
    assert to_messages(cold) == expected
    assert min(decoded) == protected.seq and len(decoded) <= 6
    assert "Historical events 1–2000" in expected[0].content and expected[0].content.endswith("compact evidence")
    assert [msg.content for msg in expected[1:]] == ["original requirement", "late steering"]

    fresh, = store.append_items(THREAD, TURN, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "after restart"})])
    decoded.clear()
    warm, _ = store.snapshot(lambda conn: reopened.advance(conn, TURN))
    assert decoded == [fresh.seq]
    assert to_messages(warm)[-1].content == "after restart"


def test_summary_request_is_bounded_and_elides_old_tool_bodies(store: Store) -> None:
    # 压缩恰在"旧输出很多"时触发:摘要请求必须过 elide + 硬字符上限,
    # 否则摘要自身会被撑爆、静默失败,自动压缩对长历史失效。
    before = _seed(
        store,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {"tool_calls": [{"type": "tool_call", "name": "bash", "call_id": "c1", "input": {}}]},
            ),
            ItemEntry(
                kind=ItemKind.TOOL_RESULT,
                payload={
                    "call_id": "c1",
                    "name": "bash",
                    "output": LONG_BODY,
                },
            ),
            # 用户正文本身无界:只有 elide 不够,必须还有硬上限。
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "Z" * 50_000}),
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "after"}),
        ],
    )
    adapter = _summary_adapter()

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=0,
            summary_max_output_tokens=64,
            measure_tokens=_measure,
        )

    outcome = asyncio.run(run())
    assert outcome is not None and outcome.compacted and outcome.covered_to == 3
    assert adapter.last_request is not None
    prompt = adapter.last_request.messages[0].content
    assert len(prompt) <= SUMMARY_PROMPT_MAX_CHARS
    assert "LONG-TOOL-OUTPUT-BODY" not in prompt
    assert "[elided tool output:" in prompt
    assert "after" not in prompt
    assert {4, 5} <= {item.seq for item in build_context(store.read_items(THREAD))}
    # composition 注入的输出预算原样进入摘要请求(小窗口模型不会被 2048 撞拒)。
    assert adapter.last_request.max_output_tokens == 64


def test_second_compaction_folds_previous_summary_before_tail(store: Store) -> None:
    store.ensure_thread(THREAD)
    store.append_items(
        THREAD,
        "previous",
        [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": f"m{i}"}) for i in range(10)],
    )
    adapter = ScriptedAdapter([_response("S1"), _response("S2")])

    async def compact(items: Sequence[Item]) -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=items,
            limit_tokens=10,
            keep_tail_items=4,
            measure_tokens=_measure,
        )

    assert asyncio.run(compact(store.read_items(THREAD))) is not None
    store.append_items(
        THREAD,
        "previous",
        [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": f"n{i}"}) for i in range(4)],
    )
    assert asyncio.run(compact(store.read_items(THREAD))) is not None

    visible = build_context(store.read_items(THREAD))
    summaries = [item for item in visible if item.kind == ItemKind.SUMMARY]
    assert len(summaries) == 1  # 旧摘要被新 boundary 覆盖并折叠,不累积
    assert summaries[0].payload["text"] == "S2"

    messages = to_messages(visible)
    summary_indexes = [
        index
        for index, message in enumerate(messages)
        if message.content.startswith("[conversation summary]")
    ]
    assert summary_indexes == [0]  # 该摘要覆盖的是连续历史前缀。
    assert any(message.role == "user" and message.content.startswith("n") for message in messages)


# ---------------------------------------------------------------------------
# R-T9-2:覆盖区间不得切断未闭合的声明窗口
# ---------------------------------------------------------------------------


def test_does_not_cut_open_declaration_window(store: Store, bus: EventBus) -> None:
    before = _seed(
        store,
        [
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "hello"}),
            ItemEntry(
                kind=ItemKind.MODEL_RESPONSE,
                payload={
                    "content": "closed",
                    "tool_calls": [{"type": "tool_call", "call_id": "c1", "name": "bash", "input": {}}],
                },
            ),
            ItemEntry(
                kind=ItemKind.TOOL_RESULT,
                payload={
                    "call_id": "c1",
                    "name": "bash",
                    "output": "ok",
                },
            ),
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "next"}),
            # 最后一轮声明未闭合:没有 c2 的 tool_result。
            ItemEntry(
                kind=ItemKind.MODEL_RESPONSE,
                payload={
                    "content": "pending",
                    "tool_calls": [{"type": "tool_call", "call_id": "c2", "name": "read", "input": {}}],
                },
            ),
        ],
    )

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=_summary_adapter(),
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=0,  # 迫使未闭合声明进入候选区间,验证上界回退
            measure_tokens=_measure,
        )

    outcome = asyncio.run(run())
    assert outcome is not None
    # 若上界停在 5,seq5 的声明会被折叠,后续 c2 结果将成孤儿。
    assert outcome.covered_to == 5
    assert outcome.covered_from == 1

    after = store.read_items(THREAD)
    visible = build_context(after)
    assert [item.seq for item in visible] == [6, 7, 8]

    messages = to_messages(visible)
    roles = [message.role for message in messages]
    # summary 投影在保留尾部之前(seq 上它更晚,语义上是"更早历史的摘要")。
    assert roles == ["user", "assistant"]
    assert messages[0].content.startswith("[conversation summary]")
    tool_messages = [message for message in messages if message.role == "tool"]
    assert not tool_messages  # pending approvals do not synthesize a result
    assert messages[1].tool_calls and messages[1].tool_calls[0].call_id == "c2"

    pending = classify_pending(visible, {})
    assert [call.call.call_id for call in pending] == ["c2"]


def test_retreats_iteratively_when_first_cut_exposes_an_older_pair(store: Store, bus: EventBus) -> None:
    # decl c1 @2 → result @6;更晚的未闭合声明 @4 先逼上界退到 3,
    # 但 3 会切断 2..6 这一对 → 必须继续退到 1(before 2),否则 seq6 成孤儿。
    before = _seed(
        store,
        [
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "hello"}),
            ItemEntry(
                kind=ItemKind.MODEL_RESPONSE,
                payload={
                    "content": "open c1",
                    "tool_calls": [{"type": "tool_call", "call_id": "c1", "name": "bash", "input": {}}],
                },
            ),
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "mid"}),
            ItemEntry(
                kind=ItemKind.MODEL_RESPONSE,
                payload={
                    "content": "open c2",
                    "tool_calls": [{"type": "tool_call", "call_id": "c2", "name": "read", "input": {}}],
                },
            ),
            ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "later"}),
            ItemEntry(
                kind=ItemKind.TOOL_RESULT,
                payload={
                    "call_id": "c1",
                    "name": "bash",
                    "output": "ok",
                },
            ),
        ],
    )

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=_summary_adapter(),
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=0,
            measure_tokens=_measure,
        )

    outcome = asyncio.run(run())
    assert outcome is not None
    assert outcome.covered_to == 1  # 回退到声明 2 之前,保住 2→6 的完整配对

    visible = build_context(store.read_items(THREAD))
    messages = to_messages(visible)
    # 声明 c1 与它的真实结果都在可见区;c2 未闭合补合成;summary 在最前。
    assert [message.role for message in messages] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
        "user",
    ]
    assert [m.content for m in messages if m.role == "tool"] == [
        "ok",
    ]


# ---------------------------------------------------------------------------
# 失败绝不 fail turn
# ---------------------------------------------------------------------------


def test_model_exception_returns_none_and_writes_nothing(
    store: Store, bus: EventBus, caplog: pytest.LogCaptureFixture
) -> None:
    before = _seed(store, _basic_history())
    adapter = ScriptedAdapter([])  # 剧本耗尽 → complete() 抛 ScriptExhausted

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=adapter,
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=2,
            measure_tokens=_measure,
        )

    with caplog.at_level("WARNING", logger="praxis.core.compaction"):
        assert asyncio.run(run()) is None
    assert store.read_items(THREAD) == before
    assert any("compaction" in record.message.lower() for record in caplog.records)


@pytest.mark.parametrize("reason", ["length", "content_filter", "", "tool_calls"])
def test_incomplete_summary_never_replaces_history(store: Store, reason: str) -> None:
    before = _seed(store, _basic_history())
    adapter = ScriptedAdapter([ModelResponse("partial", (), Usage(4, 1), reason)])
    assert asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=before,
        limit_tokens=10, keep_tail_items=2, measure_tokens=_measure,
    )) is None
    assert store.read_items(THREAD) == before


def test_empty_summary_returns_none_and_writes_nothing(store: Store, bus: EventBus) -> None:
    before = _seed(store, _basic_history())

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=_summary_adapter("   \n  "),
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=2,
            measure_tokens=_measure,
        )

    assert asyncio.run(run()) is None
    assert store.read_items(THREAD) == before


# ---------------------------------------------------------------------------
# turn 接入:每 turn 最多压缩一次(R-P4),且压缩后继续正常完成
# ---------------------------------------------------------------------------


def _turn_deps(
    store: Store,
    bus: EventBus,
    workspace: Path,
    adapter: ScriptedAdapter,
    *,
    compact_limit_tokens: int | None,
) -> TurnDeps:
    return TurnDeps(
        store=store,
        bus=bus,
        adapter=adapter,
        tools={},
        permissions=PermissionContext(
            workspace=str(workspace), policy=PermissionPolicy(), mode="never"
        ),
        workspace=workspace,
        system_prompt="test system prompt",
        compact_limit_tokens=compact_limit_tokens,
        measure_tokens=_measure,
    )


def test_resume_projects_latest_saved_plan_after_its_tool_window_is_compacted(store, bus, workspace) -> None:
    store.ensure_thread(THREAD)
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    goal, declaration = append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Preserve the original fixture."}),
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {"tool_calls": [{"type": "tool_call", "call_id": "p", "name": "update_plan", "input": {}}]},
            ),
        ],
    )
    (receipt,) = store.append_items(
        THREAD,
        TURN,
        [
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "p",
                    "declaration_seq": declaration.seq,
                    "name": "update_plan",
                    "status": "ok",
                    "evidence": {
                        "revision": 2,
                        "plan": (
                            {"step_id": "source", "step": "Read evidence once", "status": "completed"},
                            {"step_id": "delivery", "step": "Validate project files", "status": "pending"},
                        ),
                    },
                },
            )
        ],
    )
    store.append_items(THREAD, TURN, [
        ItemEntry(ItemKind.SUMMARY, {"text": "Earlier events"}),
        ItemEntry(ItemKind.COMPACTION_BOUNDARY, {
            "algorithm_version": "v2", "source_through_seq": receipt.seq, "retained_seqs": (goal.seq,),
        }),
    ])
    adapter = ScriptedAdapter([_response("done")])
    deps = _turn_deps(store, bus, workspace, adapter, compact_limit_tokens=None)
    assert asyncio.run(run_turn(deps, TurnState(TURN, THREAD))).status is TurnStatus.COMPLETED
    assert adapter.last_request is not None
    assert [
        message.content for message in adapter.last_request.messages if "recorded task plan" in message.content
    ] == [
        "[Latest recorded task plan for this Turn; advisory, verify against current tool evidence]\n"
        "- source (completed): Read evidence once\n- delivery (pending): Validate project files"
    ]
    assert all(message.role != "tool" for message in adapter.last_request.messages)


def test_run_turn_compacts_at_most_once_then_completes(
    store: Store, bus: EventBus, workspace: Path
) -> None:
    store.ensure_thread(THREAD)
    store.append_items(
        THREAD,
        "previous",
        [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": f"message {i} " + "z" * 40}) for i in range(12)],
    )
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    adapter = ScriptedAdapter([_response("COMPACTED"), _response("done")])

    deps = _turn_deps(store, bus, workspace, adapter, compact_limit_tokens=1)
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))

    assert result.status is TurnStatus.COMPLETED
    assert result.output == "done"

    items = store.read_items(THREAD)
    assert [item.kind for item in items].count(ItemKind.SUMMARY) == 1
    assert [item.kind for item in items].count(ItemKind.COMPACTION_BOUNDARY) == 1
    summary = next(item for item in items if item.kind == ItemKind.SUMMARY)
    assert summary.payload["text"] == "COMPACTED"  # 摘要来自同一 adapter.complete()


def test_run_turn_without_compact_limit_keeps_item_sequence(
    store: Store, bus: EventBus, workspace: Path
) -> None:
    store.ensure_thread(THREAD)
    store.append_items(
        THREAD, TURN, [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": "hello"})]
    )
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    adapter = ScriptedAdapter([_response("done")])

    deps = _turn_deps(store, bus, workspace, adapter, compact_limit_tokens=None)
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))

    assert result.status is TurnStatus.COMPLETED
    kinds = [item.kind for item in store.read_items(THREAD)]
    assert ItemKind.SUMMARY not in kinds and ItemKind.COMPACTION_BOUNDARY not in kinds
    assert kinds == [
        ItemKind.USER_MESSAGE,
        ItemKind.MODEL_RESPONSE,
        ItemKind.TURN_STATUS,
    ]


def test_turn_read_chain_elides_old_tool_outputs(
    store: Store, bus: EventBus, workspace: Path
) -> None:
    # D11 读侧链:turn 的真实请求必须经过 elide(最后 12 条完整,更早的大输出省略)。
    store.ensure_thread(THREAD)
    from tests.praxis.test_focus_summary import _round

    append_history(
        store,
        THREAD,
        TURN,
        [entry for i in range(1, 15) for entry in _round("bash", f"c{i}", f"BODY-{i}-" + "x" * 3000)],
    )
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    adapter = ScriptedAdapter([_response("done")])

    deps = _turn_deps(store, bus, workspace, adapter, compact_limit_tokens=None)
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))

    assert result.status is TurnStatus.COMPLETED
    assert adapter.last_request is not None
    tool_texts = [m.content for m in adapter.last_request.messages if m.role == "tool"]
    assert len(tool_texts) == 14
    assert sum("[elided tool output:" in text for text in tool_texts) == 2
    assert any("BODY-14-" in text for text in tool_texts)  # 最新的保持完整


# ---------------------------------------------------------------------------
# 覆盖区间选择器(经 maybe_compact 的公开行为观测,不做私有 import)
# ---------------------------------------------------------------------------


def test_keep_tail_excludes_non_projecting_status_items(
    store: Store, bus: EventBus
) -> None:
    entries = [ItemEntry(kind=ItemKind.USER_MESSAGE, payload={"text": f"m{i}"}) for i in range(4)]
    entries.append(ItemEntry(kind=ItemKind.TURN_STATUS, payload={"status": "running"}))
    before = _seed(store, entries)

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=_summary_adapter(),
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=2,
            measure_tokens=_measure,
        )

    outcome = asyncio.run(run())
    assert outcome is not None
    # 可压缩 item = 4 条 user_message;tail=最后 2 条;覆盖上界 = seq2。
    assert (outcome.covered_from, outcome.covered_to) == (1, 2)


def test_to_messages_after_compaction_has_no_orphan_tool_result(
    store: Store, bus: EventBus
) -> None:
    before = _seed(store, _basic_history())

    async def run() -> CompactionOutcome | None:
        return await maybe_compact(
            store=store,
            adapter=_summary_adapter(),
            thread_id=THREAD,
            turn_id=TURN,
            items=before,
            limit_tokens=10,
            keep_tail_items=2,
            measure_tokens=_measure,
        )

    assert asyncio.run(run()) is not None
    messages = to_messages(build_context(store.read_items(THREAD)))
    tool_ids = [m.result.call_id for m in messages if m.role == "tool"]
    # 两个声明窗口都落在覆盖区间内、且各自结果随声明一起折叠 → 不产生孤儿。
    assert tool_ids == []
    assistant_call_ids = {
        call.call_id
        for message in messages
        if message.role == "assistant"
        for call in message.tool_calls
    }
    assert set(tool_ids) <= assistant_call_ids



def test_compacted_lookup_matches_original_argument_without_matching_plan_prose(
    store: Store, tmp_path: Path,
) -> None:
    artifacts = ArtifactStore(tmp_path / "artifacts")
    original = {
        "seq": 3,
        "kind": "tool_result",
        "call": {"name": "read", "input": {"path": "evidence.txt"}},
        "payload": {"status": "ok", "content": "exact archive content"},
    }
    planning = {
        "seq": 8,
        "kind": "tool_result",
        "call": {
            "name": "update_plan",
            "input": {"step": "Consult evidence.txt before publishing"},
        },
        "payload": {"status": "ok", "content": "plan updated"},
    }
    body = json.dumps(original).encode()
    digest = artifacts.put(body)
    newer = artifacts.put(json.dumps(planning).encode())
    _seed(store, [
        ItemEntry(ItemKind.SUMMARY, {"evidence_artifact": f"artifact://{digest}"}),
        ItemEntry(ItemKind.SUMMARY, {"evidence_artifact": f"artifact://{newer}"}),
    ])
    assert find_compacted_evidence(store, artifacts, THREAD, "previous", "evidence.txt") == (digest, 3, body)
    assert find_compacted_evidence(store, artifacts, THREAD, "other-turn", "evidence.txt") is None


def test_concurrent_receipt_invalidates_summary_but_preserves_live_log(store: Store) -> None:
    original = _seed(store, _basic_history())

    class LateReceipt(ScriptedAdapter):
        async def complete(self, req: WireRequest) -> ModelResponse:
            store.append_items(
                THREAD,
                "previous",
                [
                    ItemEntry(
                        ItemKind.TOOL_RESULT,
                        {
                            "call_id": "c1",
                            "declaration_seq": 2,
                            "name": "bash",
                            "status": "error",
                        },
                    )
                ],
            )
            return await super().complete(req)

    outcome = asyncio.run(maybe_compact(
        store=store, adapter=LateReceipt([_response("old receipt")]), thread_id=THREAD,
        turn_id=TURN, items=original, limit_tokens=10, keep_tail_items=2, measure_tokens=_measure,
    ))
    assert outcome is None or not outcome.compacted
    assert [i.kind for i in store.read_items(THREAD)[len(original):]] == [ItemKind.TOOL_RESULT]


def test_reopened_window_orders_retained_plan_before_new_instructions_and_live_tools(store, bus, workspace):
    store.ensure_thread(THREAD)
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Edit one module"}),
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {"tool_calls": [{"type": "tool_call", "call_id": "p", "name": "update_plan", "input": {}}]},
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "p",
                    "declaration_seq": 2,
                    "name": "update_plan",
                    "status": "ok",
                    "evidence": {
                        "revision": 1,
                        "plan": [{"step_id": "do", "step": "First draft", "status": "in_progress"}],
                    },
                },
            ),
            ItemEntry(ItemKind.STEERING, {"text": "Keep both exports"}),
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {"tool_calls": [{"type": "tool_call", "call_id": "r", "name": "read", "input": {}}]},
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {"call_id": "r", "declaration_seq": 5, "name": "read", "status": "ok", "output": "Fresh source"},
            ),
        ],
    )
    assert asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter(), thread_id=THREAD, turn_id=TURN, items=store.read_items(THREAD),
        limit_tokens=1, keep_tail_items=2, measure_tokens=_measure,
    )).compacted
    adapter = ScriptedAdapter([_response("done")])
    deps = _turn_deps(store, bus, workspace, adapter, compact_limit_tokens=None)
    assert asyncio.run(run_turn(deps, TurnState(TURN, THREAD))).status is TurnStatus.COMPLETED
    messages = adapter.last_request.messages
    assert [m.role for m in messages[-3:]] == ["user", "assistant", "tool"]
    assert messages[-3].content == "Keep both exports"
    assert messages[-1].content == "Fresh source"
    assert sum("First draft" in m.content for m in messages[:-3]) == 1


def test_repeated_compaction_carries_effective_file_and_exit_receipts_when_summary_omits_them(store, tmp_path):
    store.ensure_thread(THREAD)
    artifacts = ArtifactStore(tmp_path / "archive")
    append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "w",
                            "name": "write",
                            "input": {"content": "PRIVATE", "path": "pkg/code.py"},
                        },
                        {"type": "tool_call", "call_id": "v", "name": "bash", "input": {"command": "PRIVATE"}},
                    ]
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "w",
                    "name": "write",
                    "status": "ok",
                    "evidence": {"file_changes": [{"path": "pkg/code.py"}]},
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "v",
                    "name": "bash",
                    "status": "outcome_unknown",
                    "error": {"code": "outcome_unknown", "message": "interrupted"},
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {"call_id": "v", "name": "bash", "status": "ok", "evidence": {"exit_code": 7, "private": "PRIVATE"}},
            ),
        ],
    )
    for _ in range(2):
        store.append_items(THREAD, TURN, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "another step"})])
        window, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
        outcome = asyncio.run(maybe_compact(
            store=store, adapter=_summary_adapter("some work"), thread_id=THREAD, turn_id=TURN,
            items=window, limit_tokens=1, keep_tail_items=0, artifacts=artifacts, measure_tokens=_measure,
        ))
        assert outcome and outcome.compacted
    reopened, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
    text = "\n".join(m.content for m in to_messages(reopened))
    assert "seq:3" in text and "pkg/code.py" in text and "seq:6" in text and "exit_code=7" in text
    assert "seq:5" not in text and "exit_code=0" not in text and "PRIVATE" not in text
    assert find_compacted_evidence(store, artifacts, THREAD, TURN, "seq:6")[1] == 6
    assert find_compacted_evidence(store, artifacts, THREAD, TURN, "seq:5") is None


def test_receipt_hints_bound_replayed_data_and_exclude_other_turns(store, tmp_path):
    store.ensure_thread(THREAD)
    for turn_id in ("previous", TURN):
        pairs = []
        for index in range(18):
            pairs.extend(
                [
                    ItemEntry(
                        ItemKind.MODEL_RESPONSE,
                        {
                            "tool_calls": [
                                {"type": "tool_call", "call_id": str(index), "name": "write", "input": {}},
                            ]
                        },
                    ),
                    ItemEntry(
                        ItemKind.TOOL_RESULT,
                        {
                            "call_id": str(index),
                            "name": "write",
                            "status": "ok",
                            "evidence": {"file_changes": [{"path": f"{turn_id}/{index}/" + "z" * 500}]},
                        },
                    ),
                ]
            )
        append_history(store, THREAD, turn_id, pairs)
    outcome = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter(), thread_id=THREAD, turn_id=TURN, items=store.read_items(THREAD),
        limit_tokens=1, keep_tail_items=0, artifacts=ArtifactStore(tmp_path / "archive"), measure_tokens=_measure,
    ))
    assert outcome and outcome.compacted
    notes = store.read_items(THREAD)[-2].payload["receipt_notes"]
    assert 0 < len(notes) < 18 and "108" in notes
    assert all("previous/" not in note and len(note) < 500 for note in notes.values())


def test_summary_uses_goal_as_background_and_keeps_steering_private_to_the_turn(store):
    store.ensure_thread(THREAD)
    goal, _, steer = append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Extend the existing format"}),
            ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "The original specification is available"}),
            ItemEntry(ItemKind.STEERING, {"text": "Preserve the optional header"}),
        ],
    )
    adapter = _summary_adapter()
    outcome = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=store.read_items(THREAD),
        limit_tokens=1, keep_tail_items=0, measure_tokens=_measure,
    ))
    assert outcome and outcome.compacted
    prompt = adapter.last_request.messages[0].content
    assert "Extend the existing format" in prompt and "Preserve the optional header" not in prompt
    assert "The original specification" in prompt
    assert store.read_items(THREAD)[-1].payload["covered_seqs"] == (2,)
    live = build_context(store.read_items(THREAD), active_turn_id=TURN)
    assert {goal.item_id, steer.item_id} <= {item.item_id for item in live}


@pytest.mark.parametrize("tail_size", [2, 3])
def test_compaction_carries_late_summary_before_more_recent_reads(store, tmp_path, tail_size):
    store.ensure_thread(THREAD)
    append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Keep both exports"}),
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [
                        {"type": "tool_call", "call_id": "w", "name": "write", "input": {"path": "api.py"}},
                    ]
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {"call_id": "w", "name": "write", "status": "ok", "evidence": {"file_changes": [{"path": "api.py"}]}},
            ),
        ],
    )
    for name in ("earlier", "latest"):
        append_history(
            store,
            THREAD,
            TURN,
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "tool_calls": [
                            {"type": "tool_call", "call_id": name, "name": "read", "input": {"path": name}},
                        ]
                    },
                ),
                ItemEntry(ItemKind.TOOL_RESULT, {"call_id": name, "name": "read", "status": "ok", "output": name}),
            ],
        )
    artifacts = ArtifactStore(tmp_path / "receipts")

    def compact(tail, text):
        window, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
        adapter = _summary_adapter(text)
        result = asyncio.run(maybe_compact(
            store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=window, limit_tokens=1,
            keep_tail_items=tail, measure_tokens=_measure, artifacts=artifacts,
        ))
        assert result and result.compacted
        return adapter.last_request.messages[0].content

    compact(4, "Both exports were implemented")
    prompt = compact(tail_size, "Read one more file")
    assert "Both exports were implemented" in prompt and "tool[earlier]" in prompt
    assert "tool[latest]" not in prompt
    assert store.read_items(THREAD)[-1].payload["covered_seqs"] == (5, 6, 7, 11)
    reopened, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
    summary, = [item for item in reopened if item.kind == ItemKind.SUMMARY]
    assert (summary.payload["covered_from"], summary.payload["covered_to"]) == (2, 7)
    assert "api.py" in summary.payload["receipt_notes"]["4"]
    messages = to_messages(reopened)
    assert [m.role for m in messages] == ["user", "user", "assistant", "tool"]
    assert messages[-1].result.call_id == "latest" and messages[-1].content == "latest"


def test_page_resume_survives_summary_and_reopen(store, tmp_path):
    store.ensure_thread(THREAD)
    append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "tool_calls": [
                        {
                            "type": "tool_call",
                            "call_id": "page",
                            "name": "read",
                            "input": {"path": "input.txt", "max_lines": 5},
                        },
                    ]
                },
            ),
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "call_id": "page",
                    "name": "read",
                    "status": "ok",
                    "output": {"truncated": True, "next_start_line": 6},
                    "evidence": {"private": "HIDDEN"},
                },
            ),
            ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "next step"}),
        ],
    )
    window, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
    outcome = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter("started"), thread_id=THREAD, turn_id=TURN,
        items=window, limit_tokens=1, keep_tail_items=0, artifacts=ArtifactStore(tmp_path / "archive"),
        measure_tokens=_measure,
    ))
    assert outcome and outcome.compacted
    reopened, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
    text = "\n".join(m.content for m in to_messages(reopened))
    assert "next_start_line=6" in text and "HIDDEN" not in text


def test_actual_request_rejects_growth_and_keeps_original(store, bus, workspace):
    items = _seed(store, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "short"}) for _ in range(10)])
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    adapter = ScriptedAdapter([_response("expansion " * 900), _response("done")])
    deps = _turn_deps(store, bus, workspace, adapter, compact_limit_tokens=1)
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))
    assert result.output == "done"
    assert [m.content for m in adapter.last_request.messages].count("short") == len(items)
    assert not any(i.kind in (ItemKind.SUMMARY, ItemKind.COMPACTION_BOUNDARY) for i in store.read_items(THREAD))


def test_segmented_summary_only_commits_complete_history(store, bus, workspace):
    from dataclasses import replace

    _seed(store, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "alpha beta gamma " * 2000})])
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(ItemKind.USER_MESSAGE, {"text": "Original"}),
            ItemEntry(ItemKind.STEERING, {"text": "Correction"}),
        ],
    )
    prompts = []

    class SegmentAdapter(ScriptedAdapter):
        async def complete(self, req):
            prompts.append(req.messages[0].content)
            return _response("part")

    adapter = SegmentAdapter([_response("done")])
    deps = replace(_turn_deps(store, bus, workspace, adapter, compact_limit_tokens=500),
                   context_window_tokens=4096, summary_prompt_max_chars=4096,
                   model_settings=ModelSettings(max_output_tokens=512))
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))
    assert result.output == "done"
    assert 1 < len(prompts) <= 32 and all(len(p) <= 4096 for p in prompts)
    assert all("Correction" not in p for p in prompts)
    items = store.read_items(THREAD)
    boundary, = [i for i in items if i.kind == ItemKind.COMPACTION_BOUNDARY]
    assert boundary.payload["input_tokens_after"] < boundary.payload["input_tokens_before"]
    assert boundary.payload["covered_seqs"] == (1,)
    assert [m.content for m in adapter.last_request.messages][-2:] == ["Original", "Correction"]


def test_reactive_overflow_shrinks_request_before_retry(store, bus, workspace):
    from dataclasses import replace

    from praxis.protocol.retry import ModelFailure, ModelUnavailableError

    _seed(store, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "historical " * 600})])
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "continue"})])
    sizes = []

    class Overflow(ScriptedAdapter):
        async def stream(self, req):
            sizes.append(_measure(req))
            if len(sizes) == 1:
                raise ModelUnavailableError(ModelFailure("context_overflow", "", False, None, False, "request"))
            async for event in super().stream(req):
                yield event

    adapter = Overflow([_response("summary"), _response("done")])
    deps = replace(_turn_deps(store, bus, workspace, adapter, compact_limit_tokens=9000),
                   context_window_tokens=100_000)
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))
    assert result.output == "done" and len(sizes) == 3 and sizes[-1] < sizes[0]


def test_invalid_checkpoint_replays_original_without_untrusted_summary(store):
    _seed(store, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "original"})])
    store.append_items(THREAD, TURN, [
        ItemEntry(ItemKind.SUMMARY, {"text": "corrupt", "window_id": "a", "source_through_seq": 1}),
        ItemEntry(ItemKind.COMPACTION_BOUNDARY, {
            "algorithm_version": "v2", "source_through_seq": 1, "retained_seqs": (), "window_id": "b",
        }),
    ])
    restored = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))[0]
    assert [m.content for m in to_messages(restored)] == ["original"]


def test_working_state_retains_scopes_and_observes_live_process_after_reopen(store):
    from praxis.core.working_state import WorkingState

    store.ensure_thread(THREAD)
    (declaration,) = append_history(
        store,
        THREAD,
        TURN,
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "request": {"instruction_versions": {"sub/AGENTS.md": "a" * 64}},
                    "tool_calls": [{"type": "tool_call", "call_id": "cmd", "name": "bash", "input": {}}],
                },
            ),
        ],
    )
    (dispatch,) = store.append_items(
        THREAD,
        TURN,
        [
            ItemEntry(
                ItemKind.TOOL_DISPATCH,
                {
                    "permission": allow_permission(),
                    "call_id": "cmd",
                    "name": "bash",
                    "source": "builtin",
                    "declaration_seq": declaration.seq,
                    "input": {},
                },
            ),
        ],
    )
    sid = "cmd_" + dispatch.item_id
    store.append_items(
        THREAD,
        TURN,
        [
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "name": "bash",
                    "status": "ok",
                    "call_id": "cmd",
                    "dispatch_id": dispatch.item_id,
                    "declaration_seq": declaration.seq,
                    "output": {"state": "running", "session_id": sid},
                    "evidence": {"state": "running", "session_id": sid},
                },
            ),
            ItemEntry(ItemKind.STEERING, {"text": "corrected"}),
        ],
    )
    store.append_items(THREAD, None, [ItemEntry(ItemKind.STEERING, {"text": "thread constraint"})])
    result = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter("omitted"), thread_id=THREAD, turn_id=TURN,
        items=store.read_items(THREAD), limit_tokens=1, keep_tail_items=0, measure_tokens=_measure,
    ))
    assert result.compacted
    live = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))[0]
    assert [m.content for m in to_messages(live)][-2:] == ["corrected", "thread constraint"]
    state = WorkingState(TURN, store.read_turn_items(TURN))
    assert state.scopes == ("AGENTS.md", "sub/AGENTS.md")
    assert sid in state.notes(live, lambda _: "running")
    assert "completed exit_code=7" in state.notes(live, lambda _: "completed exit_code=7")


def test_wire_rejects_orphan_and_remaps_reused_ids_without_mutating_history():
    from praxis.adapters.models.base import paired_messages
    from praxis.protocol.messages import ToolCall, ToolResult

    call = ModelMessage(role="assistant", content="", tool_calls=(ToolCall("id", "read", {}),))
    result = ModelMessage(role="tool", result=ToolResult("id", "receipt"))
    with pytest.raises(ValueError, match="unpaired"):
        paired_messages([result, call, result])
    fixed = paired_messages([call, result, call, result])
    assert fixed[0].tool_calls[0].call_id == fixed[1].result.call_id == "id"
    assert fixed[2].tool_calls[0].call_id == fixed[3].result.call_id != "id"
    assert call.tool_calls[0].call_id == result.result.call_id == "id"


def test_ten_windows_reopen_preserves_identity_and_indexed_evidence(store, tmp_path):
    store.ensure_thread(THREAD)
    artifacts = ArtifactStore(tmp_path / "archive")
    append_history(store, THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "original"})])
    previous = None
    for n in range(10):
        append_history(
            store,
            THREAD,
            TURN,
            [
                ItemEntry(ItemKind.STEERING, {"text": f"correction {n}"}),
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "tool_calls": [
                            {"type": "tool_call", "call_id": "repeat", "name": "read", "input": {"path": f"file-{n}"}},
                        ]
                    },
                ),
                ItemEntry(
                    ItemKind.TOOL_RESULT,
                    {
                        "call_id": "repeat",
                        "name": "read",
                        "status": "ok",
                        "output": "durable evidence " * 110,
                    },
                ),
            ],
        )
        live, through = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
        result = asyncio.run(maybe_compact(
            store=store, adapter=_summary_adapter("handoff"), thread_id=THREAD, turn_id=TURN,
            items=live, source_through_seq=through, limit_tokens=1, measure_tokens=_measure,
            measure_replacement=lambda items: _measure(_summary_adapter().build_request(
                to_messages(elide_old_tool_outputs(items)), (), ModelSettings(max_output_tokens=2048),
            )), artifacts=artifacts, urgent=True,
        ))
        assert result.compacted
        boundary = store.read_items(THREAD)[-1].payload
        assert boundary["previous_window_id"] == previous
        previous = boundary["window_id"]
        assert boundary["input_tokens_before"] > boundary["input_tokens_after"]
    live, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
    assert [i.payload["text"] for i in live if i.kind in (ItemKind.USER_MESSAGE, ItemKind.STEERING)] == [
        "original", *(f"correction {n}" for n in range(10)),
    ]
    assert sum(i.kind == ItemKind.SUMMARY for i in live) == 1
    assert find_compacted_evidence(store, artifacts, THREAD, TURN, "seq:5")[1] == 5
    assert find_compacted_evidence(store, artifacts, THREAD, "other", "seq:5") is None


def test_partial_segment_failure_leaves_all_originals(store):
    original = _seed(store, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "large " * 1200})])
    adapter = ScriptedAdapter([_response("first part"), _response("")])
    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=original,
        limit_tokens=1, measure_tokens=_measure, summary_prompt_max_chars=4096,
        measure_replacement=lambda _: 0, urgent=True,
    ))
    assert result is None
    assert store.read_items(THREAD) == original


def test_provider_overflow_does_not_retry_unchanged_protected_input(store, bus, workspace):
    from praxis.protocol.retry import ModelFailure, ModelUnavailableError

    store.ensure_thread(THREAD)
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "required"})])
    attempts = []

    class AlwaysFull(ScriptedAdapter):
        async def stream(self, req):
            attempts.append(req)
            raise ModelUnavailableError(ModelFailure("context_overflow", "", False, None, False, "request"))
            yield

    deps = _turn_deps(store, bus, workspace, AlwaysFull([]), compact_limit_tokens=9999)
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))
    assert result.status == TurnStatus.INTERRUPTED and result.reason == "context_overflow_no_progress"
    assert len(attempts) == 1


@pytest.mark.parametrize("shape", ["small-first", "small-last", "many"])
def test_hard_limit_makes_progress_across_mixed_groups(store, bus, workspace, shape):
    from dataclasses import replace

    giant = "alpha beta gamma " * 2000
    bodies = ["ok", giant] if shape == "small-first" else [giant, "ok"]
    if shape == "many":
        bodies = [f"Observation {i}: " + "one two three " * 54 for i in range(40)]
    _seed(store, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": body}) for body in bodies])
    create_turn(store, turn_id=TURN, thread_id=THREAD, binding={})
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "Continue"})])
    requests = []

    class Segments(ScriptedAdapter):
        async def complete(self, req):
            requests.append(req.messages[0].content)
            return _response("short recap " * 19 if shape == "many" else "part")

    adapter = Segments([_response("done")])
    deps = replace(_turn_deps(store, bus, workspace, adapter, compact_limit_tokens=500),
                   context_window_tokens=4096, summary_max_output_tokens=512,
                   summary_prompt_max_chars=1024 if shape == "many" else 4096,
                   model_settings=ModelSettings(max_output_tokens=512))
    result = asyncio.run(run_turn(deps, TurnState(TURN, THREAD)))
    assert result.output == "done"
    live, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
    assert sum(i.kind == ItemKind.SUMMARY for i in live) == 1
    assert len(requests) < 40
    assert shape == "many" or any("gamma" in p for p in requests)


@pytest.mark.parametrize("damage", ["lost_result", "bad_parent", "changed_summary", "bad_ref", "no_boundary"])
def test_invalid_replacement_is_discarded_with_its_summary(store, damage):
    entries = _basic_history()
    old = _seed(store, entries)
    outcome = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter("NEW"), thread_id=THREAD, turn_id=TURN,
        items=old, limit_tokens=1, keep_tail_items=4, measure_tokens=_measure,
    ))
    assert outcome and outcome.compacted
    summary, boundary = store.read_items(THREAD)[-2:]
    b = thaw_json(boundary.payload)
    sm = thaw_json(summary.payload)
    if damage == "lost_result":
        result = next(i for i in old if i.seq in b["retained_seqs"] and i.kind == ItemKind.TOOL_RESULT)
        b["retained_seqs"].remove(result.seq)
    elif damage == "bad_parent":
        b["previous_window_id"] = "unrelated"
    elif damage == "changed_summary":
        sm["text"] = "different"
    elif damage == "bad_ref":
        b["retained_seqs"].append(0)

    def corrupt(conn):
        if damage == "no_boundary":
            conn.execute("DELETE FROM items WHERE item_id=?", (boundary.item_id,))
        for row, payload in ((summary, sm), (boundary, b)):
            conn.execute("UPDATE items SET payload=? WHERE item_id=?", (json.dumps(payload), row.item_id))

    store.transact(corrupt)
    for replay in (False, True):
        restored, _ = store.snapshot(lambda conn, mode=replay: ContextWindow(THREAD).advance(conn, TURN, replay=mode))
        assert to_messages(restored) == to_messages(old)


def test_rolling_handoff_stays_bounded_with_tight_prompt_cap(store):
    from praxis.core.compaction import _summary_prompt

    store.ensure_thread(THREAD)
    store.append_items(THREAD, TURN, [ItemEntry(ItemKind.USER_MESSAGE, {"text": "original"})])
    counts = []
    for n in range(10):
        append_history(
            store,
            THREAD,
            TURN,
            [
                ItemEntry(ItemKind.MODEL_RESPONSE, {"content": f"Observation {n}: " + "one two three " * 54}),
            ],
        )
        items, through = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
        adapter = ScriptedAdapter([_response("short recap " * 19) for _ in range(3)])

        def measure(history, current=adapter):
            return _measure(current.build_request(to_messages(history), (), ModelSettings(max_output_tokens=512)))

        result = asyncio.run(maybe_compact(
            store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=items,
            source_through_seq=through, limit_tokens=1, summary_prompt_max_chars=1024,
            summary_max_output_tokens=512, context_window_tokens=4096, measure_tokens=_measure,
            measure_replacement=measure, urgent=True,
        ))
        assert result and result.compacted
        live, _ = store.snapshot(lambda conn: ContextWindow(THREAD).advance(conn, TURN))
        assert sum(i.kind == ItemKind.SUMMARY for i in live) == 1
        assert len(_summary_prompt(live)) <= 1024
        counts.append(measure(live))
    assert max(counts) < 2 * counts[0] + 100


def test_soft_preflight_charges_restored_handoff_before_dispatch(store):
    live = _seed(store, [
        ItemEntry(ItemKind.SUMMARY, {"text": "prior facts"}),
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "recent work"}),
        ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "newest round"}),
    ])
    class NoDispatch(ScriptedAdapter):
        async def complete(self, req):
            pytest.fail("a marginal handoff should not incur a summary request")

    adapter = NoDispatch([])

    def estimate(items):
        # The bare omission appears profitable. Reattaching the previous
        # handoff and restored observations leaves only 203 tokens.
        return 11994 if any(i.kind == ItemKind.SUMMARY for i in items) else 6500

    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=live,
        limit_tokens=8300, context_window_tokens=32000, measure_tokens=_measure,
        request=adapter.build_request(to_messages(live), (), ModelSettings(max_output_tokens=2048)),
        measured_tokens=12197, measure_replacement=estimate,
    ))
    assert result and not result.compacted and result.usage is None
    assert store.read_items(THREAD) == live


def test_receipt_cursor_and_recovery_without_archive(store, tmp_path):
    from praxis.core.compaction import _summary_prompt

    store.ensure_thread(THREAD)
    entries = []
    for n in range(40):
        entries.extend(
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "tool_calls": [
                            {"type": "tool_call", "call_id": str(n), "name": "read", "input": {"path": "same.txt"}},
                        ]
                    },
                ),
                ItemEntry(
                    ItemKind.TOOL_RESULT,
                    {
                        "call_id": str(n),
                        "name": "read",
                        "status": "ok",
                        "evidence": {},
                        "output": "a" * 2600 + f"TARGET-{n}",
                    },
                ),
            ]
        )
    append_history(store, THREAD, TURN, entries)
    live = store.read_items(THREAD)
    assert "seq:117" in _summary_prompt(live)
    objects = ArtifactStore(tmp_path / "objects")
    live_result = find_compacted_evidence(store, objects, THREAD, TURN, "seq:117", include_live=True)
    assert live_result and b"TARGET-38" in live_result[2]
    result = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter("handoff"), thread_id=THREAD, turn_id=TURN, items=live,
        artifacts=objects, limit_tokens=1, keep_tail_items=0, summary_prompt_max_chars=50000, measure_tokens=_measure,
    ))
    assert result and result.compacted
    with pytest.raises(ValueError, match="seq:117.*before:27 same.txt"):
        find_compacted_evidence(store, objects, THREAD, TURN, "same.txt")
    with pytest.raises(ValueError, match="seq:3.*seq:24"):
        find_compacted_evidence(store, objects, THREAD, TURN, "before:27 same.txt")
    first = find_compacted_evidence(store, objects, THREAD, TURN, "receipts:")
    assert first and b"seq:120 read" in first[2] and b"before:27 receipts:" in first[2]
    missing = ArtifactStore(tmp_path / "empty")
    recovered = find_compacted_evidence(store, missing, THREAD, TURN, "seq:117")
    assert recovered and recovered[1] == 117 and b"TARGET-38" in recovered[2]
    assert find_compacted_evidence(store, missing, THREAD, "other", "seq:117", include_live=True) is None


def test_failed_operations_and_active_skill_are_rebuilt_by_identity(store):
    from types import SimpleNamespace

    from praxis.core.working_state import WorkingState

    store.ensure_thread(THREAD)

    def record(name, args, metadata):
        (declaration,) = store.append_items(
            THREAD,
            TURN,
            [
                ItemEntry(
                    ItemKind.MODEL_RESPONSE,
                    {
                        "tool_calls": [{"type": "tool_call", "call_id": "c", "name": name, "input": args}],
                    },
                )
            ],
        )
        (dispatch,) = store.append_items(
            THREAD,
            TURN,
            [
                ItemEntry(
                    ItemKind.TOOL_DISPATCH,
                    {
                        "permission": allow_permission(),
                        "declaration_seq": declaration.seq,
                        "call_id": "c",
                        "name": name,
                        "source": "builtin",
                    },
                )
            ],
        )
        (item,) = store.append_items(
            THREAD,
            TURN,
            [
                ItemEntry(
                    ItemKind.TOOL_RESULT,
                    {
                        "declaration_seq": declaration.seq,
                        "name": name,
                        "call_id": "c",
                        "dispatch_id": dispatch.item_id,
                        "status": "ok",
                        "evidence": metadata,
                        "output": "Run the isolated checks.",
                    },
                )
            ],
        )
        return item.seq

    first = record("bash", {"command": "test a"}, {"exit_code": 1})
    second = record("bash", {"command": "test b"}, {"exit_code": 2})
    retry = record("bash", {"command": "test b"}, {"exit_code": 0})
    record("invoke_skill", {"name": "review"}, {"skill_id": "review", "fingerprint": "original"})
    state = WorkingState(TURN, store.read_turn_items(TURN))
    original = SimpleNamespace(disable_model_invocation=False, fingerprint="original")
    catalog = SimpleNamespace(get=lambda _: original)
    notes = state.notes([], None, catalog)
    assert f"seq:{first}" in notes and f"seq:{retry}" in notes and f"retry of seq:{second}" in notes
    assert len(state.failures) == 1
    assert "Run the isolated checks." in notes
    original.fingerprint = "replaced"
    changed = state.notes([], None, catalog)
    assert "Revalidate" in changed and "Run the isolated checks." not in changed


def test_soft_pressure_does_not_hide_the_tool_batch_just_requested(store):
    entries = [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "older observations " * 180})]
    entries.append(
        ItemEntry(
            ItemKind.MODEL_RESPONSE,
            {
                "tool_calls": [
                    {"type": "tool_call", "name": "read", "call_id": str(i), "input": {"path": f"new-{i}"}}
                    for i in range(3)
                ]
            },
        )
    )
    entries.extend(
        ItemEntry(
            ItemKind.TOOL_RESULT,
            {
                "name": "read",
                "call_id": str(i),
                "status": "ok",
                "output": "fresh source " * 60,
            },
        )
        for i in range(3)
    )
    live = _seed(store, entries)
    adapter = _summary_adapter("past")

    def size(items):
        # System + tools, old round, latest batch, handoff. The latest batch
        # alone fits, but keeping it puts the request above the soft target.
        ids = {i.seq for i in items}
        return 5000 + 3400 * (1 in ids) + 3200 * (2 in ids) + 500 * any(i.kind == ItemKind.SUMMARY for i in items)

    result = asyncio.run(maybe_compact(
        store=store, adapter=adapter, thread_id=THREAD, turn_id=TURN, items=live,
        limit_tokens=8300, context_window_tokens=100000, measure_tokens=_measure,
        request=adapter.build_request(to_messages(live), (), ModelSettings(max_output_tokens=2048)),
        measured_tokens=size(live), measure_replacement=size,
    ))
    assert result and result.compacted
    assert store.read_items(THREAD)[-1].payload["retained_seqs"] == tuple(range(2, 9))


def test_incremental_state_crossing_a_checkpoint_catches_up_hidden_receipts(store):
    from praxis.core.working_state import WorkingState

    prior = _seed(store, [ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "begin"})])
    state = WorkingState("previous", prior)
    store.append_items(
        THREAD,
        "previous",
        [
            ItemEntry(
                ItemKind.MODEL_RESPONSE,
                {
                    "request": {"instruction_versions": {"pkg/AGENTS.md": "b" * 64}},
                    "tool_calls": [{"type": "tool_call", "call_id": "x", "name": "bash", "input": {"command": "test"}}],
                },
            )
        ],
    )
    (dispatch,) = store.append_items(
        THREAD,
        "previous",
        [
            ItemEntry(
                ItemKind.TOOL_DISPATCH,
                {
                    "permission": allow_permission(),
                    "declaration_seq": 2,
                    "call_id": "x",
                    "source": "builtin",
                    "name": "bash",
                },
            )
        ],
    )
    store.append_items(
        THREAD,
        "previous",
        [
            ItemEntry(
                ItemKind.TOOL_RESULT,
                {
                    "declaration_seq": 2,
                    "call_id": "x",
                    "name": "bash",
                    "dispatch_id": dispatch.item_id,
                    "evidence": {"exit_code": 7},
                    "status": "ok",
                    "output": {"exit_code": 7},
                },
            )
        ],
    )
    result = asyncio.run(maybe_compact(
        store=store, adapter=_summary_adapter("handoff"), thread_id=THREAD, turn_id="previous",
        items=store.read_items(THREAD), limit_tokens=1, keep_tail_items=0, measure_tokens=_measure,
    ))
    assert result and result.compacted
    store.snapshot(lambda conn: state.observe_window(conn, ContextWindow(THREAD).advance(conn, "previous")[0]))
    full = WorkingState("previous", store.read_items(THREAD))
    assert state.scopes == full.scopes == ("AGENTS.md", "pkg/AGENTS.md")
    assert state.failures == full.failures and state.receipts["nonzero"][0] == 4
