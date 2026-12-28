from __future__ import annotations

from typing import Any

import pytest

from praxis.interfaces.sdk import Item, ItemKind, TurnStatus
from praxis.interfaces.tui.transcript import Transcript


def _item(seq: int, turn: str | None, kind: ItemKind, **payload: Any) -> Item:
    return Item(str(seq), "thread", turn, seq, kind, payload, 0.0)


def _opening(seq: int, turn: str) -> Item:
    return _item(seq, turn, ItemKind.USER_MESSAGE, text=f"open {turn}")


def _status(seq: int, turn: str, to: TurnStatus) -> Item:
    return _item(seq, turn, ItemKind.TURN_STATUS, to=to)


def _format(item: Item) -> str:
    return str(item.payload.get("text", item.payload.get("to", item.kind)))


def test_reads_replayed_pages_once_by_durable_sequence() -> None:
    transcript = Transcript(_format)
    opening = _opening(1, "turn")
    reply = _item(2, "turn", ItemKind.MODEL_RESPONSE, text="done")
    completed = _status(3, "turn", TurnStatus.COMPLETED)

    transcript.apply_page([reply, opening, opening])
    assert transcript.cursor == 2
    transcript.apply_page([opening, reply, completed, completed])
    transcript.apply_page([completed])

    block, = transcript.blocks
    assert (transcript.cursor, block.turn_id, block.status) == (3, "turn", TurnStatus.COMPLETED)
    assert [line.seq for line in block.lines] == [1, 2, 3]
    assert [line.text for line in block.lines] == ["open turn", "done", "completed"]
    assert not transcript.missing_turn_ids([completed])


def test_completed_history_does_not_evict_pending_or_unsettled_turns() -> None:
    transcript = Transcript(_format, history_limit=3)
    transcript.apply_page([
        _opening(1, "approval"),
        _item(2, "approval", ItemKind.APPROVAL_REQUEST, text="pending approval"),
        _status(3, "approval", TurnStatus.PAUSED),
        _opening(4, "unknown"),
        _item(5, "unknown", ItemKind.TOOL_RESULT, text="unknown", status="outcome_unknown"),
        _status(6, "unknown", TurnStatus.PAUSED),
    ])
    for index in range(120):
        seq = 2 * index + 7
        transcript.apply_page([_opening(seq, str(index)), _status(seq + 1, str(index), TurnStatus.FAILED)])

    assert [block.turn_id for block in transcript.blocks] == ["approval", "unknown", "117", "118", "119"]
    assert {block.turn_id for block in transcript.live} == {"approval", "unknown"}
    assert len(transcript.completed) == 3
    assert [line.text for line in transcript.live[0].lines] == ["open approval", "pending approval", "paused"]


def test_late_terminal_record_rehydrates_the_evicted_turn_without_an_orphan() -> None:
    transcript = Transcript(_format, history_limit=2, live_limit=1)
    opening = _opening(1, "old")
    paused = _status(2, "old", TurnStatus.PAUSED)
    transcript.apply_page([opening, paused, _opening(3, "current")])
    for index in range(120):
        seq = 2 * index + 4
        transcript.apply_page([_opening(seq, str(index)), _status(seq + 1, str(index), TurnStatus.COMPLETED)])
    assert not any(block.turn_id == "old" for block in transcript.blocks)

    result = _status(244, "old", TurnStatus.COMPLETED)
    assert transcript.missing_turn_ids([result]) == ("old",)
    transcript.apply_page([result], recovered={"old": [paused, opening, result]})
    transcript.apply_page([paused, result])

    block = transcript.completed[-1]
    assert block.turn_id == "old"
    assert block.status is TurnStatus.COMPLETED
    assert (block.first_seq, block.last_seq) == (1, 244)
    assert [line.seq for line in block.lines] == [1, 2, 244]


def test_missing_durable_prefix_leaves_projection_cursor_unchanged() -> None:
    transcript = Transcript(_format, initial_cursor=15)
    late = _status(17, "late", TurnStatus.CANCELLED)
    assert transcript.missing_turn_ids([_opening(16, "new"), late]) == ("late",)
    with pytest.raises(ValueError, match="late"):
        transcript.apply_page([_opening(16, "new"), late], recovered={"late": [_opening(1, "other")]})
    assert transcript.cursor == 15
    assert transcript.blocks == ()


def test_deltas_are_bounded_and_never_advance_the_durable_cursor() -> None:
    transcript = Transcript(_format)
    transcript.append_delta("turn", "x" * 100_000 + "temporary")
    assert transcript.cursor == 0
    assert transcript.preview("turn").endswith("temporary")
    assert len(transcript.preview("turn")) < 100_000
    assert transcript.blocks == ()

    transcript.apply_page([_opening(1, "turn")])
    assert transcript.preview("turn").endswith("temporary")
    transcript.apply_page([_item(2, "turn", ItemKind.MODEL_RESPONSE, text="durable")])
    assert transcript.preview("turn") == ""
    transcript.append_delta("turn", "late")
    transcript.apply_page([_status(3, "turn", TurnStatus.COMPLETED)])
    transcript.append_delta("turn", "too late")
    assert transcript.preview("turn") == ""
    assert [line.text for line in transcript.blocks[0].lines] == ["open turn", "durable", "completed"]


def test_turn_lines_keep_opening_and_recent_items_with_bounded_text() -> None:
    transcript = Transcript(_format, lines_per_turn=3)
    transcript.apply_page([
        _opening(1, "long"),
        *[_item(seq, "long", ItemKind.TOOL_RESULT, text="x" * 100_000) for seq in range(2, 10)],
    ])
    block, = transcript.blocks
    assert [line.seq for line in block.lines] == [1, 8, 9]
    assert max(len(line.text) for line in block.lines) < 100_000


def _plan(seq: int, turn: str, step: str) -> Item:
    return _item(
        seq,
        turn,
        ItemKind.TOOL_RESULT,
        name="update_plan",
        status="ok",
        evidence={"revision": 1, "plan": [{"step_id": "step", "step": step, "status": "in_progress"}]},
    )


def test_latest_plan_survives_line_eviction_and_older_prefix_recovery() -> None:
    transcript = Transcript(_format, initial_cursor=10, lines_per_turn=2)
    transcript.apply_page([
        _opening(11, "new"), _plan(12, "new", "new plan"),
        _item(13, "new", ItemKind.MODEL_RESPONSE, text="done"),
        _status(14, "new", TurnStatus.COMPLETED),
    ])
    transcript.apply_page(
        [_status(15, "old", TurnStatus.COMPLETED)],
        recovered={"old": [_opening(1, "old"), _plan(2, "old", "old plan")]},
    )
    assert transcript.plan is not None
    assert transcript.plan.steps[0].step == "new plan"
    assert [line.seq for line in transcript.blocks[0].lines] == [11, 14]


def test_thread_wide_steering_is_bounded_and_has_its_own_cursor_entry() -> None:
    transcript = Transcript(_format, lines_per_turn=2)
    transcript.apply_page([_item(seq, None, ItemKind.STEERING, text=str(seq)) for seq in range(1, 5)])
    assert [(line.seq, line.text) for line in transcript.thread_lines] == [(3, "3"), (4, "4")]
    assert transcript.cursor == 4
    assert transcript.blocks == ()
