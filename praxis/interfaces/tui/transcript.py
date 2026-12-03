"""Bounded terminal projection of one thread's durable item log."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from praxis.interfaces.sdk import Item, ItemKind, PlanSnapshot, TurnStatus, latest_plan

_OPENERS = (ItemKind.USER_MESSAGE, ItemKind.OPERATOR_REQUEST)
_TERMINAL = (TurnStatus.COMPLETED, TurnStatus.FAILED, TurnStatus.CANCELLED)
_STATUSES = {status.value: status for status in TurnStatus}
_LINE_CHARS = 4096
_DELTA_CHARS = 16384


@dataclass(frozen=True, slots=True)
class TranscriptLine:
    seq: int
    text: str
    kind: str


@dataclass(frozen=True, slots=True)
class TranscriptBlock:
    turn_id: str
    first_seq: int
    last_seq: int
    status: TurnStatus
    lines: tuple[TranscriptLine, ...]


@dataclass(frozen=True, slots=True)
class ModelUsage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int | None
    provider_reported: bool


class Transcript:
    """Accumulate durable pages while keeping active work and completed history separate."""

    def __init__(
        self,
        format_item: Callable[[Item], str],
        *,
        initial_cursor: int = 0,
        history_limit: int = 100,
        live_limit: int = 100,
        lines_per_turn: int = 32,
    ) -> None:
        if initial_cursor < 0 or min(history_limit, live_limit) < 1 or lines_per_turn < 2:
            raise ValueError("invalid transcript cursor or capacity")
        self._format_item = format_item
        self._history_limit = history_limit
        self._live_limit = live_limit
        self._lines_per_turn = lines_per_turn
        self._cursor = initial_cursor
        self._live: dict[str, TranscriptBlock] = {}
        self._completed: dict[str, TranscriptBlock] = {}
        self._thread_lines: deque[TranscriptLine] = deque(maxlen=lines_per_turn)
        self._deltas: dict[str, str] = {}
        self._plan: PlanSnapshot | None = None
        self._plan_seq = 0
        self._usage_seq = 0
        self.latest_usage: ModelUsage | None = None

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def live(self) -> tuple[TranscriptBlock, ...]:
        return tuple(self._live.values())

    @property
    def completed(self) -> tuple[TranscriptBlock, ...]:
        return tuple(self._completed.values())

    @property
    def blocks(self) -> tuple[TranscriptBlock, ...]:
        return tuple(sorted((*self._completed.values(), *self._live.values()), key=lambda block: block.last_seq))

    @property
    def thread_lines(self) -> tuple[TranscriptLine, ...]:
        return tuple(self._thread_lines)

    @property
    def plan(self) -> PlanSnapshot | None:
        return self._plan

    def _new_items(self, items: Sequence[Item]) -> list[Item]:
        return sorted(
            {item.seq: item for item in items if item.seq > self._cursor}.values(),
            key=lambda item: item.seq,
        )

    def _missing(self, page: Sequence[Item]) -> dict[str, Item]:
        first: dict[str, Item] = {}
        for item in page:
            turn_id = item.turn_id
            if turn_id is not None and turn_id not in self._live and turn_id not in self._completed:
                first.setdefault(turn_id, item)
        return {turn_id: item for turn_id, item in first.items() if item.kind not in _OPENERS}

    def missing_turn_ids(self, items: Sequence[Item]) -> tuple[str, ...]:
        """Identify uncached turns whose opening facts precede the replay page."""
        return tuple(self._missing(self._new_items(items)))

    def apply_page(
        self, items: Sequence[Item], *, recovered: Mapping[str, Sequence[Item]] | None = None,
    ) -> None:
        """Merge a durable page and optional historical prefixes without moving the cursor backward.

        For missing turns, supply the opening item and recent earlier items from the same thread.
        An empty prefix states that the store confirmed the new item is the first fact for a legacy Turn.
        Recovery data never advances the cursor or clears an in-flight delta.
        """
        page = self._new_items(items)
        if not page:
            return
        supplied = recovered or {}
        prefixes: dict[str, list[Item]] = {}
        for turn_id, first in self._missing(page).items():
            prefix = {
                item.seq: item for item in supplied.get(turn_id, ())
                if item.turn_id == turn_id and item.thread_id == first.thread_id and item.seq < first.seq
            }
            if not prefix and (turn_id not in supplied or supplied[turn_id]):
                raise ValueError(f"missing durable transcript prefix for turn {turn_id!r}")
            prefixes[turn_id] = sorted(prefix.values(), key=lambda item: item.seq)
        for item in page:
            if item.turn_id is not None:
                for earlier in prefixes.pop(item.turn_id, ()):
                    self._project(earlier)
                if item.kind in (ItemKind.MODEL_RESPONSE, ItemKind.TURN_STATUS):
                    self._deltas.pop(item.turn_id, None)
            self._project(item)
        self._cursor = page[-1].seq
        self._prune()

    def _project(self, item: Item) -> None:
        turn_id = item.turn_id
        if turn_id is None:
            if item.kind == ItemKind.STEERING:
                self._thread_lines.append(self._line(item))
            return
        if item.kind == ItemKind.MODEL_RESPONSE and item.seq > self._usage_seq:
            self._usage_seq = item.seq
            self.latest_usage = self._read_usage(item.payload.get("usage"))
        if (
            item.seq > self._plan_seq and item.kind == ItemKind.TOOL_RESULT
            and item.payload.get("tool_name") == "update_plan"
            and item.payload.get("status") == "ok" and item.payload.get("is_error") is not True
        ):
            self._plan_seq = item.seq
            self._plan = latest_plan((item,))

        previous = self._live.pop(turn_id, None) or self._completed.pop(turn_id, None)
        status = previous.status if previous else TurnStatus.RUNNING
        if item.kind == ItemKind.TURN_STATUS and isinstance(value := item.payload.get("to"), str):
            status = _STATUSES.get(value, status)
        line = self._line(item)
        if previous is None:
            block = TranscriptBlock(turn_id, item.seq, item.seq, status, (line,))
        else:
            tail = (*previous.lines[1:], line)
            lines = (previous.lines[0], *tail[-(self._lines_per_turn - 1):])
            block = TranscriptBlock(turn_id, previous.first_seq, item.seq, status, lines)
        target = self._completed if status in _TERMINAL else self._live
        target[turn_id] = block

    @staticmethod
    def _read_usage(usage: object) -> ModelUsage | None:
        if not isinstance(usage, Mapping):
            return None
        inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
        if type(inputs) is not int or type(outputs) is not int or min(inputs, outputs) < 0:
            return None
        hits = usage.get("cached_input_tokens")
        return ModelUsage(
            inputs, outputs, hits if type(hits) is int and 0 <= hits <= inputs else None,
            usage.get("source") == "provider",
        )

    def _line(self, item: Item) -> TranscriptLine:
        return TranscriptLine(item.seq, self._format_item(item)[:_LINE_CHARS], item.kind)

    def _prune(self) -> None:
        while len(self._completed) > self._history_limit:
            self._completed.pop(next(iter(self._completed)))
        excess = len(self._live) - self._live_limit
        if excess > 0:
            # Keep the running turn ahead of waiting turns. Older waits remain in the store.
            ordered = sorted(
                self._live.values(), key=lambda block: (block.status is TurnStatus.RUNNING, block.last_seq),
            )
            for block in ordered[:excess]:
                self._live.pop(block.turn_id)
                self._deltas.pop(block.turn_id, None)

    def append_delta(self, turn_id: str, text: str) -> None:
        """Accumulate temporary provider output independently of the item cursor."""
        if not text or turn_id in self._completed:
            return
        previous = self._deltas.pop(turn_id, "")
        self._deltas[turn_id] = (previous + text[-_DELTA_CHARS:])[-_DELTA_CHARS:]
        if len(self._deltas) > self._live_limit:
            self._deltas.pop(next(iter(self._deltas)))

    def preview(self, turn_id: str) -> str:
        return self._deltas.get(turn_id, "")
