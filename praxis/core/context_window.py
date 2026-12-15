"""Keep the model window in memory and load only committed changes between requests."""

from __future__ import annotations

from sqlite3 import Connection

from praxis.core.context import build_context, context_checkpoint
from praxis.protocol.items import Item, ItemKind
from praxis.store.log import read_items_at_sequences_tx, read_thread_items_tx, thread_tail_seq_tx

_CONTEXT_KINDS = (
    ItemKind.USER_MESSAGE, ItemKind.STEERING, ItemKind.MODEL_RESPONSE, ItemKind.OPERATOR_REQUEST,
    ItemKind.TOOL_CALL, ItemKind.TOOL_RESULT, ItemKind.SUMMARY, ItemKind.COMPACTION_BOUNDARY,
    ItemKind.COMPLETION_FEEDBACK,
)


class ContextWindow:
    def __init__(self, thread_id: str) -> None:
        self._thread_id = thread_id
        self._active_turn: str | None = None
        self._items: list[Item] = []
        self._through_seq: int | None = None

    def advance(self, conn: Connection, turn_id: str) -> tuple[list[Item], int]:
        """Restore a checkpoint on open, then apply each newly committed row once."""
        through = self._through_seq
        base = self._items
        if through is None:
            latest = read_thread_items_tx(
                conn, self._thread_id, kinds=(ItemKind.COMPACTION_BOUNDARY,), newest_first=True, limit=1,
            )
            checkpoint = context_checkpoint(latest[0]) if latest else None
            if checkpoint is not None:
                through, retained = checkpoint
                base = read_items_at_sequences_tx(conn, self._thread_id, sorted(retained))
                if len(base) != len(retained):
                    raise ValueError("context checkpoint refers to missing events")

        tail = read_thread_items_tx(conn, self._thread_id, after_seq=through or 0, kinds=_CONTEXT_KINDS)
        if self._active_turn != turn_id or any(item.kind == ItemKind.COMPACTION_BOUNDARY for item in tail):
            # An older suspended Turn may resume after another Turn compacted its input.
            protected = read_thread_items_tx(
                conn, self._thread_id, turn_id=turn_id, before_seq=through + 1,
                kinds=(ItemKind.USER_MESSAGE, ItemKind.STEERING),
            ) if self._active_turn != turn_id and through is not None else ()
            ordered = {item.seq: item for item in (*base, *tail, *protected)}
            base = build_context([ordered[seq] for seq in sorted(ordered)], active_turn_id=turn_id)
        else:
            base.extend(tail)
        self._items = base
        self._active_turn = turn_id
        self._through_seq = thread_tail_seq_tx(conn, self._thread_id)
        return base, self._through_seq
