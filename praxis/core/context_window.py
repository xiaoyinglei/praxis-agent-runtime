"""Keep the model window in memory and load only committed changes between requests."""

from __future__ import annotations

from sqlite3 import Connection

from praxis.core.context import (
    CONTEXT_CHECKPOINT_VERSION,
    build_context,
    checkpoint_digest,
    context_checkpoint,
    retained_digest,
)
from praxis.protocol.items import Item, ItemKind
from praxis.store.log import read_items_at_sequences_tx, read_thread_items_tx, thread_tail_seq_tx

_CONTEXT_KINDS = (
    ItemKind.USER_MESSAGE,
    ItemKind.STEERING,
    ItemKind.MODEL_RESPONSE,
    ItemKind.OPERATOR_REQUEST,
    ItemKind.PROGRAM_REQUEST,
    ItemKind.TOOL_DISPATCH,
    ItemKind.TOOL_RESULT,
    ItemKind.SUMMARY,
    ItemKind.COMPACTION_BOUNDARY,
    ItemKind.COMPLETION_FEEDBACK,
    ItemKind.CHILD_RESULT,
)


class CorruptRetainedHistoryError(ValueError):
    """The sealed index is intact but primary records are missing or altered."""


def _valid_pair(
    boundary: Item, summary: Item | None, rows: dict[int, Item], parent: Item | None,
) -> bool:
    p = boundary.payload
    checkpoint = context_checkpoint(boundary)
    if checkpoint is None:
        return False
    through, retained = checkpoint
    if p.get("algorithm_version") == "v2" and "window_id" not in p:
        return retained.issubset(rows)  # Early manifest-only checkpoints.
    if (summary is None or summary.kind != ItemKind.SUMMARY or summary.turn_id != boundary.turn_id
            or not isinstance(p.get("window_id"), str) or not summary.payload.get("text")
            or not through < summary.seq
            or p.get("previous_window_id") != (parent.payload.get("window_id") if parent else None)
            or any(summary.payload.get(k) != p.get(k) for k in (
                "window_id", "source_through_seq", "covered_from", "covered_to",
            ))):
        return False
    covered = p.get("covered_seqs")
    if (not isinstance(covered, tuple) or not covered
            or any(type(i) is not int or not 0 < i <= through or i in retained for i in covered)):
        return False
    if p.get("algorithm_version") in ("v3", CONTEXT_CHECKPOINT_VERSION):
        if p.get("checkpoint_digest") != checkpoint_digest(summary.payload, p):
            return False
        if p.get("algorithm_version") == CONTEXT_CHECKPOINT_VERSION:
            if not retained.issubset(rows) or p.get("retained_digest") != retained_digest(
                [rows[n] for n in retained]
            ):
                raise CorruptRetainedHistoryError(f"source records disagree with checkpoint {boundary.seq}")
        return retained.issubset(rows)
    if not retained.issubset(rows):
        return False
    # Legacy v2 lacks a seal. Verify the partition against its actual source.
    source = build_context([i for i in rows.values() if i.seq <= through], active_turn_id=boundary.turn_id)
    return all(i.kind == ItemKind.COMPACTION_BOUNDARY or i.seq in retained or i.seq in covered for i in source)


class ContextWindow:
    def __init__(self, thread_id: str) -> None:
        self._thread_id = thread_id
        self._active_turn: str | None = None
        self._items: list[Item] = []
        self._through_seq: int | None = None

    def advance(self, conn: Connection, turn_id: str, *, replay: bool = False) -> tuple[list[Item], int]:
        """Restore a checkpoint on open, then apply each newly committed row once."""
        through = None if replay else self._through_seq
        base = [] if through is None else self._items
        parent = next((i for i in reversed(base) if i.kind == ItemKind.COMPACTION_BOUNDARY), None)
        chain: list[Item] = []
        if through is None and not replay:
            # Validate ancestors before allowing any descendant to hide rows.
            # Load only handoffs and referenced retained rows, never the entire
            # superseded transcript on the healthy fast path.
            chain = read_thread_items_tx(
                conn, self._thread_id, kinds=(ItemKind.SUMMARY, ItemKind.COMPACTION_BOUNDARY),
            )
            boundaries = [i for i in chain if i.kind == ItemKind.COMPACTION_BOUNDARY]
            if boundaries and all(b.payload.get("algorithm_version") in ("v3", CONTEXT_CHECKPOINT_VERSION)
                                  for b in boundaries):
                rows = {i.seq: i for i in chain}
                indices = {n for b in boundaries if (cp := context_checkpoint(b)) for n in cp[1]}
                rows.update((r.seq, r) for r in read_items_at_sequences_tx(
                    conn, self._thread_id, sorted(indices.difference(rows)),
                ))
                for b in boundaries:
                    if not _valid_pair(b, rows.get(b.seq - 1), rows, parent):
                        return self.advance(conn, turn_id, replay=True)
                    parent = b
                # The final pair will also be checked with the actual suffix.
                parent = boundaries[-2] if len(boundaries) > 1 else None
                last = context_checkpoint(boundaries[-1])
                assert last is not None
                through, retained = last
                base = [rows[n] for n in sorted(retained)]

        if through is not None and chain:
            kinds = tuple(k for k in _CONTEXT_KINDS if k not in (ItemKind.SUMMARY, ItemKind.COMPACTION_BOUNDARY))
            tail = read_thread_items_tx(conn, self._thread_id, after_seq=through, kinds=kinds)
            tail.extend(i for i in chain if i.seq > through)
            tail.sort(key=lambda i: i.seq)
        else:
            tail = read_thread_items_tx(conn, self._thread_id, after_seq=through or 0, kinds=_CONTEXT_KINDS)
        if any(i.kind in (ItemKind.COMPACTION_BOUNDARY, ItemKind.SUMMARY) for i in tail):
            # Validate the pair before protocol normalization can turn a lost
            # result into a synthetic response. Reject both halves on failure.
            rows = {i.seq: i for i in (*base, *tail)}
            rejected = {i.seq for i in tail if i.kind == ItemKind.SUMMARY and "window_id" in i.payload}
            for boundary in tail:
                if boundary.kind != ItemKind.COMPACTION_BOUNDARY:
                    continue
                if boundary.payload.get("algorithm_version") == "v1":
                    parent = boundary
                    continue
                summary = rows.get(boundary.seq - 1)
                if not _valid_pair(boundary, summary, rows, parent):
                    rejected.add(boundary.seq)
                    rows.pop(boundary.seq, None)
                    if summary and summary.seq in rejected:
                        rows.pop(summary.seq, None)
                    continue
                rejected.discard(boundary.seq - 1)
                parent = boundary
            if rejected:
                if through is not None:
                    self._items, self._through_seq, self._active_turn = [], None, None
                    return self.advance(conn, turn_id, replay=True)
                tail = [i for i in tail if i.seq not in rejected]
        if (through is None or self._active_turn != turn_id
                or any(item.kind == ItemKind.COMPACTION_BOUNDARY for item in tail)):
            # An older suspended Turn may resume after another Turn compacted its input.
            protected = read_thread_items_tx(
                conn, self._thread_id, turn_id=turn_id, before_seq=through + 1,
                kinds=(ItemKind.USER_MESSAGE, ItemKind.STEERING, ItemKind.CHILD_RESULT),
            ) if self._active_turn != turn_id and through is not None else ()
            ordered = {item.seq: item for item in (*base, *tail, *protected)}
            base = build_context([ordered[seq] for seq in sorted(ordered)], active_turn_id=turn_id)
        else:
            base.extend(tail)
        self._items = base
        self._active_turn = turn_id
        self._through_seq = thread_tail_seq_tx(conn, self._thread_id)
        return base, self._through_seq
