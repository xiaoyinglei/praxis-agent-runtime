"""Compare completed workspace reads in a Turn. Never bypass a tool dispatch."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

from praxis.core.context import tool_result_text
from praxis.protocol.call_history import call_history
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import canonical_json
from praxis.protocol.tools import ToolEffect


class ReadObservations:
    """Index only digests and receipt sequences, rebuilt from the Turn on resume."""

    def __init__(self, turn_id: str, prior: Sequence[Item]) -> None:
        self._turn_id = turn_id
        self._last: dict[bytes, tuple[bytes, int]] = {}
        self._previous: dict[int, int] = {}
        self._through = 0
        self.observe(prior)

    def observe(self, items: Sequence[Item]) -> None:
        """Only compare effective, successful reads of the same target and arguments."""
        recent = [i for i in items if i.seq > self._through and i.turn_id == self._turn_id]
        results = [i for i in recent if i.kind == ItemKind.TOOL_RESULT]
        if not results:
            return
        # A resumed batch can finish a declaration from before the watermark.
        # In the common case, pair just the newly completed batch.
        window = recent if all(
            type(owner := i.payload.get("window_seq")) is int and owner > self._through for i in results
        ) else items
        history = call_history(window)
        calls = {i.item_id: i.payload for i in window if i.kind == ItemKind.TOOL_CALL}
        for seq, pos in sorted(history.results.values()):
            item = window[pos]
            if seq <= self._through or item.turn_id != self._turn_id:
                continue
            result = item.payload
            dispatch = result.get("dispatch_item_id")
            call = calls.get(dispatch) if isinstance(dispatch, str) else None
            if (not call or call.get("source") != "builtin" or call.get("idempotent") is not True
                    or call.get("effects") != (ToolEffect.READ_WORKSPACE,) or call.get("workspace_writable")
                    or result.get("status") != "ok" or result.get("is_error") or result.get("truncated")
                    or not isinstance(args := call.get("args_digest"), str)):
                continue
            target = canonical_json((call.get("tool_name"), args, call.get("targets")))
            key = hashlib.sha256(target.encode()).digest()
            body = canonical_json((result.get("metadata"), result.get("content")))
            digest = hashlib.sha256(body.encode()).digest()
            prior = self._last.get(key)
            if prior and prior[0] == digest:
                self._previous[seq] = prior[1]
            self._last[key] = digest, seq
        self._through = max(i.seq for i in recent)

    def retain(self, visible: Sequence[Item]) -> None:
        """Only prune after a committed checkpoint, never during candidate measurement."""
        self._previous = {i.seq: self._previous[i.seq] for i in visible if i.seq in self._previous}

    def project(self, visible: list[Item]) -> dict[str, int]:
        """Keep the latest body in full, preserve every call pair, and report fresh matches."""
        matches: dict[str, int] = {}
        latest: dict[int, int] = {}
        fresh = True
        for index in reversed(range(len(visible))):
            item = visible[index]
            if item.turn_id != self._turn_id:
                continue
            if item.kind == ItemKind.MODEL_RESPONSE:
                fresh = False
            if item.kind != ItemKind.TOOL_RESULT or item.payload.get("elided"):
                continue
            seq = item.seq
            previous = self._previous.get(seq)
            if previous is not None:
                if fresh:
                    matches[str(seq)] = previous
                latest[previous] = latest.get(seq, seq)
            if seq in latest:
                text = f"[seq:{seq} identical read, full result at seq:{latest[seq]} below]"
                if len(text) >= len(tool_result_text(item.payload)):
                    continue
            elif previous is not None:
                text = f"[seq:{seq} unchanged from the same read at seq:{previous}]\n{tool_result_text(item.payload)}"
            else:
                continue
            visible[index] = replace(item, payload={
                **item.payload, "content": ({"type": "text", "data": {"text": text}},),
            })
        return matches
