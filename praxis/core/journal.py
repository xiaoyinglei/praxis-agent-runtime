"""A read-only Markdown view of durable public events. Never a source of authority."""

from __future__ import annotations

from collections.abc import Sequence
from sqlite3 import Connection

from praxis.core.context import tool_result_text
from praxis.core.planning import latest_plan
from praxis.core.tool_output import render_tool_observation
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.models import declared_tool_calls
from praxis.store.log import Store, latest_turn_plan_item_tx, read_thread_items_tx

_DIALOGUE = (ItemKind.USER_MESSAGE, ItemKind.STEERING, ItemKind.MODEL_RESPONSE)
_PUBLIC = (*_DIALOGUE, ItemKind.TOOL_RESULT, ItemKind.COMPLETION_FEEDBACK, ItemKind.TURN_STATUS,
           ItemKind.COMPACTION_BOUNDARY, ItemKind.CONTEXT_DIAGNOSTIC,
           ItemKind.APPROVAL_REQUEST, ItemKind.APPROVAL_DECISION)


def _body(item: Item, *, index: bool = False) -> str:
    p = item.payload
    if item.kind == ItemKind.TOOL_RESULT:
        heading = f"{p.get('name')} {p.get('status')}"
        # Reading a journal must not make a journal of previous journal pages.
        if p.get("name") == "read_artifact":
            return heading
        return heading + "\n" + render_tool_observation(p, "" if index else tool_result_text(p))
    if item.kind == ItemKind.MODEL_RESPONSE:
        calls = ", ".join(c.name for c in declared_tool_calls(item) or ())
        text = p.get("content")
        return (text if isinstance(text, str) else "") + (f" [{calls}]" if calls else "")
    if item.kind == ItemKind.CONTEXT_DIAGNOSTIC:
        return " ".join(f"{k}={p[k]}" for k in (
            "reason", "input_tokens", "window_tokens", "output_reserve", "protected_messages", "published_tools",
        ) if k in p)
    if item.kind == ItemKind.COMPACTION_BOUNDARY:
        return f"Historical events {p.get('covered_from')}–{p.get('covered_to')}"
    if item.kind == ItemKind.APPROVAL_DECISION:
        return f"request_seq={p.get('request_seq')} verdict={p.get('decision')}"
    if item.kind == ItemKind.TURN_STATUS:
        return f"{p.get('from')} -> {p.get('to')} reason={p.get('reason')}"
    return str(p.get("text") or p.get("reason") or p.get("name") or "")


def _literal(text: str) -> str:
    return "\n".join("    " + line for line in text.splitlines())


def journal_markdown(items: Sequence[Item], *, index: bool = False) -> str:
    """An owner export or a bounded model-facing page, in original event order."""
    lines = ["# Task journal", "", "Historical observations only. Check current state before acting."]
    programs = {i.seq for i in items if i.kind == ItemKind.PROGRAM_REQUEST}
    for item in items:
        if item.kind not in _PUBLIC or item.payload.get("declaration_seq") in programs:
            continue
        body = _body(item, index=index)
        ref = "seq" if item.kind == ItemKind.TOOL_RESULT else "event"
        title = f"{ref}:{item.seq} {item.kind}"
        if index:
            preview = " ".join(body.split())[:110]
            lines.append(_literal(f"{title} {preview}"))
        else:
            lines.extend(("", "## " + title, "", _literal(body)))
    return "\n".join(lines) + "\n"


def journal_page(store: Store, thread_id: str, turn_id: str, query: str, before: int | None) -> bytes | None:
    """Only exact public dialogue and same-Turn pages. No raw reasoning, grants or internal metadata."""
    if query.startswith("event:"):
        raw = query[6:]
        if not raw.isdecimal() or len(raw) > 19 or not 0 < int(raw) < 2**63 - 1:
            return None
        n = int(raw)
        rows = store.snapshot(lambda c: read_thread_items_tx(
            c, thread_id, turn_id=turn_id, after_seq=n-1, before_seq=n+1, kinds=_DIALOGUE,
        ))
        return journal_markdown(rows).encode() if rows else None
    if before is not None and before >= 2**63:
        return None
    if query == "task.md":
        def select(conn: Connection) -> tuple[list[Item], Item | None]:
            controls = read_thread_items_tx(conn, thread_id, turn_id=turn_id,
                                            kinds=(ItemKind.USER_MESSAGE, ItemKind.STEERING))
            return controls, latest_turn_plan_item_tx(conn, turn_id)
        controls, plan = store.snapshot(select)
        if not controls:
            return None
        text = journal_markdown(controls)
        snapshot = latest_plan([plan]) if plan and plan.thread_id == thread_id else None
        if snapshot:
            text += "\n## Latest advisory plan\n\n" + _literal("\n".join(s.render() for s in snapshot.steps))
        return (text + "\n\nUse history: for the timeline and seq:N for evidence.\n").encode()
    rows = store.snapshot(
        lambda c: read_thread_items_tx(
            c,
            thread_id,
            turn_id=turn_id,
            kinds=(*_DIALOGUE, ItemKind.TOOL_RESULT),
            public_results_only=True,
            newest_first=True,
            before_seq=before,
            limit=25,
        )
    )
    text = journal_markdown(list(reversed(rows[:24])), index=True)
    if len(rows) > 24:
        text += f"Older events: before:{rows[23].seq} history:\n"
    return text.encode()
