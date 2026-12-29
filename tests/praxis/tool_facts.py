"""Build real declaration windows for isolated dispatch tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from praxis.core.budget import BudgetTracker
from praxis.core.events import EventBus
from praxis.core.pipeline import DispatchContext, ExecCtx, Receipt, execute
from praxis.core.tool_discovery import tool_revision
from praxis.core.turn import TurnIdentity
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.permission import PermissionContext, PermissionMode
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.tools import BoundCall, Tool
from praxis.store.log import ItemEntry, Store
from praxis.store.tool_records import snapshot


def turn_context(
    store: Store, bus: EventBus, workspace: Path, identity: TurnIdentity, *,
    tools: Mapping[str, Tool] | None = None, mode: PermissionMode = "on-request", budget: BudgetTracker | None = None,
) -> DispatchContext:
    """A dispatch context for a Turn already created by the test."""
    policy = PermissionPolicy()
    return DispatchContext(
        store=store, bus=bus, workspace=workspace, tools=tools or {},
        thread_id=identity.thread_id, turn_id=identity.turn_id,
        permissions=PermissionContext(workspace=str(workspace), policy=policy, mode=mode),
        budget=budget,
    )


def allow_permission():
    return {"decision": "allow", "reason": "test", "policy_version": "0" * 64}


def declare(call: ToolCall, ctx: ExecCtx) -> BoundCall:
    through = ctx.store.snapshot(
        lambda db: db.execute(
            "SELECT coalesce(max(seq),0) FROM items WHERE thread_id=?",
            (ctx.thread_id,),
        ).fetchone()[0]
    )
    versions = {name: tool_revision(tool) for name, tool in ctx.tools.items()}
    request = {"through_seq": through, "tool_versions": versions, "instruction_versions": {}}
    (item,) = ctx.store.append_items(
        ctx.thread_id,
        ctx.turn_id,
        [
            ItemEntry(ItemKind.OPERATOR_REQUEST, {"request": request, "tool_calls": (call.block(),)}),
        ],
    )
    return BoundCall(call.call_id, call.name, call.input, item.seq, request=request)


async def dispatch(call: ToolCall, ctx: ExecCtx) -> Receipt:
    return await execute(declare(call, ctx), ctx)


def fact(seq, kind, payload, turn="turn"):
    return Item(f"item-{seq}", "thread", turn, seq, kind, payload, 0)


def model(seq, *calls, turn="turn", content=""):
    return fact(
        seq,
        ItemKind.MODEL_RESPONSE,
        {
            "request": {
                "through_seq": seq - 1,
                "tool_versions": {c.name: "0" * 64 for c in calls},
                "instruction_versions": {},
            },
            "content": content,
            "tool_calls": tuple(c.block() for c in calls),
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "finish_reason": "tool_calls" if calls else "stop",
        },
        turn,
    )


def dispatched(seq, declaration, call):
    return fact(
        seq,
        ItemKind.TOOL_DISPATCH,
        {
            "declaration_seq": declaration.seq,
            "call_id": call.call_id,
            "name": call.name,
            "input": call.input,
            "effects": (),
            "targets": (),
            "permission": allow_permission(),
        },
        declaration.turn_id,
    )


def settled(seq, declaration, call, dispatch=None, *, status="ok", **fields):
    payload = {
        "call_id": call.call_id,
        "declaration_seq": declaration.seq,
        "name": call.name,
        "status": status,
        **fields,
    }
    if dispatch is not None:
        payload["dispatch_id"] = dispatch.item_id
    if status == "denied":
        payload["permission"] = {"decision": "deny", "reason": "test", "policy_version": "0" * 64}
    if status != "ok":
        payload.setdefault("error", {"code": status, "message": status})
    return fact(seq, ItemKind.TOOL_RESULT, payload, declaration.turn_id)


def window(name, output, *, evidence=None, call_id="receipt", start=1, turn="turn", **fields):
    call = ToolCall(call_id, name, {})
    declaration = model(start, call, turn=turn)
    sent = dispatched(start + 1, declaration, call)
    result = settled(start + 2, declaration, call, sent, output=output, evidence=evidence or {}, **fields)
    return [declaration, sent, result]


def append_history(store, thread, turn, entries):
    """Build actual declarations and attempts with IDs allocated by SQLite at append time."""
    from praxis.store.log import append_items_tx

    def append(conn):
        through = conn.execute("SELECT coalesce(max(seq),0) FROM items WHERE thread_id=?", (thread,)).fetchone()[0]
        calls = {}
        attempts = {}
        unresolved = {}
        written = []

        def put(kind, payload):
            nonlocal through
            (item,) = append_items_tx(conn, thread, turn, [ItemEntry(kind, payload)])
            through = item.seq
            return item

        def send(cid, extra):
            seq, block = calls[cid]
            attempt = put(
                ItemKind.TOOL_DISPATCH,
                {
                    "call_id": cid,
                    "name": block["name"],
                    "input": block["input"],
                    "source": "builtin",
                    "effects": (),
                    "targets": (),
                    "permission": {
                        "decision": "allow",
                        "reason": "test",
                        "policy_version": snapshot(conn, {"mode": "test"}),
                    },
                    **extra,
                    "declaration_seq": seq,
                },
            )
            attempts[cid] = attempt.item_id
            return attempt

        for entry in entries:
            kind = entry.kind
            payload = dict(entry.payload)
            cid = payload.get("call_id")
            if kind == ItemKind.MODEL_RESPONSE:
                blocks = payload.get("tool_calls", ())
                payload.setdefault(
                    "request",
                    {
                        "through_seq": through,
                        "instruction_versions": {},
                        "tool_versions": {
                            block["name"]: snapshot(conn, {"definition": {"name": block["name"]}}) for block in blocks
                        },
                    },
                )
                payload.setdefault("content", "")
                payload.setdefault("tool_calls", ())
                payload.setdefault("finish_reason", "tool_calls" if blocks else "stop")
                payload.setdefault("usage", {"input_tokens": 1, "output_tokens": 1})
                item = put(kind, payload)
                for block in blocks:
                    key = block["call_id"]
                    calls[key] = (item.seq, block)
                    attempts.pop(key, None)
                    unresolved.pop(key, None)
            elif kind == ItemKind.TOOL_DISPATCH:
                item = send(cid, payload)
            elif kind == ItemKind.TOOL_RESULT:
                seq, block = calls[cid]
                payload["declaration_seq"] = seq
                status = payload.setdefault("status", "ok")
                if status not in ("denied", "not_executed"):
                    if cid not in attempts:
                        send(cid, {})
                    payload["dispatch_id"] = attempts[cid]
                if status == "ok":
                    payload.setdefault("output", None)
                else:
                    payload.setdefault("error", {"code": status, "message": status})
                if cid in unresolved:
                    payload["resolves_seq"] = unresolved.pop(cid)
                item = put(kind, payload)
                if status == "outcome_unknown":
                    unresolved[cid] = item.seq
            else:
                item = put(kind, payload)
            written.append(item)
        return written

    return store.transact(append)
