"""Praxis verify 离线校验。

只读扫描,问题累积,永不修复。设计参考 §5.1。

已知状态的合法取值(核心统计机见 Task 7 构建):core/statemachine.TurnStatus;
现阶段以硬编码集合为准,新增 status 值时仅报错不抛业务异常。
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from sqlite3 import Connection, Row

from praxis.protocol.call_history import call_history
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import JsonValue, canonical_json, freeze_json
from praxis.protocol.models import declared_tool_calls
from praxis.protocol.tools import args_digest
from praxis.store.log import Store
from praxis.store.tool_records import DECLARATIONS

_KNOWN_TURN_STATUSES: frozenset[str] = frozenset(
    {"running", "paused", "interrupted", "completed", "failed", "cancelled"}
)


@dataclass(frozen=True)
class VerifyReport:
    """一次校验的只读报告。"""

    ok: bool
    problems: tuple[str, ...]
    checked_items: int


type _Projection = dict[tuple[str, str, int], tuple[str, str | None, int | None]]


def _check_snapshots(conn: Connection, problems: list[str]) -> dict[str, str | None]:
    """Index content-addressed objects without printing their private fields."""
    names: dict[str, str | None] = {}
    for version, body in conn.execute("SELECT version, body FROM tool_snapshots"):
        try:
            data = json.loads(body)
            if not isinstance(data, dict) or body != canonical_json(data):
                raise ValueError("non-canonical object")
            if hashlib.sha256(body.encode()).hexdigest() != version:
                raise ValueError("digest mismatch")
        except (TypeError, ValueError, RecursionError):
            problems.append(f"invalid tool snapshot {version}")
            continue
        definition = data.get("definition")
        names[version] = definition.get("name") if isinstance(definition, dict) else None
    return names


def _matches_approval(item: Item, decision: Item, request: Item) -> bool:
    """A decision belongs to one normalized input and one resolved access scope."""
    approved, current = request.payload, item.payload
    permission = current.get("permission")
    if not isinstance(permission, Mapping) or permission.get("decision") != decision.payload.get("decision"):
        return False
    if any(current.get(key) != approved.get(key) for key in ("declaration_seq", "call_id")):
        return False
    if item.kind == ItemKind.TOOL_DISPATCH:
        if current.get("name") != approved.get("name") or not isinstance(value := current.get("input"), Mapping):
            return False
        if args_digest(value) != approved.get("input_hash"):
            return False
        access: JsonValue = current
    else:
        access = current.get("access")
    return isinstance(access, Mapping) and all(access.get(k) == approved.get(k) for k in ("effects", "targets"))


def _check_authority(items: list[Item]) -> list[str]:
    """Check approval and program references in commit order, independently of projections."""
    issues: list[str] = []
    requests: dict[int, Item] = {}
    decisions: dict[int, tuple[Item, Item]] = {}
    programs: dict[str, Item] = {}
    for item in items:
        p = item.payload
        location = f"{item.thread_id}/seq={item.seq}"
        if item.kind == ItemKind.APPROVAL_REQUEST:
            value = p.get("input")
            if not isinstance(value, Mapping) or args_digest(value) != p.get("input_hash"):
                issues.append(f"invalid approval input at {location}")
            requests[item.seq] = item
        elif item.kind == ItemKind.APPROVAL_DECISION:
            seq = p.get("request_seq")
            request = requests.get(seq) if type(seq) is int else None
            if request is None or request.turn_id != item.turn_id or p.get("decision") not in ("allow", "deny"):
                issues.append(f"invalid approval request reference at {location}")
            else:
                decisions[item.seq] = item, request
        elif item.kind in (ItemKind.TOOL_DISPATCH, ItemKind.TOOL_RESULT):
            permission = p.get("permission")
            if isinstance(permission, Mapping) and "approval_seq" in permission:
                seq = permission["approval_seq"]
                pair = decisions.get(seq) if type(seq) is int else None
                if pair is None or pair[0].turn_id != item.turn_id or not _matches_approval(item, *pair):
                    issues.append(f"invalid approval decision reference at {location}")
            if item.kind == ItemKind.TOOL_DISPATCH and "sandbox" in p:
                programs[item.item_id] = item
            elif item.kind == ItemKind.TOOL_RESULT and isinstance(dispatch := p.get("dispatch_id"), str):
                programs.pop(dispatch, None)
        elif item.kind == ItemKind.PROGRAM_REQUEST:
            parent = p.get("parent_dispatch_id")
            active = programs.get(parent) if isinstance(parent, str) else None
            sandbox = active.payload.get("sandbox") if active else None
            basis = p.get("request")
            versions = basis.get("tool_versions") if isinstance(basis, Mapping) else None
            calls = declared_tool_calls(item)
            if (
                active is None
                or active.turn_id != item.turn_id
                or not isinstance(sandbox, Mapping)
                or sandbox.get("network") is not False
                or sandbox.get("workspace") != "none"
                or not isinstance(versions, Mapping)
                or versions != sandbox.get("tool_versions")
                or not calls
                or calls[0].name not in versions
            ):
                issues.append(f"invalid program grant or parent dispatch at {location}")
    return issues


def _check_thread_rows(
    rows: list[Row], expected: _Projection, snapshots: dict[str, str | None],
) -> list[str]:
    """Check seq contiguity + raw-payload JSON/type + orphan tool_dispatch for one thread."""
    problems: list[str] = []
    expected_seq = 1
    tid = rows[0]["thread_id"] if rows else "?"

    # -- seq contiguous ---------------------------------------------------------
    for row in rows:
        if row["seq"] != expected_seq:
            problems.append(
                f"seq gap in thread {tid}: expected {expected_seq}, got {row['seq']}"
            )
        expected_seq = row["seq"] + 1

    # -- Single-pass: JSON parse/type-check + collect call_ids ------------------
    items: list[Item] = []
    for row in rows:
        raw = str(row["payload"])
        try:
            parsed = json.loads(raw)
            freeze_json(parsed, path="$")
        except (ValueError, TypeError, RecursionError):
            problems.append(
                f"corrupt payload at {tid}/seq={row['seq']} "
                f"(item_id={row['item_id']}): JSON parse failure"
            )
            continue

        # Finding 1: valid JSON but non-object type — not usable as tool metadata
        if not isinstance(parsed, dict):
            problems.append(
                f"non-object payload at {tid}/seq={row['seq']} "
                f"(item_id={row['item_id']}): expected dict, got {type(parsed).__name__}"
            )
            continue

        location = f"{tid}/seq={row['seq']}"
        if row["kind"] in DECLARATIONS and isinstance(request := parsed.get("request"), dict):
            versions = request.get("tool_versions")
            if not isinstance(versions, dict) or any(
                not isinstance(version, str) or snapshots.get(version) != name for name, version in versions.items()
            ):
                problems.append(f"missing or mismatched tool version at {location}")
        if row["kind"] in (ItemKind.TOOL_DISPATCH, ItemKind.APPROVAL_REQUEST, ItemKind.TOOL_RESULT):
            permission = parsed.get("permission")
            if isinstance(permission, dict):
                policy = permission.get("policy_version")
                if not isinstance(policy, str) or policy not in snapshots or snapshots[policy] is not None:
                    problems.append(f"missing policy snapshot at {location}")

        items.append(Item(
            row["item_id"], tid, row["turn_id"], row["seq"], row["kind"], parsed, row["created_at"],
        ))

    problems.extend(_check_authority(items))
    history = call_history(items)
    problems.extend(f"thread {tid}: {issue}" for issue in history.issues)
    for key, declaration in history.declarations.items():
        turn, window, call_id = key
        dispatch = history.dispatches.get(key)
        ref = history.results.get(key)
        if turn is not None:
            expected[turn, call_id, window] = declaration.name, dispatch, ref[0] if ref else None
        if dispatch is not None and ref is None:
            problems.append(
                f"orphan tool_dispatch {call_id!r} in thread {tid}, turn {turn}, "
                f"window {window}, dispatch {dispatch}: no matching tool_result"
            )

    return problems


def verify_store(store: Store) -> VerifyReport:
    """Read-only verification scan of the entire store.

    Checks performed (never raises business exceptions, never repairs):

    1. Per-thread: ``seq`` values are contiguous integers starting from 1.
    2. Each item's stored payload parses as valid JSON.
    3. Every turn's ``status`` is in the known set.
    4. Tool and policy snapshots are intact and match their references.
    5. Permissions refer to the exact approval and program grants to their active parent.
    6. Each dispatch has a matching receipt and the derived windows agree with the log.

    All problems are accumulated into :class:`VerifyReport.problems`.
    """

    def _scan(conn: Connection) -> VerifyReport:
        problems: list[str] = []

        # -- Read all items grouped by thread -----------------------------------
        item_rows = conn.execute(
            "SELECT item_id, thread_id, turn_id, seq, kind, payload, created_at "
            "FROM items ORDER BY thread_id, seq"
        ).fetchall()

        thread_map: dict[str, list[Row]] = defaultdict(list)
        for r in item_rows:
            thread_map[r["thread_id"]].append(r)

        # -- Per-thread checks --------------------------------------------------
        snapshots = _check_snapshots(conn, problems)
        expected: _Projection = {}
        for rows in thread_map.values():
            problems.extend(_check_thread_rows(rows, expected, snapshots))

        actual = {
            (turn, cid, seq): (name, dispatch, result)
            for turn, cid, seq, name, dispatch, result in conn.execute(
                "SELECT turn_id, call_id, window_seq, tool_name, dispatch_item_id, result_seq FROM tool_windows"
            )
        }
        for key in sorted(actual.keys() | expected.keys()):
            if actual.get(key) != expected.get(key):
                problems.append(f"tool_windows mismatch at {key!r}")

        # -- Turn status check --------------------------------------------------
        turn_rows = conn.execute(
            "SELECT turn_id, thread_id, status FROM turns ORDER BY created_at, turn_id"
        ).fetchall()
        for tr in turn_rows:
            if tr["status"] not in _KNOWN_TURN_STATUSES:
                problems.append(
                    f"unknown turn status {tr['status']!r} for turn {tr['turn_id']!r} "
                    f"(thread {tr['thread_id']})"
                )

        result: VerifyReport = VerifyReport(
            ok=len(problems) == 0,
            problems=tuple(problems),
            checked_items=len(item_rows),
        )
        return result

    return store.snapshot(_scan)
