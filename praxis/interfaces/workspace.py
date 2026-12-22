"""Workspace permissions and usage for interactive clients."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from sqlite3 import Connection
from typing import Any

from praxis.composition import resolve_declared_policy
from praxis.core.locks import WorkspaceWriteLock
from praxis.protocol.policy import PermissionPolicy, ToolRule, resolve_policy, tool_decision
from praxis.store.log import Store
from praxis.tools.builtins.paths import atomic_write_text, read_file_snapshot, workspace_parent_descriptor


def task_permissions(root: Path, request: Mapping[str, Any]) -> dict[str, object]:
    path = root / ".praxis" / "permissions.json"
    if request["op"] == "task-permissions-save":
        profile, network, search = (request.get(key) for key in ("profile", "network", "search"))
        if (
            profile not in ("workspace", "read-only", "trusted-local")
            or type(network) is not bool or type(search) is not bool
        ):
            raise ValueError("请选择有效的访问选项。")
        with WorkspaceWriteLock(root) as lease:
            if not lease.try_acquire():
                raise ValueError("工作区正在写入，请等当前操作结束后再保存。")
            with workspace_parent_descriptor(root, path, lease.fd, create=True) as parent:
                before = read_file_snapshot(parent, path.name)
                policy = resolve_declared_policy(root, None)
                if policy.revision != request.get("revision"):
                    raise ValueError("工作区配置已变化，请重新打开设置。")
                if profile == "trusted-local" and policy.profile != profile:
                    raise ValueError("请选择工作区读写或只读。")
                tools = tuple(rule for rule in policy.tools if (rule.pattern, rule.decision) != ("web_search", "deny"))
                original = policy.network.decision
                decision = ("ask" if original == "deny" else original) if network else "deny"
                policy = PermissionPolicy(
                    profile=profile, approval=policy.approval, filesystem=policy.filesystem,
                    network=policy.network.model_copy(update={"decision": decision}),
                    tools=tools if search else (*tools, ToolRule(pattern="web_search", decision="deny")),
                )
                atomic_write_text(path, policy.model_dump_json(indent=2), dir_fd=parent, before=before)
    else:
        policy = resolve_declared_policy(root, None)
    return {
        "revision": policy.revision,
        "profile": policy.profile,
        "network": policy.network.decision != "deny",
        "search": tool_decision(resolve_policy(policy, root), "web_search") != "deny",
    }


def workspace_usage(root: Path) -> dict[str, int]:
    """Summarize recorded model receipts for the workspace without loading transcripts."""
    days = 30
    totals = dict(days=days, input_tokens=0, output_tokens=0, recorded_calls=0, estimated_calls=0, unreported_calls=0)
    database = root / ".praxis" / "praxis.sqlite"
    if database.parent.is_symlink() or database.is_symlink():
        raise ValueError("工作区的用量数据库路径包含符号链接。")
    if not database.is_file():
        return totals

    def summarize(conn: Connection) -> dict[str, int]:
        for row in conn.execute(
            """
            SELECT CASE WHEN json_type(items.payload, '$.usage') = 'object'
                   THEN json_extract(items.payload, '$.usage') END FROM items
            JOIN turns ON turns.turn_id = items.turn_id
            WHERE items.created_at >= ?
              AND COALESCE(json_extract(turns.binding, '$.model'), '') != 'scripted'
              AND (items.kind IN ('model_response', 'summary') OR (
                items.kind = 'approval_review' AND json_extract(items.payload, '$.phase') = 'finished'
                AND (json_extract(items.payload, '$.model') IS NOT NULL
                     OR json_extract(items.payload, '$.usage') IS NOT NULL)
              ))
            """,
            (time.time() - days * 86400,),
        ):
            usage = json.loads(row[0]) if isinstance(row[0], str) else None
            if not isinstance(usage, dict) or any(
                type(usage.get(key)) is not int or not 0 <= usage[key] <= 2**53 - 1
                for key in ("input_tokens", "output_tokens")
            ):
                totals["unreported_calls"] += 1
                continue
            totals["input_tokens"] += usage["input_tokens"]
            totals["output_tokens"] += usage["output_tokens"]
            totals["recorded_calls"] += 1
            totals["estimated_calls"] += usage.get("source") == "estimated"
        return totals

    with closing(Store(database, read_only=True)) as store:
        return store.snapshot(summarize)
