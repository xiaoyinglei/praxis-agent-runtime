"""Turn-local facts that must survive replacement of the model transcript."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from sqlite3 import Connection

from praxis.core.context import tool_result_text
from praxis.core.instructions import known_scopes
from praxis.core.observations import ReadObservations
from praxis.core.tool_discovery import Discoveries
from praxis.core.tool_output import observation_header
from praxis.protocol.call_history import call_history
from praxis.protocol.items import Item, ItemKind
from praxis.protocol.json import canonical_json
from praxis.protocol.skills import SkillCatalog
from praxis.store.log import read_thread_items_tx


class WorkingState:
    """Replay original receipts on open, then consume only committed additions.

    Never derive a tool grant, process identity or instruction scope from prose.
    The plan is loaded separately from the same SQLite snapshot as the window.
    """

    def __init__(self, turn_id: str, prior: Sequence[Item]) -> None:
        self.turn_id = turn_id
        self.worker_slots: int | None = None
        self.assigned = 0
        self.reads = ReadObservations(turn_id, ())
        self.discoveries = Discoveries(turn_id, ())
        self.scopes: tuple[str, ...] = ("AGENTS.md",)
        self.commands: dict[str, int] = {}
        self.receipts: dict[str, tuple[int, str]] = {}
        self.failures: dict[str, tuple[int, str]] = {}
        self.changes: dict[str, int] = {}
        self.skills: dict[str, tuple[int, str, str]] = {}
        self.through = 0
        self.observe(prior)

    def observe_window(self, conn: Connection, items: Sequence[Item]) -> None:
        """Catch up if a checkpoint replaced rows we never saw between snapshots."""
        for item in reversed(items):
            if item.seq <= self.through:
                break
            if item.kind != ItemKind.COMPACTION_BOUNDARY:
                continue
            covered = item.payload.get("covered_seqs")
            if not isinstance(covered, tuple) or any(type(n) is int and n > self.through for n in covered):
                delta = read_thread_items_tx(conn, item.thread_id, turn_id=self.turn_id, after_seq=self.through)
                self.observe([*(i for i in items if i.seq <= self.through), *delta])
                return
            break
        self.observe(items)

    def observe(self, items: Sequence[Item]) -> None:
        batch = [i for i in items if i.turn_id == self.turn_id and i.seq > self.through]
        if not batch:
            return
        self.reads.observe(items)
        self.discoveries.observe(items)
        # A late receipt may refer to a declaration before the incremental watermark.
        source = items if any(i.kind == ItemKind.TOOL_RESULT and type(w := i.payload.get("window_seq")) is int
                              and w <= self.through for i in batch) else batch
        history = call_history(source)
        effective = {seq for seq, _ in history.results.values()}
        builtins = {i.item_id for i in source if i.kind == ItemKind.TOOL_CALL and i.payload.get("source") == "builtin"}
        if any(i.kind == ItemKind.MODEL_RESPONSE for i in batch):
            self.scopes = known_scopes(batch, self.turn_id)
        for item in batch:
            payload = item.payload
            if item.kind != ItemKind.TOOL_RESULT or item.seq not in effective:
                continue
            meta = payload.get("metadata")
            if not isinstance(meta, Mapping):
                continue
            if meta.get("reason") == "request_changed" and isinstance(meta.get("instruction_scopes"), tuple):
                self.scopes = known_scopes(batch, self.turn_id)
            dispatch = payload.get("dispatch_item_id")
            if not isinstance(dispatch, str) or dispatch not in builtins:
                continue
            name, sid = payload.get("tool_name"), meta.get("session_id")
            owner = history.owners[item.seq]
            call = history.declarations[owner]
            failed = bool(meta.get("exit_code") or meta.get("timed_out")
                          or payload.get("status") == "error" or payload.get("is_error"))
            operation = canonical_json((call.name, call.arguments))
            if failed:
                self.failures[operation] = item.seq, f"{name} failed {observation_header(payload)}"
            elif (payload.get("status") == "ok" and meta.get("state") != "running"
                  and operation in self.failures):
                old, _ = self.failures.pop(operation)
                self.receipts["retry"] = item.seq, f"{name} succeeded on retry of seq:{old}"
            if name == "invoke_skill" and payload.get("status") == "ok":
                skill, fingerprint = meta.get("skill_id"), meta.get("fingerprint")
                if isinstance(skill, str) and isinstance(fingerprint, str):
                    self.skills[skill] = item.seq, fingerprint, tool_result_text(payload)
            changes = meta.get("file_changes")
            if isinstance(changes, tuple):
                for change in changes:
                    if isinstance(change, Mapping) and isinstance(path := change.get("path"), str):
                        self.changes[path] = item.seq
            if isinstance(sid, str) and payload.get("status") == "ok":
                if name == "bash" and meta.get("state") == "running" and sid == "cmd_" + dispatch:
                    self.commands[sid] = item.seq
                if name == "manage_command" and meta.get("status") in ("completed", "cancelled", "lost"):
                    self.commands.pop(sid, None)
            if meta.get("file_changes") or meta.get("applied_files"):
                self.receipts["change"] = item.seq, "workspace change"
            if type(meta.get("exit_code")) is int or name == "verify_changes":
                key = "verification" if name == "verify_changes" else "command"
                self.receipts[key] = item.seq, f"{name} {payload.get('status')} {observation_header(payload)}"
                if meta.get("exit_code") or meta.get("timed_out"):
                    self.receipts["nonzero"] = self.receipts[key]
            if payload.get("status") == "error" or payload.get("is_error"):
                self.receipts["error"] = item.seq, f"{name} failed {observation_header(payload)}"
        self.through = batch[-1].seq

    def notes(
        self, visible: Sequence[Item], status: Callable[[str], str] | None,
        skills: SkillCatalog | None = None, *, skill_chars: int = 8192,
    ) -> str:
        live = {i.seq for i in visible if not i.payload.get("elided")}
        noted = {int(key) for i in visible if i.kind == ItemKind.SUMMARY
                 and isinstance(notes := i.payload.get("receipt_notes"), Mapping)
                 for key in notes if key.isdecimal() and len(key) < 20}
        facts = dict(self.receipts.values())
        facts.update(self.failures.values())
        lines = [f"Historical seq:{seq} {text[:240]}" for seq, text in sorted(facts.items())
                 if seq not in live and seq not in noted]
        if len(lines) > 12:
            lines = [f"{len(lines)-12} earlier observations: read_artifact find=receipts:", *lines[-12:]]
        paths = [(seq, path) for path, seq in self.changes.items() if seq not in live and seq not in noted]
        for seq, path in sorted(paths)[-8:]:
            lines.append(f"Last recorded change seq:{seq} {canonical_json(path[:160])}")
        for name, (seq, fingerprint, body) in reversed(self.skills.items()):
            if seq in live:
                continue
            manifest = skills.get(name) if skills else None
            if not manifest or manifest.disable_model_invocation or manifest.fingerprint != fingerprint:
                lines.append(f"Skill {name} changed or unavailable. Revalidate before use.")
                continue
            part = body[:skill_chars]
            skill_chars -= len(part)
            suffix = "" if part == body else f" [partial, recover seq:{seq}]"
            lines.append(f"Previously invoked skill seq:{seq} {name}{suffix}\n{part}")
        for sid, seq in self.commands.items():
            state = status(sid) if status else "unknown"
            lines.append(f"Background session_id={sid} source seq:{seq} current={state}")
        return "\n".join(lines)
