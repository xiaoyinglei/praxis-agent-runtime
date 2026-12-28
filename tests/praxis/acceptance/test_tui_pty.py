"""Exercise Praxis chat as a foreground program on a controlling terminal."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from hashlib import sha256
from pathlib import Path

import pytest
from wcwidth import wcswidth, wcwidth

from praxis.core.events import EventBus
from praxis.core.statemachine import transition
from praxis.interfaces.sdk import (
    ArtifactStore,
    AttachmentRef,
    ChannelRegistration,
    CIRequest,
    HostJob,
    HostJobs,
    ItemKind,
    ModelResponse,
    PermissionPolicy,
    ScriptedAdapter,
    Session,
    ToolRule,
    TurnStatus,
    Usage,
    open_channels,
    open_session,
    open_session_controls,
)
from praxis.protocol.agents import ROOT_WORKSPACE_KEY
from praxis.store.log import ItemEntry
from praxis.store.turns import create_turn
from tests.praxis.acceptance.test_background_host import HostCLI, _turn_with_status, _wait_for

_TERMINAL = r"""
import fcntl
import os
import sys
import termios

fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.tcsetpgrp(0, os.getpgrp())
assert os.tcgetpgrp(0) == os.getpgrp()
os.execv(sys.argv[1], sys.argv[1:])
"""
_ROWS, _COLUMNS = 36, 132
_VT100 = re.compile(
    r"\x1b\[([0-?]*)([ -/]*)([@-~])|\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][0-9A-Za-z]|[@-Z\\-_])|[^\x1b]"
)
_CURSOR_REQUEST = b"\x1b[6n"
_F2 = b"\x1b[12~"
_F3 = b"\x1b[13~"
_F4 = b"\x1b[14~"
_F5 = b"\x1b[15~"
_F6 = b"\x1b[17~"
_F10 = b"\x1b[21~"
_PAGE_DOWN = b"\x1b[6~"
_PAGE_UP = b"\x1b[5~"
_CTRL_C = b"\x03"
_CTRL_E = b"\x05"
_CTRL_U = b"\x15"


def _screen(output: bytes) -> str:
    """Replay the cursor operations used by the PTY renderer, ignoring color."""
    def blank() -> list[str]:
        return [" "] * _COLUMNS

    frame = [blank() for _ in range(_ROWS)]
    row = column = 0
    wrap = True
    for token in _VT100.finditer(output.decode("utf-8", errors="replace")):
        sequence, _, command = token.groups()
        char = token[0]
        if command is not None:
            if sequence.startswith("?"):
                if command == "h" and sequence == "?1049":
                    frame = [blank() for _ in range(_ROWS)]
                    row = column = 0
                elif sequence == "?7" and command in ("h", "l"):
                    wrap = command == "h"
                continue
            if command not in "ABCDEFGHJKXdf":
                continue
            values = [int(value or 0) for value in sequence.split(";")]
            count = values[0] or 1
            if command in ("H", "f"):
                row = count - 1
                column = (values[1] or 1) - 1 if len(values) > 1 else 0
            elif command in ("A", "B", "E", "F"):
                row += (-count if command in ("A", "F") else count)
                if command in ("E", "F"):
                    column = 0
            elif command in ("C", "D"):
                column += count if command == "C" else -count
            elif command == "G":
                column = count - 1
            elif command == "d":
                row = count - 1
            elif command == "K":
                start = 0 if values[0] in (1, 2) else column
                stop = column + 1 if values[0] == 1 else _COLUMNS
                frame[row][start:stop] = blank()[start:stop]
            elif command == "J":
                if values[0] in (2, 3):
                    frame = [blank() for _ in range(_ROWS)]
                elif values[0] == 0:
                    frame[row][column:] = blank()[column:]
                    frame[row + 1:] = [blank() for _ in frame[row + 1:]]
                elif values[0] == 1:
                    frame[row][:column + 1] = blank()[:column + 1]
                    frame[:row] = [blank() for _ in frame[:row]]
            elif command == "X":
                stop = min(column + count, _COLUMNS)
                frame[row][column:stop] = blank()[column:stop]
            row = min(max(row, 0), _ROWS - 1)
            column = min(max(column, 0), _COLUMNS - 1)
        elif char == "\r":
            column = 0
        elif char in ("\n", "\x1bD"):
            if row == _ROWS - 1:
                frame = [*frame[1:], blank()]
            else:
                row += 1
        elif char == "\b":
            column = max(0, column - 1)
        elif len(char) == 1 and (width := wcwidth(char)) > 0:
            if column + width > _COLUMNS:
                if not wrap:
                    column = _COLUMNS - width
                else:
                    if row == _ROWS - 1:
                        frame = [*frame[1:], blank()]
                    else:
                        row += 1
                    column = 0
            frame[row][column] = char
            if width == 2:
                frame[row][column + 1] = ""
            column += width
    return "\n".join("".join(line).rstrip() for line in frame)


class Terminal:
    def __init__(self, process: subprocess.Popen[bytes], master: int) -> None:
        self.process = process
        self.master = master
        self.output = bytearray()
        self.keys: list[str] = []
        self._cursor_request_count = 0

    def _read(self, timeout: float) -> bool:
        if not select.select([self.master], [], [], timeout)[0]:
            return False
        try:
            chunk = os.read(self.master, 65536)
        except OSError as exc:
            if exc.errno != errno.EIO:
                raise
            return False
        if not chunk:
            return False
        self.output.extend(chunk)
        requests = self.output.count(_CURSOR_REQUEST)
        for _ in range(requests - self._cursor_request_count):
            # A live terminal normally answers Device Status Report requests.
            os.write(self.master, b"\x1b[1;1R")
        self._cursor_request_count = requests
        return True

    def text(self) -> str:
        return _screen(bytes(self.output))

    def mark(self) -> int:
        while self._read(0):
            pass
        return len(self.output)

    def send(self, keys: bytes) -> int:
        cursor = self.mark()
        self.keys.append(repr(keys))
        assert os.write(self.master, keys) == len(keys)
        return cursor

    def command(self, text: str) -> int:
        return self.send(text.encode("utf-8") + b"\r")

    def expect(self, text: str, *, after: int = 0, timeout: float = 5, ignore_case: bool = False) -> None:
        def found() -> bool:
            if len(self.output) <= after:
                return False
            terminal_text = self.text()
            return text.casefold() in terminal_text.casefold() if ignore_case else text in terminal_text

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if found():
                return
            if not self._read(min(0.1, max(0, deadline - time.monotonic()))) and self.process.poll() is not None:
                break
        assert found(), (text, self.process.poll(), self.keys, self.text()[-3200:])

    def exit(self) -> int:
        self.command("/exit")
        deadline = time.monotonic() + 5
        while self.process.poll() is None and time.monotonic() < deadline:
            self._read(0.05)
        assert self.process.poll() is not None, ("terminal did not exit", self.keys, self.text()[-3200:])
        return self.process.wait()


@contextmanager
def _chat(
    client: HostCLI, thread: str, scripted: Path | None = None, *, classic: bool = False, ui: str | None = None,
) -> Iterator[Terminal]:
    master, slave = pty.openpty()
    process = None
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", _ROWS, _COLUMNS, 0, 0))
        options = ("--scripted", str(scripted)) if scripted is not None else ("--background",)
        if ui is not None:
            options += ("--ui", ui)
        elif not classic:
            options += ("--ui", "panes")
        process = subprocess.Popen(
            [sys.executable, "-c", _TERMINAL, *client.args("chat", "--thread", thread, *options)],
            stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
            env={**client.env, "TERM": "xterm-256color"},
        )
        os.close(slave)
        slave = -1
        # The child has a controlling terminal and ordinary foreground job control.
        assert os.isatty(master)
        terminal = Terminal(process, master)
        terminal.expect("Praxis", ignore_case=True)
        yield terminal
    finally:
        if process is not None and process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        if slave >= 0:
            os.close(slave)
        os.close(master)


@pytest.mark.parametrize("ui", [None, "fullscreen"])
def test_default_terminal_keeps_debug_events_out_of_the_conversation(tmp_path: Path, ui: str | None) -> None:
    client = HostCLI(tmp_path)
    (client.workspace / "note.txt").write_text("local fixture", encoding="utf-8")
    script = _script(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {"type": "tool_call", "call_id": "compact-read", "name": "read", "input": {"path": "note.txt"}},
                ],
            },
            {"content": "**A readable answer.**"},
        ],
    )
    with _chat(client, "classic-display", script, classic=True, ui=ui) as terminal:
        terminal.expect(f"✳ Praxis · {client.workspace.name}")
        terminal.expect("A readable answer.", after=terminal.command("Read the note."))
        terminal.expect("read · 已完成")
        assert "tool_result read call=compact-read" not in terminal.text()
        assert "**A readable answer.**" not in terminal.text()
        terminal.expect("tool_result read call=compact-read", after=terminal.send(b"\x0f"))
        assert terminal.exit() == 0


def _script(tmp_path: Path, entries: Sequence[dict[str, object]], *, name: str = "script.json") -> Path:
    script = tmp_path / name
    script.write_text(json.dumps(entries), encoding="utf-8")
    return script


def test_capability_panel_selects_skill_without_discarding_composer_input(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    skill = client.workspace / ".agents" / "skills" / "shape" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: shape\ndescription: Format the output\n---\n\nUse the TUI acceptance marker.\n")
    script = _script(tmp_path, [{"content": "finished from the chat panel"}])
    with _chat(client, "capability-panel", script, classic=True) as terminal:
        terminal.send(b"format this preserved draft")
        terminal.expect("format this preserved draft")
        terminal.expect("还没有配置 MCP 服务", after=terminal.send(_F10))
        terminal.expect("shape", after=terminal.send(b"\x1b[C"))
        terminal.expect("Format the output", after=terminal.send(b"\r"))
        terminal.expect("本轮 Skill", after=terminal.send(b"u"))
        assert "format this preserved draft" in terminal.text()
        terminal.expect("finished from the chat panel", after=terminal.send(b"\r"))
        terminal.expect("shape", after=terminal.command("/skill"))
        terminal.expect("未安装", after=terminal.send(b"\x1b[C"))
        terminal.send(_F10)
        assert terminal.exit() == 0

    session = open_session_controls(client.workspace, thread_id="capability-panel", db_path=client.db)
    try:
        messages = [item for item in session.items() if item.kind == ItemKind.USER_MESSAGE]
        assert [item.payload["text"] for item in messages] == ["format this preserved draft"]
        receipts = [
            item
            for item in session.items()
            if item.kind == ItemKind.TOOL_RESULT and item.payload.get("name") == "invoke_skill"
        ]
        assert len(receipts) == 1 and receipts[0].payload["status"] == "ok"
    finally:
        session.close()


@pytest.mark.parametrize("selection", ["keyboard", "mouse"])
def test_classic_chat_reviews_and_approves_the_persisted_request(tmp_path: Path, selection: str) -> None:
    client = HostCLI(tmp_path)
    thread = "classic-approval"
    output = client.workspace / "reviewed.txt"
    script = _script(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "call_id": "reviewed-write",
                        "name": "write",
                        "input": {"path": output.name, "content": "verified"},
                    },
                ],
            },
            {"content": "**Approved write finished.**"},
        ],
    )
    client.db.parent.mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    (client.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    with (
        _chat(client, thread, script, classic=True) as terminal,
        closing(open_session_controls(client.workspace, thread_id=thread, read_only=True)) as observer,
    ):
        terminal.expect("操作审批", after=terminal.send(b"Write the reviewed file.\nSecond line.\r"))
        terminal.expect(f"目标 {output.name}")
        pending = _wait_for(lambda: _turn_with_status(observer, "paused"))
        (request,) = observer.result(pending.turn_id).pending_approvals
        assert not output.exists()
        terminal.expect("paused · approval_required")
        if selection == "keyboard":
            terminal.expect("Focus: Approval buttons · 拒绝 (n)", after=terminal.send(b"\t\t"))
            confirm = b"\x1b[D\r"
        else:
            label = "允许 (y)"
            row, line = next((index, line) for index, line in enumerate(terminal.text().splitlines(), 1)
                             if label in line)
            column = wcswidth(line[:line.index(label)]) + 1
            press = f"\x1b[<0;{column};{row}M".encode()
            release = f"\x1b[<0;{column};{row}m".encode()
            terminal.send(press + b"\x1b[<0;1;1m" + release)
            terminal.expect("Focus: Editor", after=terminal.send(_F6))
            confirm = press + release
        assert not output.exists()
        assert not any(item.kind == ItemKind.APPROVAL_DECISION for item in observer.items())
        terminal.expect("Approved write finished.", after=terminal.send(confirm))
        assert "**Approved write finished.**" not in terminal.text()
        assert output.read_text(encoding="utf-8") == "verified"
        (decision,) = [item for item in observer.items() if item.kind == ItemKind.APPROVAL_DECISION]
        assert decision.turn_id == pending.turn_id
        assert decision.payload["request_seq"] == request.request_seq
        assert decision.payload["decision"] == "allow"
        (user_message,) = [item for item in observer.items() if item.kind == ItemKind.USER_MESSAGE]
        assert user_message.payload["text"] == "Write the reviewed file.\nSecond line."
        terminal.expect("▾", after=terminal.send(b"\x0f"))
        assert terminal.exit() == 0


def test_classic_shows_live_usage_and_changes_the_actual_approval_mode(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    thread = "classic-approval-mode"
    script = _script(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "call_id": "manual",
                        "name": "write",
                        "input": {"path": "manual.txt", "content": "manual"},
                    },
                ],
            },
            {"content": "Manual turn done."},
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "call_id": "automatic",
                        "name": "write",
                        "input": {"path": "auto.txt", "content": "auto"},
                    },
                ],
            },
            {
                "content": "Automatic turn done.",
                "usage": {"input_tokens": 200, "cached_input_tokens": 150, "output_tokens": 12},
            },
        ],
    )
    client.db.parent.mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="allow"),))
    (client.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    with (
        _chat(client, thread, script, classic=True) as terminal,
        closing(open_session_controls(client.workspace, thread_id=thread, read_only=True)) as observer,
    ):
        terminal.expect("选择审批模式", after=terminal.send(_F4))
        terminal.expect("审批 · 人工审批", after=terminal.send(b"\x1b[A\r"))
        terminal.expect("Approval mode ask. Use /resume")
        terminal.expect("操作审批", after=terminal.command("Write manual.txt."))
        assert not (client.workspace / "manual.txt").exists()
        terminal.expect("Manual turn done.", after=terminal.send(b"\t\r"))
        assert (client.workspace / "manual.txt").read_text() == "manual"
        terminal.expect("选择审批模式", after=terminal.command("/permissions"))
        terminal.expect("审批 · 自动审批", after=terminal.send(b"\x1b[B\r"))
        terminal.expect("Approval mode on-request. Use /resume")
        terminal.expect("Automatic turn done.", after=terminal.command("Write auto.txt."))
        terminal.expect("缓存命中 150 / 200")
        assert (client.workspace / "auto.txt").read_text() == "auto"
        (request,) = [item for item in observer.items() if item.kind == ItemKind.APPROVAL_REQUEST]
        assert request.payload["approval_mode"] == "ask"
        assert terminal.exit() == 0


def _previous_turn(session: Session, turn_id: str, text: str, *, completed: bool) -> None:
    create_turn(
        session.store, turn_id=turn_id, thread_id=session.thread_id,
        binding={ROOT_WORKSPACE_KEY: str(session.workspace)},
    )
    events = [ItemEntry(ItemKind.USER_MESSAGE, {"text": text})]
    if completed:
        events.append(ItemEntry(ItemKind.MODEL_RESPONSE, {"content": "Stored answer.", "tool_calls": ()}))
    session.store.append_items(session.thread_id, turn_id, events)
    state = TurnStatus.COMPLETED if completed else TurnStatus.INTERRUPTED
    transition(session.store, EventBus(), turn_id, state, reason="fixture")


def test_busy_resume_does_not_end_interactive_chat(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    thread, interrupted = "tty-busy", "interrupted-job"
    script = _script(tmp_path, [{"content": "Editor stayed usable."}])
    owner = open_session(client.workspace, ScriptedAdapter([]), thread_id=thread)
    try:
        _previous_turn(owner, interrupted, "Original interrupted request.", completed=False)
        with _chat(client, thread, script) as terminal:
            with owner.claim_execution(interrupted):
                cursor = terminal.command(f"/resume {interrupted} --confirm")
                terminal.expect("busy:", after=cursor)
            assert owner.status(interrupted).status == TurnStatus.INTERRUPTED
            cursor = terminal.command("Continue with a fresh question.")
            terminal.expect("Editor stayed usable.", after=cursor)
            completed = _wait_for(lambda: _turn_with_status(owner, "completed"))
            exit_code = terminal.exit()
            assert exit_code == 0
            print(json.dumps({
                "keys": terminal.keys, "interrupted": interrupted, "completed": completed.turn_id,
                "exit_code": exit_code,
            }))
    finally:
        owner.close()


@pytest.mark.parametrize("classic", [False, True])
def test_only_focused_approval_buttons_commit_the_original_request(tmp_path: Path, classic: bool) -> None:
    client = HostCLI(tmp_path)
    thread = "tty-approval"
    output = client.workspace / "approved.txt"
    content = "approved only through the buttons. " * 28
    step = "Wait for the exact write approval."
    script = _script(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "call_id": "show-plan",
                        "name": "update_plan",
                        "input": {"plan": [{"step": step, "status": "in_progress"}]},
                    },
                    {
                        "type": "tool_call",
                        "call_id": "write-file",
                        "name": "write",
                        "input": {"path": output.name, "content": content},
                    },
                ],
            },
            {"content": "Approved write finished."},
        ],
    )
    client.db.parent.mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    (client.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    with (
        _chat(client, thread, script, classic=classic) as terminal,
        closing(open_session_controls(client.workspace, thread_id=thread, read_only=True)) as observer,
    ):
        cursor = terminal.command("Write the requested file.")
        terminal.expect("Approval", after=cursor)
        terminal.expect("Approval details", after=cursor)
        terminal.expect("Tab/方向键选择" if classic else "Tab: choose", after=cursor)
        pending = _wait_for(lambda: _turn_with_status(observer, "paused"))
        (approval,) = observer.result(pending.turn_id).pending_approvals
        approval_cursor = observer.items()[-1].seq

        def assert_unapproved() -> None:
            assert not output.exists()
            assert observer.status(pending.turn_id).status == TurnStatus.PAUSED
            assert not any(item.kind == ItemKind.APPROVAL_DECISION for item in observer.items())

        terminal.send(_PAGE_DOWN + b"yns" + _PAGE_UP)
        for focus, key in (("History", _F2), ("Plan", _F3), ("Editor", _F6), ("Approval details", _F4)):
            redraw = terminal.send(key)
            terminal.expect(f"Focus: {focus}", after=redraw)
            if focus == "Plan":
                terminal.expect(step, after=redraw)
            assert_unapproved()
            if focus != "Approval details":
                terminal.send(b"yns")
            if focus == "Editor":
                terminal.send(_CTRL_U)
        terminal.expect("Focus: Approval buttons", after=terminal.send(_F5))
        assert_unapproved()
        terminal.expect("Focus: Approval details", after=terminal.send(_F4))
        terminal.expect("Focus: Approval buttons", after=terminal.send(b"\t"))
        assert_unapproved()
        terminal.expect("Approved write finished.", after=terminal.send(b"\r"))
        assert output.read_text(encoding="utf-8") == content
        decisions = [item for item in observer.items(after_seq=approval_cursor)
                     if item.kind == ItemKind.APPROVAL_DECISION]
        (decision,) = decisions
        assert decision.turn_id == pending.turn_id
        assert decision.payload["decision"] == "allow"
        assert decision.payload["request_seq"] == approval.request_seq
        (consumed,) = [item for item in observer.items(after_seq=approval_cursor)
                       if item.kind == ItemKind.APPROVAL_CONSUMED]
        assert consumed.payload["request_seq"] == approval.request_seq
        exit_code = terminal.exit()
        assert exit_code == 0
        print(json.dumps({
            "keys": terminal.keys, "turn": pending.turn_id, "cursor": approval_cursor,
            "approval_request_seq": approval.request_seq, "decision_seq": decision.seq,
            "consumed_seq": consumed.seq, "exit_code": exit_code,
        }))


@pytest.mark.parametrize("classic", [False, True])
def test_tab_can_deny_the_same_approval_after_reopening_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classic: bool,
) -> None:
    monkeypatch.setitem(globals(), "_ROWS", 24)
    monkeypatch.setitem(globals(), "_COLUMNS", 80)
    client = HostCLI(tmp_path)
    thread = "approval-after-reopen"
    output = client.workspace / "denied.txt"
    script = _script(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "call_id": "write-file",
                        "name": "write",
                        "input": {"path": output.name, "content": "unwritten"},
                    },
                ],
            },
        ],
    )
    continuation = _script(
        tmp_path, [{"content": "Completed after the operator decision."}], name="after-reopen.json",
    )
    client.db.parent.mkdir()
    policy = PermissionPolicy(tools=(ToolRule(pattern="write", decision="ask"),))
    (client.db.parent / "permissions.json").write_text(policy.model_dump_json(), encoding="utf-8")
    with closing(open_session_controls(client.workspace, thread_id=thread)) as observer:
        with _chat(client, thread, script, classic=classic) as terminal:
            terminal.expect("Approval details", after=terminal.command("Request a write."))
            pending = _wait_for(lambda: _turn_with_status(observer, "paused"))
            (request,) = observer.result(pending.turn_id).pending_approvals
            terminal.expect("Focus: Editor", after=terminal.send(_F6))
            assert terminal.exit() == 0

        with _chat(client, thread, continuation, classic=classic) as terminal:
            terminal.expect("Approval details")
            terminal.expect("Focus: Approval buttons · " + ("允许" if classic else "Allow"), after=terminal.send(b"\t"))
            terminal.expect("Focus: Approval buttons · " + ("拒绝" if classic else "Deny"), after=terminal.send(b"\t"))
            terminal.expect("Completed after the operator decision.", after=terminal.send(b"\r"))
            assert not output.exists()
            (decision,) = [item for item in observer.items() if item.kind == ItemKind.APPROVAL_DECISION]
            assert decision.turn_id == pending.turn_id
            assert decision.payload["request_seq"] == request.request_seq
            assert decision.payload["decision"] == "deny"
            assert terminal.exit() == 0


def _pending_watch(root: Path, thread: str) -> CIRequest:
    request = CIRequest(
        source_id="github", destination="github:team/sample:9", principal="8",
        head_sha="a" * 40, checks=("7:unit",),
    )
    channels = open_channels(root)
    try:
        # A read-only source without outbound credentials cannot start provider polling.
        channels.register(ChannelRegistration.model_validate({
            "source": {
                "source_id": "github", "kind": "github", "repository": "team/sample",
                "webhook_secret_env": "PRAXIS_PTY_TEST_SECRET",
            },
            "routes": [{
                "destination": request.destination, "thread_id": thread,
                "grants": [{"principal": request.principal, "operations": ["status"]}],
            }],
            "ceiling": {},
        }))
        channels.ci.watch(request)
        assert channels.ci.checks(request).status == "pending"
    finally:
        channels.close()
    return request


@contextmanager
def _background_with_stop_barrier(client: HostCLI, tmp_path: Path, thread: str) -> Iterator[tuple[Session, Path]]:
    temp = tmp_path / "trusted-hooks"
    temp.mkdir(mode=0o700)
    script = temp / "hold.py"
    script.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "json.load(sys.stdin)\n"
        "Path('started').touch()\n"
        "while not Path('release').exists():\n"
        "    time.sleep(0.02)\n"
        "print(json.dumps({'block': False}))\n",
        encoding="utf-8",
    )
    config = temp / "hooks.json"
    config.write_text(json.dumps([{
        "event": "Stop", "name": "hold_for_pty", "argv": [sys.executable, str(script)], "timeout_seconds": 30,
    }]), encoding="utf-8")
    config.chmod(0o600)
    host_script = _script(tmp_path, [{"content": "Background job finished."}], name="host-script.json")
    normal_env = client.env
    try:
        client.env = {**normal_env, "PRAXIS_HOOKS_CONFIG": str(config)}
        launch = json.loads(client.run("host", "start", "--scripted", str(host_script)))
    finally:
        client.env = normal_env
    assert launch["outcome"] == "ready", launch
    release = temp / "release"
    try:
        with closing(open_session_controls(client.workspace, thread_id=thread, read_only=True)) as observer:
            yield observer, release
    finally:
        release.touch()
        try:
            stopped = json.loads(client.run("host", "stop"))
            assert stopped["state"] == "stopped" and stopped["exit_code"] == 0, stopped
        finally:
            status = json.loads(client.run("host", "status"))
            if status["state"] in ("running", "stopping"):
                with suppress(ProcessLookupError):
                    os.killpg(status["pid"], signal.SIGKILL)


def _wait_for_stop(observer: Session, release: Path) -> str:
    _wait_for(lambda: True if release.with_name("started").exists() else None)
    return _wait_for(lambda: _turn_with_status(observer, "running")).turn_id


def test_ctrl_c_stops_check_observation_while_a_detached_turn_keeps_running(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    thread = "tty-checks"
    script = _script(tmp_path, [{"content": "I can still accept input."}])
    request = _pending_watch(client.workspace, thread)
    checks = tmp_path / "checks.json"
    checks.write_text(request.model_dump_json(), encoding="utf-8")
    host_thread = "independent-background"
    with _background_with_stop_barrier(client, tmp_path, host_thread) as (background, release):
        client.run("run", "Run an independent background job.", "--background", "--thread", host_thread)
        turn_id = _wait_for_stop(background, release)
        with _chat(client, thread, script) as terminal:
            cursor = terminal.command(f"/checks '{checks}' --wait --timeout 25")
            terminal.expect("Waiting for CI checks", after=cursor)
            terminal.expect("cancelled", after=terminal.send(_CTRL_C))
            assert background.status(turn_id).status == TurnStatus.RUNNING
            assert not any(item.kind == ItemKind.CANCEL_REQUEST for item in background.items())
            cursor = terminal.command("Answer this after my check observer stops.")
            terminal.expect("I can still accept input.", after=cursor)
            exit_code = terminal.exit()
            assert exit_code == 0
            assert background.status(turn_id).status == TurnStatus.RUNNING
            release.touch()
            completed = _wait_for(lambda: _turn_with_status(background, "completed"))
            assert completed.turn_id == turn_id
            assert background.result(turn_id).output == "Background job finished."
            print(json.dumps({
                "keys": terminal.keys, "background_turn": turn_id, "after_exit": completed.status,
                "exit_code": exit_code,
            }))


def test_background_chat_detaches_without_cancelling_its_own_host_job(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    thread = "tty-background"
    prompt = "Submit this prompt to the detached host."
    with _background_with_stop_barrier(client, tmp_path, thread) as (control, release):
        jobs = HostJobs(control)
        with _chat(client, thread) as terminal:
            terminal.expect("Watching host job", after=terminal.command(prompt))
            turn_id = _wait_for_stop(control, release)
            (accepted,) = jobs.list("accepted")
            assert accepted.turn_id == turn_id
            terminal.expect("Stopped watching host job", after=terminal.send(_CTRL_C))
            exit_code = terminal.exit()
            assert exit_code == 0
            assert control.status(turn_id).status == TurnStatus.RUNNING
            assert jobs.get(accepted.request_key) == accepted
            assert not any(item.kind == ItemKind.CANCEL_REQUEST for item in control.items())
            release.touch()

            def finished() -> HostJob | None:
                current = jobs.get(accepted.request_key)
                return current if current is not None and current.state == "finished" else None

            job = _wait_for(finished)
            result = control.result(turn_id)
            assert job.turn_id == turn_id and result.status is TurnStatus.COMPLETED
            assert result.output == "Background job finished."
            (input_event,) = [item for item in control.items() if item.kind == ItemKind.USER_MESSAGE]
            assert input_event.turn_id == turn_id and input_event.payload["text"] == prompt
            print(json.dumps({
                "keys": terminal.keys, "host_job": job.job_id, "background_turn": turn_id,
                "after_exit": result.status, "exit_code": exit_code,
            }))


def test_late_terminal_fact_restores_the_old_turn_after_history_rolls_over(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    thread, original = "tty-history", "old-interrupted-turn"
    opening = "The original request must keep its own reply."
    answer = "The old interrupted turn settled after the new history."
    script = _script(tmp_path, [])
    resolving = open_session(
        client.workspace, ScriptedAdapter([ModelResponse(answer, (), Usage(1, 1), "stop")]), thread_id=thread,
    )
    try:
        _previous_turn(resolving, original, opening, completed=False)
        for index in range(105):
            _previous_turn(resolving, f"historical-{index}", f"Stored history entry {index}.", completed=True)

        with _chat(client, thread, script) as terminal:
            terminal.expect("Stored history entry 104.")
            cursor = resolving.items()[-1].seq
            redraw = terminal.mark()
            completed = asyncio.run(resolving.resume(original, confirm=True))
            assert completed.status == TurnStatus.COMPLETED and completed.turn_id == original
            terminal.expect(answer, after=redraw)
            terminal.expect(opening, after=redraw)
            statuses = [item.payload["to"] for item in resolving.items(after_seq=cursor)
                        if item.kind == ItemKind.TURN_STATUS and item.turn_id == original]
            assert statuses == ["running", "completed"]
            exit_code = terminal.exit()
            assert exit_code == 0
            print(json.dumps({
                "keys": terminal.keys, "old_turn": original, "cursor": cursor, "tail": statuses,
                "exit_code": exit_code,
            }))
    finally:
        resolving.close()


@pytest.mark.parametrize("classic", [False, True])
def test_interrupted_editor_attachment_resumes_and_clears_after_success(tmp_path: Path, classic: bool) -> None:
    client = HostCLI(tmp_path)
    thread = "tty-draft"
    prompt = "Use the attached release notes."
    source = tmp_path / "release notes.md"
    payload = b"# Release notes\nObserved count is seven.\n"
    source.write_bytes(payload)
    ref = AttachmentRef(sha256(payload).hexdigest(), source.name, "text/markdown", len(payload))
    failed_script = _script(tmp_path, [], name="fail.json")
    successful_script = _script(tmp_path, [{"content": "Release notes processed."}], name="success.json")

    with _chat(client, thread, failed_script, classic=classic) as terminal:
        terminal.expect(f"Attachments: {source.name}", after=terminal.command(f"/attach '{source}'"))
        terminal.expect("interrupted", after=terminal.command(prompt))
        with closing(open_session_controls(client.workspace, thread_id=thread, read_only=True)) as control:
            failed = _wait_for(lambda: _turn_with_status(control, "interrupted"))
            draft = control.draft()
            assert draft is not None and not draft.editable
            assert (draft.text, draft.attachments, draft.turn_id) == (prompt, (ref,), failed.turn_id)
            failed_revision = draft.revision
        first_exit = terminal.exit()
        assert first_exit == 0
        failed_keys = terminal.keys

    source.unlink()
    with _chat(client, thread, successful_script, classic=classic) as terminal:
        terminal.expect("Release notes processed.", after=terminal.command(f"/resume {failed.turn_id} --confirm"))
        with closing(open_session_controls(client.workspace, thread_id=thread, read_only=True)) as control:
            done = _wait_for(lambda: _turn_with_status(control, "completed"))
            assert done.turn_id == failed.turn_id
            assert control.draft() is None
            entries = control.items()
            inputs = [item for item in entries if item.kind == ItemKind.USER_MESSAGE]
            assert [item.turn_id for item in inputs] == [failed.turn_id]
            for item in inputs:
                assert item.payload["text"] == prompt
                assert item.payload["attachments"] == (ref.payload(),)
            assert inputs[0].payload["draft_revision"] == failed_revision
            artifacts = ArtifactStore(client.db.parent / "artifacts")
            assert artifacts.get(ref.digest) == payload
            assert ArtifactStore.referenced_by(entries) == {ref.digest}
        completed_exit = terminal.exit()
        assert completed_exit == 0
        print(json.dumps({
            "failed_turn": failed.turn_id, "completed_turn": done.turn_id,
            "input_seqs": [item.seq for item in inputs], "attachment_sha256": ref.digest,
            "first_keys": failed_keys, "retry_keys": terminal.keys, "exit_codes": [first_exit, completed_exit],
        }))


def test_interactive_mode_rechecks_approval_without_changing_declaration(tmp_path: Path) -> None:
    client = HostCLI(tmp_path)
    thread = "tty-mode"
    output = client.workspace / "denied.txt"
    policy = PermissionPolicy(tools=(
        ToolRule(pattern="write", decision="ask"), ToolRule(pattern="read", decision="allow"),
    ))
    client.db.parent.mkdir()
    permissions = client.db.parent / "permissions.json"
    declaration = policy.model_dump_json().encode("utf-8")
    permissions.write_bytes(declaration)
    script = _script(
        tmp_path,
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "call_id": "pending-write",
                        "name": "write",
                        "input": {"path": output.name, "content": "no"},
                    },
                ],
            },
            {"content": "Handled with the selected mode."},
        ],
    )

    with _chat(client, thread, script) as terminal:
        terminal.expect("Approval mode on-request.", after=terminal.command("/mode"))
        terminal.expect("Approval details", after=terminal.command("Request the write."))
        with closing(open_session_controls(client.workspace, thread_id=thread)) as control:
            paused = _wait_for(lambda: _turn_with_status(control, "paused"))
            (request,) = control.result(paused.turn_id).pending_approvals
            decision_seq = control.record_approval(paused.turn_id, request.request_seq, "allow")
            terminal.expect("Focus: Editor", after=terminal.send(_F6))
            terminal.expect("Approval mode never.", after=terminal.command("/mode never"))
            terminal.expect("unknown permission mode", after=terminal.command("/mode turbo"))
            terminal.expect("Approval mode never.", after=terminal.command("/mode"))
            terminal.expect("Handled with the selected mode.", after=terminal.command(f"/resume {paused.turn_id}"))
            completed = _wait_for(lambda: _turn_with_status(control, "completed"))
            assert completed.turn_id == paused.turn_id and not output.exists()
            (consumed,) = [item for item in control.items(after_seq=decision_seq)
                           if item.kind == ItemKind.APPROVAL_CONSUMED]
            assert consumed.payload["request_seq"] == request.request_seq
            assert consumed.payload["outcome"] == "stale_revision"
            (decision,) = [item for item in control.items() if item.kind == ItemKind.APPROVAL_DECISION]
            assert decision.seq == decision_seq and decision.payload["input_hash"] == request.args_digest
            assert control.permissions.policy == policy
        terminal.expect("Approval mode bypass.", after=terminal.command("/mode bypass"))
        terminal.expect("Approval mode on-request.", after=terminal.command("/mode on-request"))
        assert permissions.read_bytes() == declaration
        exit_code = terminal.exit()
        assert exit_code == 0
        print(json.dumps({
            "keys": terminal.keys, "turn": paused.turn_id, "approval_request_seq": request.request_seq,
            "decision_seq": decision_seq, "settlement": consumed.payload["outcome"], "exit_code": exit_code,
        }))
