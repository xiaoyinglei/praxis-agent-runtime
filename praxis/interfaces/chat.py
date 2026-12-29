"""Shared command and operation dispatch for both chat interfaces."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shlex
import stat
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Never
from uuid import uuid4

from praxis.interfaces import mcp_configuration
from praxis.interfaces.capabilities import Capabilities, Category
from praxis.interfaces.sdk import (
    MAX_ATTACHMENT_BYTES,
    PERMISSION_MODES,
    AttachmentRef,
    CancellationToken,
    ChatDraft,
    CIRequest,
    ConversationBusy,
    HostJob,
    HostJobs,
    McpBundle,
    PermissionPolicy,
    PublicationRequest,
    Session,
    TurnResult,
    open_channels,
    read_channel_configuration,
)

type Verdict = Literal["allow", "deny"]
type Reconcile = Mapping[str, Literal["ok", "failed"]]
type ChatOutput = TurnResult | str | None


class ExitChat(Exception):  # noqa: N818 — successful exit control
    """Close the current interactive client."""


@dataclass(slots=True)
class ActiveOperation:
    label: str = "Working"
    observer: CancellationToken | None = None
    cancel_before_dispatch: bool = False


class Chat:
    def __init__(
        self, session: Session, *, background: bool = False, db_path: Path | None = None,
        open_resume: Callable[[str], Session] | None = None,
        mcp_bundle: McpBundle | None = None, policy: PermissionPolicy | None = None,
    ) -> None:
        self.session = session
        self.jobs = HostJobs(session) if background else None
        self.db_path = db_path
        self.active: ActiveOperation | None = None
        self.executor = session
        self._open_resume = open_resume
        self._staged_attachments = False
        self.capabilities = Capabilities(session, background=background, bundle=mcp_bundle, policy=policy)

    @asynccontextmanager
    async def _executor_for(self, turn_id: str) -> AsyncIterator[Session]:
        if not self.session.resume_requires_reassembly(turn_id):
            yield self.session
            return
        if self._open_resume is None:
            raise ValueError(f"Open this Turn with resume_turn_id={turn_id!r} to restore its runtime.")
        opening = asyncio.create_task(asyncio.to_thread(self._open_resume, turn_id))
        try:
            session = await asyncio.shield(opening)
        except asyncio.CancelledError:
            session = await opening
            await session.aclose()
            raise
        self.executor = session
        try:
            if self.active is not None and self.active.cancel_before_dispatch:
                raise KeyboardInterrupt
            yield session
        finally:
            self.executor = self.session
            await session.aclose()

    async def perform(self, run: Callable[[], Awaitable[ChatOutput]]) -> ChatOutput:
        if self.active is not None:
            return "busy: another chat operation is active"
        self.active = ActiveOperation()
        try:
            return await run()
        except ExitChat:
            raise
        except ConversationBusy as exc:
            return f"busy: {exc}"
        except KeyboardInterrupt:
            return "cancelled"
        except Exception as exc:  # noqa: BLE001 — the chat survives errors from its actions
            return f"error: {type(exc).__name__}: {exc}"
        finally:
            self.active = None

    async def dispatch(self, text: str) -> ChatOutput:
        async def run() -> ChatOutput:
            if not text.startswith("/"):
                return await self.submit(text)
            parts = shlex.split(text[1:])
            name = parts[0].lower() if parts else ""
            command = REGISTRY.get(name)
            if command is None:
                return f"unknown command: /{name} (try /help)"
            return await command.run(self, parts[1:])

        return await self.perform(run)

    def interrupt(self) -> bool:
        """Cancel this client's observer or explicitly request cancellation of its local Turn."""
        active = self.active
        if active is None:
            return False
        if active.observer is not None:
            active.observer.cancel()
        elif self.executor.active_turn_id is not None:
            self.executor.request_cancel(self.executor.active_turn_id)
        else:
            active.cancel_before_dispatch = True
        return True

    def observe(self, label: str) -> CancellationToken:
        assert self.active is not None
        self.active.label = label
        if self.active.observer is None:
            self.active.observer = CancellationToken()
        return self.active.observer

    async def _watch_job(self, job: HostJob) -> ChatOutput:
        assert self.jobs is not None
        token = self.observe(f"Watching host job {job.job_id}")
        while not token.cancelled:
            current = await asyncio.to_thread(self.jobs.get, job.request_key)
            if current is None:
                raise ValueError("host job disappeared")
            if current.state == "rejected":
                raise ValueError(current.rejection or "host job rejected")
            if current.state == "finished" and current.turn_id is not None:
                return await asyncio.to_thread(self.session.result, current.turn_id)
            try:
                await asyncio.wait_for(token.wait(), timeout=0.15)
            except TimeoutError:
                pass
        return f"Stopped watching host job {job.job_id}."

    async def submit(self, text: str) -> ChatOutput:
        if self._staged_attachments:
            draft = await asyncio.to_thread(self.session.draft)
            if draft is not None and draft.editable:
                return await self._submit_editor(text, draft.attachments, draft.revision,
                                                 skill=draft.skill, share_browser=draft.share_browser)
        if self.jobs is None:
            return await self.session.submit(text)
        self.observe("Queueing a host Turn")
        job = await asyncio.to_thread(self.jobs.enqueue_start, uuid4().hex, text)
        return await self._watch_job(job)

    async def _submit_editor(
        self, text: str, attachments: Sequence[AttachmentRef], expected_revision: int | None, *,
        skill: str | None = None, share_browser: bool = False,
    ) -> ChatOutput:
        if self.jobs is not None:
            self.observe("Queueing a host Turn")
        draft = await asyncio.to_thread(
            self.session.save_draft, text, attachments, expected_revision=expected_revision,
            skill=skill, share_browser=share_browser,
        )
        if self.jobs is None:
            if self.active is not None and self.active.cancel_before_dispatch:
                return "cancelled"
            return await self.session.submit_draft(draft.revision)
        job = await asyncio.to_thread(self.jobs.enqueue_draft, draft.revision)
        return await self._watch_job(job)

    async def submit_editor(
        self, text: str, attachments: Sequence[AttachmentRef], expected_revision: int | None, *,
        skill: str | None = None, share_browser: bool = False,
    ) -> ChatOutput:
        return await self.perform(lambda: self._submit_editor(
            text, attachments, expected_revision, skill=skill, share_browser=share_browser,
        ))

    def attach(self, path: Path) -> ChatDraft:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError("attachment must be a regular file")
            data = source.read(MAX_ATTACHMENT_BYTES + 1)
        ref = self.session.add_attachment(path.name, data)
        draft = self.session.draft()
        text, attachments, revision = (
            (draft.text, draft.attachments, draft.revision) if draft is not None and draft.editable
            else ("", (), None)
        )
        return self.session.save_draft(
            text, (*attachments, ref), expected_revision=revision,
            skill=draft.skill if draft is not None and draft.editable else None,
            share_browser=draft.share_browser if draft is not None and draft.editable else False,
        )

    async def resume(
        self, turn_id: str, *, confirm: bool = False, reconcile: Reconcile | None = None,
        resolutions: Mapping[str, str] | None = None,
        extend: Mapping[str, int] | None = None,
    ) -> ChatOutput:
        ready = None
        if not confirm and not reconcile and not resolutions and not extend:
            ready = next((
                decision for decision in self.session.ready_approvals()
                if decision.turn_id == turn_id
            ), None)
        if self.jobs is not None:
            self.observe("Queueing a host resume")
            if ready is not None:
                job = await asyncio.to_thread(
                    self.jobs.enqueue_approval, turn_id, ready.pause_seq, ready.request_seq,
                )
                return await self._watch_job(job)
            status_seq = self.session.status_seq(turn_id)
            if status_seq is None:
                raise ValueError(f"Turn {turn_id} has no resumable status")
            job = await asyncio.to_thread(
                self.jobs.enqueue_resume, uuid4().hex, turn_id, status_seq=status_seq, confirm=confirm,
                reconcile=reconcile, extend=extend, resolutions=resolutions,
            )
            return await self._watch_job(job)
        async with self._executor_for(turn_id) as session:
            if ready is None:
                return await session.resume(
                    turn_id, confirm=confirm, reconcile=reconcile, resolutions=resolutions, extend=extend,
                )
            with session.claim_execution(turn_id) as ownership:
                return await session.resume_owned(
                    turn_id, ownership, approval_request_seq=ready.request_seq, approval_pause_seq=ready.pause_seq,
                )

    async def respond_to_approval(self, turn_id: str, request_seq: int, verdict: Verdict) -> ChatOutput:
        async def run() -> ChatOutput:
            if self.jobs is not None:
                self.observe("Recording host approval")
                pause = self.session.status_seq(turn_id)
                if pause is None:
                    raise ValueError(f"Turn {turn_id} has no resumable status")
                self.session.record_approval(turn_id, request_seq, verdict)
                job = await asyncio.to_thread(self.jobs.enqueue_approval, turn_id, pause, request_seq)
                return await self._watch_job(job)
            async with self._executor_for(turn_id) as session:
                with session.claim_execution(turn_id) as ownership:
                    result = session.result(turn_id)
                    request = next((item for item in result.pending_approvals if item.request_seq == request_seq), None)
                    if request is None:
                        raise ValueError(f"stale approval request {request_seq}")
                    return await session.resume_owned(turn_id, ownership, approval={request.call_id: verdict})

        return await self.perform(run)


@dataclass(frozen=True, slots=True)
class Command:
    name: str
    help: str
    run: Callable[[Chat, Sequence[str]], Awaitable[ChatOutput]]


class _Arguments(argparse.ArgumentParser):
    def __init__(self, prog: str) -> None:
        super().__init__(prog=prog, add_help=False, allow_abbrev=False, exit_on_error=False)

    def error(self, message: str) -> Never:
        raise ValueError(f"{self.prog} {message}")


def _require_empty(name: str, args: Sequence[str]) -> None:
    if args:
        raise ValueError(f"/{name} takes no arguments")


async def _help(_ctx: Chat, args: Sequence[str]) -> str:
    _require_empty("help", args)
    return "slash commands:\n" + "\n".join(f"  /{command.name:<12} {command.help}" for command in REGISTRY.values())


async def _status(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    if len(args) > 1:
        raise ValueError("/status takes at most one Turn ID")
    if args:
        if ctx.session.status(args[0]).thread_id != ctx.session.thread_id:
            raise ValueError("Turn is in a different thread")
        return await asyncio.to_thread(ctx.session.result, args[0])
    turns = await asyncio.to_thread(ctx.session.recent_turns, limit=100)
    return "\n".join(f"  {turn.turn_id}  {turn.status}" for turn in turns) or "no turns yet"


async def _exit(_ctx: Chat, args: Sequence[str]) -> None:
    _require_empty("exit", args)
    raise ExitChat


def resolution_instructions(result: TurnResult, *, command: str) -> list[str]:
    """A call ID can occur in multiple declaration windows. Offer the exact receipt token."""
    lines = []
    for item in result.pending_resolutions:
        label = f"{item.tool_name} {item.call_id} window={item.window_seq} {item.state}"
        if item.path:
            label += f" {item.path}"
        lines.append(label)
        if not item.actions:
            lines.append("  inspect the original workspace, no safe automatic action")
        for action in item.actions:
            lines.append(f"  {command} {result.turn_id} --resolve {item.resolution_id}={action}")
    return lines


def parse_resolutions(specs: Sequence[str]) -> dict[str, str]:
    resolutions = {}
    for spec in specs:
        token, _, action = spec.partition("=")
        if not token or not action or token in resolutions:
            raise ValueError("--resolve expects each pending ID once as ID=ACTION")
        resolutions[token] = action
    return resolutions


async def _resume(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    parser = _Arguments("/resume")
    parser.add_argument("turn")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--resolve", action="append", default=[], metavar="ID=ACTION")
    parser.add_argument("--reconcile", action="append", default=[], metavar="ID=ok|failed")
    dimensions = ("tokens", "cost_micros", "steps", "web_requests", "browser_requests")
    for dimension in dimensions:
        parser.add_argument(f"--extend-{dimension.replace('_', '-')}", type=int)
    parsed = parser.parse_args(args)
    reconcile: dict[str, Literal["ok", "failed"]] = {}
    for entry in parsed.reconcile:
        call, _, outcome = entry.partition("=")
        if not call or outcome not in ("ok", "failed") or call in reconcile:
            raise ValueError("--reconcile expects each invocation once as ID=ok or ID=failed")
        reconcile[call] = outcome
    extend = {
        dimension: amount for dimension in dimensions
        if (amount := getattr(parsed, f"extend_{dimension}")) is not None
    }
    return await ctx.resume(
        parsed.turn, confirm=parsed.confirm, reconcile=reconcile or None, extend=extend or None,
        resolutions=parse_resolutions(parsed.resolve) or None,
    )


async def _cancel(ctx: Chat, args: Sequence[str]) -> str:
    if len(args) != 1:
        raise ValueError("/cancel requires one Turn ID")
    return f"Cancellation {ctx.session.request_cancel(args[0])} for Turn {args[0]}."


async def _checks(ctx: Chat, args: Sequence[str]) -> str:
    parser = _Arguments("/checks")
    parser.add_argument("config", type=Path)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0)
    parsed = parser.parse_args(args)
    if not math.isfinite(parsed.timeout) or not 0 < parsed.timeout <= 600:
        raise ValueError("check timeout must be between 0 and 600 seconds")
    token = ctx.observe("Waiting for CI checks") if parsed.wait else None
    request = CIRequest.model_validate_json(await asyncio.to_thread(read_channel_configuration, parsed.config))
    channels = await asyncio.to_thread(open_channels, ctx.session.workspace, db_path=ctx.db_path)
    try:
        if token is not None:
            observation = await channels.ci.wait_checks(
                request, deadline=time.monotonic() + parsed.timeout, cancellation=token,
            )
        else:
            observation = await asyncio.to_thread(channels.ci.checks, request)
        if observation.status == "cancelled":
            return "CI observation cancelled."
        return f"CI {observation.status}\n" + json.dumps(observation.public(), indent=2, sort_keys=True)
    finally:
        await asyncio.to_thread(channels.close)


async def _checkpoint(ctx: Chat, args: Sequence[str]) -> str:
    if not args:
        items = await asyncio.to_thread(ctx.session.checkpoints)
        return "\n".join(f"{item.checkpoint_id}  {item.trigger}" for item in items) or "no checkpoints"
    if len(args) != 1:
        raise ValueError("/checkpoint takes at most one checkpoint ID")
    preview = await ctx.session.checkpoint_preview(args[0])
    return f"Checkpoint preview {preview.preview_id}\n" + "\n".join(change.path for change in preview.changes)


async def _attach(ctx: Chat, args: Sequence[str]) -> str:
    if len(args) != 1:
        raise ValueError("/attach requires one UTF-8 text file path")
    draft = await asyncio.to_thread(ctx.attach, Path(args[0]))
    ctx._staged_attachments = True
    return "Attachments: " + ", ".join(ref.name for ref in draft.attachments)


async def _clear_draft(ctx: Chat, args: Sequence[str]) -> str:
    _require_empty("clear-draft", args)
    await asyncio.to_thread(ctx.session.save_draft, "")
    ctx._staged_attachments = False
    return "Draft cleared."


async def _mode(ctx: Chat, args: Sequence[str]) -> str:
    if len(args) > 1:
        raise ValueError(f"/mode takes one of {', '.join(PERMISSION_MODES)}")
    if args:
        selected = ctx.session.set_permission_mode(args[0])
        return f"Approval mode {selected}. Use /resume to recheck a waiting request."
    return f"Approval mode {ctx.session.permissions.mode}."


async def _commit(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    if len(args) != 3:
        raise ValueError("/commit requires BRANCH PREVIEW_ID MESSAGE")
    branch, preview_id, message = args
    return await ctx.session.commit(message=message, branch_name=branch, expected_preview_id=preview_id)


async def _commit_preview(ctx: Chat, args: Sequence[str]) -> str:
    if len(args) != 3:
        raise ValueError("/commit-preview requires SOURCE_TURN BRANCH MESSAGE")
    source_turn_id, branch, message = args
    preview = await ctx.session.commit_preview(source_turn_id=source_turn_id, branch_name=branch, message=message)
    return f"Commit preview {preview.preview_id}\n{preview.diff_excerpt}"


async def _rewind(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    if len(args) != 2:
        raise ValueError("/rewind requires CHECKPOINT_ID PREVIEW_ID")
    return await ctx.session.rewind(args[0], expected_preview_id=args[1])


async def _publication_preview(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    if len(args) != 3:
        raise ValueError("/publication-preview requires CONFIG BRANCH SHA")
    config, branch, sha = args
    request = PublicationRequest.model_validate_json(await asyncio.to_thread(read_channel_configuration, Path(config)))
    return await ctx.session.publication_preview(request, branch=branch, commit_sha=sha)


async def _open_pr(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    if len(args) != 1:
        raise ValueError("/open-pr requires one publication preview ID")
    return await ctx.session.open_pull_request(args[0])


async def _capability_list(ctx: Chat, category: Category, name: str | None = None) -> str:
    rows = await asyncio.to_thread(ctx.capabilities.rows, category)
    if name is not None:
        for row in rows:
            if row.name == name:
                return f"{row.name} · {row.state}\n{row.detail}"
        raise ValueError(f"{category} {name!r} is not available")
    names = {"mcp": "MCP", "skill": "Skills", "plugin": "插件"}
    return "\n".join([f"{names[category]} · {len(rows)}", *(f"  {row.name} · {row.state}" for row in rows)])


async def _extensions(ctx: Chat, args: Sequence[str]) -> str:
    _require_empty("extensions", args)
    categories: tuple[Category, ...] = ("mcp", "skill", "plugin")
    return "\n".join([await _capability_list(ctx, category) for category in categories])


async def _observe_operation(ctx: Chat, label: str, run: Callable[[], Awaitable[None]]) -> bool:
    token = ctx.observe(label)
    operation = asyncio.ensure_future(run())
    stop = asyncio.create_task(token.wait())
    try:
        done, _ = await asyncio.wait((operation, stop), return_when=asyncio.FIRST_COMPLETED)
        if operation not in done:
            return False
        await operation
        return True
    finally:
        for task in (operation, stop):
            if not task.done():
                task.cancel()
        await asyncio.gather(operation, stop, return_exceptions=True)


def _mcp_add_entry(args: Sequence[str]) -> dict[str, object]:
    if not args or args[0] not in ("http", "stdio"):
        raise ValueError(
            "/mcp add http NAME --url URL --oauth --tool NAME, or /mcp add stdio NAME --command CMD --tool NAME"
        )
    transport, *options = args
    parser = _Arguments(f"/mcp add {transport}")
    parser.add_argument("name")
    parser.add_argument("--tool", action="append", default=[])
    parser.add_argument("--allow-all", action="store_true")
    parser.add_argument("--disabled", action="store_true")
    if transport == "stdio":
        parser.add_argument("--command", required=True)
        parser.add_argument("--args", action="append", default=[])
        parser.add_argument("--env", action="append", default=[])
        parser.add_argument("--cwd")
        return mcp_configuration.stdio_entry(**vars(parser.parse_args(options)))
    parser.add_argument("--url", required=True)
    parser.add_argument("--bearer-env")
    parser.add_argument("--keychain", action="store_true")
    parser.add_argument("--oauth", action="store_true")
    parser.add_argument("--read-write", action="store_true")
    return mcp_configuration.http_entry(**vars(parser.parse_args(options)))


async def _mcp(ctx: Chat, args: Sequence[str]) -> str:
    caps = ctx.capabilities
    root = ctx.session.workspace
    match list(args):
        case [] | ["list"]:
            return await _capability_list(ctx, "mcp")
        case ["show", name]:
            return await _capability_list(ctx, "mcp", name)
        case ["add", *options]:
            entry = _mcp_add_entry(options)
            await asyncio.to_thread(mcp_configuration.write_server, root, entry)
        case ["enable" | "disable" | "remove" as action, name]:
            enabled = None if action == "remove" else action == "enable"
            await asyncio.to_thread(mcp_configuration.change_server, root, name, enabled=enabled)
        case ["login", name]:
            if not await _observe_operation(ctx, "正在等待 MCP 浏览器授权", lambda: caps.mcp_login(name)):
                return "已停止 MCP 登录操作"
            return await _capability_list(ctx, "mcp", name)
        case ["reload"]:
            pass
        case _:
            raise ValueError(
                "/mcp [list|show NAME|add http|add stdio|enable NAME|disable NAME|remove NAME|login NAME|reload]"
            )
    if not await _observe_operation(ctx, "正在刷新 MCP 连接", caps.reload_mcp):
        return "已停止刷新 MCP 连接"
    return await _capability_list(ctx, "mcp")


async def _skill(ctx: Chat, args: Sequence[str]) -> ChatOutput:
    match list(args):
        case [] | ["list"]:
            return await _capability_list(ctx, "skill")
        case ["show", name]:
            return await _capability_list(ctx, "skill", name)
        case ["reload"]:
            await ctx.capabilities.reload_skills()
            return await _capability_list(ctx, "skill")
        case ["use", name, *task] if task:
            rows = await asyncio.to_thread(ctx.capabilities.rows, "skill")
            if not any(row.name == name and row.enabled for row in rows):
                raise ValueError(f"skill {name!r} is unavailable for invocation")
            draft = await asyncio.to_thread(ctx.session.draft)
            editable = draft if draft is not None and draft.editable else None
            return await ctx._submit_editor(
                " ".join(task), editable.attachments if editable else (), editable.revision if editable else None,
                skill=name,
            )
        case _:
            raise ValueError("/skill [list|show NAME|reload|use NAME TASK]")


async def _plugin(ctx: Chat, args: Sequence[str]) -> str:
    match list(args):
        case [] | ["list"]:
            return await _capability_list(ctx, "plugin")
        case ["status", "browser"]:
            return await _capability_list(ctx, "plugin", "browser")
        case ["install", "browser", "--from", archive]:
            await ctx.capabilities.plugin("install", Path(archive).expanduser())
        case ["install" | "enable" | "disable" | "reload" as action, "browser"]:
            await ctx.capabilities.plugin(action)
        case _:
            raise ValueError(
                "/plugin [list|status browser|install browser [--from ZIP]|"
                "enable browser|disable browser|reload browser]"
            )
    return await _capability_list(ctx, "plugin", "browser")


REGISTRY = {command.name: command for command in (
    Command("help", "list slash commands", _help),
    Command("status", "show this thread or one Turn", _status),
    Command("resume", "resume a Turn by ID", _resume),
    Command("cancel", "request cancellation of a Turn", _cancel),
    Command("attach", "add a UTF-8 text file to the input draft", _attach),
    Command("clear-draft", "clear the editor draft", _clear_draft),
    Command("mode", "show or set the foreground approval mode", _mode),
    Command("extensions", "show MCP, Skills, and plugins", _extensions),
    Command("mcp", "connect or manage MCP servers", _mcp),
    Command("skill", "browse, reload, or use a Skill for a task", _skill),
    Command("plugin", "install, enable, or disable optional plugins", _plugin),
    Command("checks", "read or wait for CI evidence", _checks),
    Command("checkpoint", "list checkpoints or preview one", _checkpoint),
    Command("rewind", "request approval for a checkpoint preview", _rewind),
    Command("commit-preview", "prepare a commit preview", _commit_preview),
    Command("commit", "request approval for a Git preview", _commit),
    Command("publication-preview", "prepare a publication preview", _publication_preview),
    Command("open-pr", "request approval for a publication preview", _open_pr),
    Command("exit", "leave chat", _exit),
)}
