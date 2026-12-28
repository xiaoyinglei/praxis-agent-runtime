"""Interactive terminal view backed by the same SDK and chat operations as line mode."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPressEvent
from prompt_toolkit.layout import ConditionalContainer, Dimension, Float, FloatContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.widgets import Button, Frame, TextArea

from praxis.interfaces.capabilities import Category
from praxis.interfaces.chat import Chat, ChatOutput, ExitChat, Verdict
from praxis.interfaces.sdk import (
    ApprovalSummary,
    ChatDraft,
    Item,
    ItemKind,
    ModelOutputDelta,
    PermissionMode,
    TurnResult,
    TurnStatus,
)
from praxis.interfaces.tui import classic
from praxis.interfaces.tui.capabilities import CapabilityPanel
from praxis.interfaces.tui.transcript import Transcript, TranscriptLine

_PAGE = 128
_ACCOUNTING_ITEMS = {
    ItemKind.MODEL_ATTEMPT, ItemKind.MODEL_BUDGET_CLAIM, ItemKind.MODEL_BUDGET_DISPATCH, ItemKind.MODEL_BUDGET_SETTLED,
}
_MODES: tuple[tuple[PermissionMode, str, str], ...] = (
    ("ask", "人工审批", "写入、执行、联网前询问"),
    ("on-request", "自动审批", "按策略放行，符合条件时由已启用的审查模型判断"),
    ("bypass", "完全访问", "权限范围内自动通过；仍执行明确的确认规则和禁令"),
    ("never", "禁止交互", "需要人工批准的调用直接拒绝"),
)
_MODE_ALIASES = {"auto": "on-request", "full": "bypass"}
_CAPABILITY_COMMANDS: dict[str, Category | None] = {
    "/extensions": None, "/mcp": "mcp", "/skill": "skill", "/plugin": "plugin",
}


def render_operator_output(output: str) -> str:
    """Keep receipt identities visible even when provider metadata is extensive."""
    try:
        document = json.loads(output)
    except ValueError:
        return output
    if not isinstance(document, (dict, list)):
        return output
    preview = document.get("preview_id") if isinstance(document, dict) else None
    title = f"Preview ID {preview}\n" if isinstance(preview, str) else ""
    return title + json.dumps(document, indent=2, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class PendingApproval:
    turn_id: str
    request: ApprovalSummary
    details: str

    @property
    def key(self) -> tuple[str, int]:
        return self.turn_id, self.request.request_seq


class TerminalChat:
    def __init__(self, chat: Chat, format_item: Callable[[Item], str], *, use_classic: bool = True) -> None:
        self.chat = chat
        self.session = chat.session
        self.format_item = format_item
        self.transcript = Transcript(self._format)
        self.event_session = self.session
        self.subscription = self.event_session.subscribe()
        self.approval: PendingApproval | None = None
        self.skipped: tuple[str, int] | None = None
        self._queued_verdict: tuple[tuple[str, int], Verdict] | None = None
        self.notice = ""
        self.draft: ChatDraft | None = None
        self.action: asyncio.Task[None] | None = None
        self.history_cursor: int | None = None
        self.history_older = False

        self.classic = classic.ConversationView() if use_classic else None
        self.history: Window | TextArea = (
            self.classic.window if self.classic is not None
            else TextArea(read_only=True, scrollbar=True, focusable=True, height=Dimension(min=4, weight=1))
        )
        self.mouse = use_classic
        self._input_sequence = 0
        self.mode_open = False
        self.mode_index = 0
        self.mode_choices = FormattedTextControl(self._mode_fragments, focusable=True)
        self.selected_skill: str | None = None
        self.capabilities = CapabilityPanel(
            chat.capabilities, dispatch=self._capability_command, select_skill=self._select_skill,
            focus_editor=self._focus_editor,
        )
        self.plan = TextArea("No execution plan yet.", read_only=True, focusable=True, height=6)
        self.details = TextArea(read_only=True, scrollbar=True, focusable=True, height=6)
        self.command_output = TextArea(read_only=True, scrollbar=True, focusable=True, height=6)
        self.unsettled = TextArea(read_only=True, scrollbar=True, focusable=True, height=3)
        self.allow: Button
        self.deny: Button
        self.skip: Button
        if use_classic:
            self.editor = classic.composer(self._submit)
            self.allow = classic.ApprovalButton(
                "允许 (y)", lambda: self._decide("allow"), self._approval_key, self._current_input,
            )
            self.deny = classic.ApprovalButton(
                "拒绝 (n)", lambda: self._decide("deny"), self._approval_key, self._current_input,
            )
            self.skip = classic.ApprovalButton("稍后 (s)", self._skip, self._approval_key, self._current_input)
        else:
            self.editor = TextArea(prompt="> ", multiline=False, accept_handler=self._submit)
            self.allow = Button("Allow (y)", handler=lambda: self._decide("allow"))
            self.deny = Button("Deny (n)", handler=lambda: self._decide("deny"))
            self.skip = Button("Skip (s)", handler=self._skip)
        self.plan_visible = False
        buttons: list[Window | Button] = [self.allow, self.deny, self.skip]
        if use_classic:
            buttons.append(Window(height=1))
        approval = HSplit([self.details, VSplit(buttons)])
        in_chat = Condition(lambda: not self.capabilities.opened)
        root: HSplit | FloatContainer = HSplit([
            Window(FormattedTextControl(self._header), style="class:header", height=1),
            ConditionalContainer(self.history, filter=in_chat),
            ConditionalContainer(self.capabilities.view, filter=~in_chat),
            ConditionalContainer(
                Frame(self.command_output, title="Command output · F7"),
                filter=in_chat & Condition(lambda: bool(self.command_output.text)),
            ),
            ConditionalContainer(
                Frame(self.unsettled, title="Outcome unknown · F8"),
                filter=in_chat & Condition(lambda: bool(self.unsettled.text)),
            ),
            ConditionalContainer(Frame(self.plan, title="Plan"), filter=in_chat & Condition(lambda: self.plan_visible)),
            ConditionalContainer(
                Frame(
                    approval,
                    title="操作审批 · Tab/方向键选择 · Enter 确认" if use_classic
                    else "Approval | Tab: choose | Enter: confirm",
                ),
                filter=in_chat & Condition(lambda: self._approval_visible() and not self.mode_open),
            ),
            ConditionalContainer(
                Frame(Window(self.mode_choices, height=len(_MODES)), title="选择审批模式 · ↑↓ / Enter / Esc"),
                filter=in_chat & Condition(lambda: self.mode_open),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(self._usage_status), height=1),
                filter=in_chat & Condition(
                    lambda: self.classic is not None and self.transcript.latest_usage is not None
                ),
            ),
            Window(FormattedTextControl(self._status), style="class:status" if use_classic else "", height=1),
            ConditionalContainer(
                Window(FormattedTextControl(self._draft_status), height=1),
                filter=in_chat & Condition(lambda: self.draft is not None),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(self._skill_status), height=1),
                filter=in_chat & Condition(lambda: self.selected_skill is not None),
            ),
            ConditionalContainer(self.editor, filter=in_chat),
        ])
        if use_classic:
            menu = CompletionsMenu(
                max_height=8,
                extra_filter=has_focus(self.editor) & Condition(lambda: classic.is_command_prefix(self.editor.text)),
            )
            root = FloatContainer(root, [Float(xcursor=True, ycursor=True, content=menu)])
        self.app: Application[None] = Application(
            layout=Layout(root, focused_element=self.editor),
            key_bindings=self._bindings(),
            full_screen=True,
            mouse_support=Condition(lambda: self.mouse),
            style=classic.STYLE if use_classic else None,
        )
        if use_classic:
            self.app.key_processor.before_key_press += self._advance_input

    def _advance_input(self, _processor: object) -> None:
        self._input_sequence += 1

    def _current_input(self) -> int:
        return self._input_sequence

    def _header(self) -> str:
        thread = classic.safe_terminal_text(self.session.thread_id).replace("\n", " ")
        if self.classic is None:
            return f"Praxis · {thread} · F10 能力 · /help"
        current = self.session.permissions.mode
        label = "由后台宿主管理" if self.chat.jobs is not None else next(
            name for mode, name, _ in _MODES if mode == current
        )
        workspace = self.session.workspace
        project = classic.safe_terminal_text(workspace.name or str(workspace)).replace("\n", " ")
        model = classic.safe_terminal_text(self.session.model_alias or "默认模型").replace("\n", " ")
        return f" ✳ Praxis · {project} · 审批 · {label} · {model}"

    def _skill_status(self) -> str:
        name = classic.safe_terminal_text(self.selected_skill or "")
        return f" 本轮 Skill · {name} · F10 管理"

    def _select_skill(self, name: str | None) -> None:
        self.selected_skill = name

    def _capability_command(self, command: str) -> bool:
        return self._start(lambda: self.chat.dispatch(command))

    def _usage_status(self) -> str:
        usage = self.transcript.latest_usage
        if usage is None:
            return ""
        if not usage.provider_reported:
            return f" 最近请求（估算） · 输入 {usage.input_tokens:,} · 输出 {usage.output_tokens:,}"
        hits = usage.cached_input_tokens
        cache = "缓存命中未报告"
        if hits is not None:
            rate = f" ({hits / usage.input_tokens:.1%})" if usage.input_tokens else ""
            cache = f"缓存命中 {hits:,} / {usage.input_tokens:,}{rate}"
        return f" 最近请求（供应商） · 输入 {usage.input_tokens:,} · {cache} · 输出 {usage.output_tokens:,}"

    def _mode_fragments(self) -> StyleAndTextTuples:
        return [
            ("reverse" if index == self.mode_index else "", f" {label} · {description}\n")
            for index, (_, label, description) in enumerate(_MODES)
        ]

    def _open_mode_menu(self) -> None:
        if self.chat.jobs is not None:
            self.notice = "审批模式由后台宿主管理"
            return
        if self.action is not None and not self.action.done():
            self.notice = "当前操作正在执行"
            return
        mode = self.session.permissions.mode
        self.mode_index = next(index for index, (value, _, _) in enumerate(_MODES) if value == mode)
        self.mode_open = True
        self.app.layout.focus(self.mode_choices)

    def _close_mode_menu(self) -> None:
        self.mode_open = False
        if self._approval_visible():
            self.app.layout.focus(self.details)
        else:
            self._focus_editor()

    def _format(self, item: Item) -> str:
        if item.kind in _ACCOUNTING_ITEMS:
            return ""
        if item.kind == ItemKind.MODEL_RESPONSE:
            content = item.payload.get("content")
            if isinstance(content, str) and content:
                return f"Assistant: {content}"
            if self.classic is not None:
                return ""
        if item.kind == ItemKind.USER_MESSAGE and isinstance(text := item.payload.get("text"), str):
            return f"You: {text}"
        if item.kind == ItemKind.COMPLETION_FEEDBACK and isinstance(feedback := item.payload.get("text"), str):
            return feedback
        if self.classic is not None and item.kind in (ItemKind.TOOL_DISPATCH, ItemKind.TOOL_RESULT):
            name = item.payload.get("name")
            if isinstance(name, str) and name:
                if item.kind == ItemKind.TOOL_DISPATCH:
                    return f"{name} · 调用\n{self.format_item(item)}"
                status = item.payload.get("status")
                label = "已完成" if status == "ok" else f"结果 · {status}" if isinstance(status, str) else "工具结果"
                return f"{name} · {label}\n{self.format_item(item)}"
        return self.format_item(item)

    def _approval_visible(self) -> bool:
        return self.approval is not None and self.approval.key != self.skipped

    def _approval_key(self) -> tuple[str, int] | None:
        if self.approval is None or not self._approval_visible() or self.mode_open:
            return None
        return self.approval.key

    def _buttons_have_focus(self) -> bool:
        return any(self.app.layout.has_focus(button) for button in (self.allow, self.deny, self.skip))

    def _cycle_approval_focus(self, direction: int) -> None:
        controls: tuple[TextArea | Button, ...] = (self.details, self.allow, self.deny, self.skip)
        for index, control in enumerate(controls):
            if self.app.layout.has_focus(control):
                self.app.layout.focus(controls[(index + direction) % len(controls)])
                return
        self.app.layout.focus(self.details)

    def _status(self) -> str:
        focus = "Editor"
        if self.capabilities.opened:
            focus = "能力"
        elif self.app.layout.has_focus(self.history):
            focus = "History"
        elif self.app.layout.has_focus(self.plan):
            focus = "Plan"
        elif self.app.layout.has_focus(self.details):
            focus = "Approval details"
        elif self.app.layout.has_focus(self.command_output):
            focus = "Command output"
        elif self.app.layout.has_focus(self.unsettled):
            focus = "Outcome unknown"
        elif self._buttons_have_focus():
            button = next(button for button in (self.allow, self.deny, self.skip) if self.app.layout.has_focus(button))
            focus = f"Approval buttons · {button.text}"
        activity = self.chat.active.label if self.chat.active is not None else self.notice
        shortcut = ("  ·  F2 记录 · F3 计划 · F4 审批 · F10 能力 · Ctrl+O 详情 · Ctrl+J 换行"
                    if self.classic is not None and not activity else "")
        return f"Focus: {focus}" + (f"  |  {activity}" if activity else shortcut)

    def _focus_editor(self) -> None:
        self.plan_visible = False
        self.app.layout.focus(self.editor)

    def _draft_status(self) -> str:
        draft = self.draft
        if draft is None:
            return ""
        if draft.turn_status == "queued":
            return "Draft queued in the host"
        if not draft.editable:
            return f"Draft submitted to {draft.turn_id} ({draft.turn_status})"
        if draft.attachments:
            return "Attachments: " + ", ".join(ref.name for ref in draft.attachments)
        return "Draft saved"

    def _bindings(self) -> KeyBindings:
        keys = KeyBindings()
        in_chat = Condition(lambda: not self.capabilities.opened)
        outside_modes = in_chat & Condition(lambda: not self.mode_open)

        self.capabilities.bind(keys)

        @keys.add("f10")
        def capabilities(_event: KeyPressEvent) -> None:
            if self.capabilities.opened:
                self.capabilities.close()
            else:
                if self.mode_open:
                    self._close_mode_menu()
                self.capabilities.show()

        @keys.add("f2", filter=outside_modes)
        def history(_event: KeyPressEvent) -> None:
            self.plan_visible = False
            self.app.layout.focus(self.history)

        @keys.add("f3", filter=outside_modes)
        def plan(_event: KeyPressEvent) -> None:
            self.plan_visible = True
            self.app.layout.focus(self.plan)

        @keys.add("f4", filter=in_chat)
        def details(_event: KeyPressEvent) -> None:
            if self.mode_open:
                self._close_mode_menu()
                return
            if self.approval is not None:
                self.skipped = None
                self.app.layout.focus(self.details)
            elif self.classic is not None:
                self._open_mode_menu()

        @keys.add("f5", filter=outside_modes)
        def buttons(_event: KeyPressEvent) -> None:
            if self._approval_visible():
                self.app.layout.focus(self.allow)

        @keys.add("tab", filter=Condition(self._approval_visible) & outside_modes, eager=True)
        def next_approval_control(_event: KeyPressEvent) -> None:
            self._cycle_approval_focus(1)

        @keys.add("s-tab", filter=Condition(self._approval_visible) & outside_modes, eager=True)
        def previous_approval_control(_event: KeyPressEvent) -> None:
            self._cycle_approval_focus(-1)

        @keys.add("f6", filter=outside_modes)
        def editor(_event: KeyPressEvent) -> None:
            self._focus_editor()

        @keys.add("f7", filter=outside_modes)
        def command_output(_event: KeyPressEvent) -> None:
            if self.command_output.text:
                self.app.layout.focus(self.command_output)

        @keys.add("f8", filter=outside_modes)
        def unsettled(_event: KeyPressEvent) -> None:
            if self.unsettled.text:
                self.app.layout.focus(self.unsettled)

        @keys.add("pageup", filter=Condition(lambda: self.app.layout.has_focus(self.history)))
        def older(_event: KeyPressEvent) -> None:
            if self.history_cursor is not None:
                self.app.create_background_task(self._older_page(self.history_cursor))

        @keys.add("pagedown", filter=Condition(lambda: self.app.layout.has_focus(self.history)))
        def recent(_event: KeyPressEvent) -> None:
            self.history_older = False
            if self.classic is not None:
                self.classic.follow_tail()
            self._render_history()

        @keys.add("y", filter=Condition(self._buttons_have_focus))
        def yes(_event: KeyPressEvent) -> None:
            self._decide("allow")

        @keys.add("n", filter=Condition(self._buttons_have_focus))
        def no(_event: KeyPressEvent) -> None:
            self._decide("deny")

        @keys.add("s", filter=Condition(self._buttons_have_focus))
        def skip(_event: KeyPressEvent) -> None:
            self._skip()

        if self.classic is not None:
            view = self.classic
            in_history = Condition(lambda: self.app.layout.has_focus(self.history))
            in_buttons = Condition(self._buttons_have_focus)
            in_modes = has_focus(self.mode_choices) & Condition(lambda: self.mode_open)

            @keys.add("up", filter=in_modes)
            @keys.add("down", filter=in_modes)
            def select_mode(event: KeyPressEvent) -> None:
                step = -1 if event.key_sequence[0].key == "up" else 1
                self.mode_index = (self.mode_index + step) % len(_MODES)

            @keys.add("enter", filter=in_modes, eager=True)
            def apply_mode(_event: KeyPressEvent) -> None:
                mode, _, _ = _MODES[self.mode_index]
                self._close_mode_menu()
                self._start(lambda: self.chat.dispatch(f"/mode {mode}"))

            @keys.add("escape", filter=in_modes, eager=True)
            def close_mode(_event: KeyPressEvent) -> None:
                self._close_mode_menu()

            @keys.add("up", filter=in_history)
            @keys.add("down", filter=in_history)
            def move_history(event: KeyPressEvent) -> None:
                view.move(-1 if event.key_sequence[0].key == "up" else 1)

            @keys.add("enter", filter=in_history)
            def toggle_fold(_event: KeyPressEvent) -> None:
                view.toggle()

            @keys.add("c-o")
            def toggle_details(_event: KeyPressEvent) -> None:
                view.toggle_all()

            @keys.add("f9")
            def toggle_mouse(_event: KeyPressEvent) -> None:
                self.mouse = not self.mouse
                self.notice = "鼠标交互已开启" if self.mouse else "终端原生选择已开启"

            @keys.add("left", filter=in_buttons)
            @keys.add("right", filter=in_buttons)
            @keys.add("up", filter=in_buttons)
            @keys.add("down", filter=in_buttons)
            def choose(event: KeyPressEvent) -> None:
                buttons = (self.allow, self.deny, self.skip)
                index = next(i for i, button in enumerate(buttons) if self.app.layout.has_focus(button))
                step = -1 if event.key_sequence[0].key in ("left", "up") else 1
                self.app.layout.focus(buttons[(index + step) % len(buttons)])

            @keys.add(
                "escape", filter=Condition(self._approval_visible) & ~has_focus(self.editor) & outside_modes,
                eager=True,
            )
            def dismiss(_event: KeyPressEvent) -> None:
                self._skip()

        @keys.add("c-c")
        def interrupt(_event: KeyPressEvent) -> None:
            self._interrupt()

        @keys.add("c-d", filter=in_chat & Condition(lambda: not self.editor.text))
        def eof(_event: KeyPressEvent) -> None:
            self._interrupt()
            self.app.exit()

        return keys

    def _interrupt(self) -> None:
        self._queued_verdict = None
        if self.capabilities.opened and self.chat.active is None:
            self.capabilities.close()
            return
        if self.mode_open:
            self._close_mode_menu()
            return
        try:
            if self.chat.interrupt():
                if not self.capabilities.opened:
                    self._focus_editor()
            elif self._approval_visible():
                self._skip()
            else:
                self.editor.text = ""
        except ValueError as exc:
            self.notice = f"error: {exc}"

    def _submit(self, _buffer: object) -> bool:
        text = self.editor.text.strip()
        editable = self.draft if self.draft is not None and self.draft.editable else None
        if not text and (editable is None or not editable.attachments):
            return False
        if text in _CAPABILITY_COMMANDS:
            self.capabilities.show(_CAPABILITY_COMMANDS[text])
            started = True
        elif self.classic is not None and text == "/copy":
            started = self._start(self._copy_answer)
        elif self.classic is not None and text == "/permissions":
            self._open_mode_menu()
            started = True
        elif self.classic is not None and text.startswith("/permissions "):
            _, mode = text.split(maxsplit=1)
            mode = mode.removeprefix("mode ").strip()
            started = self._start(lambda: self.chat.dispatch(f"/mode {_MODE_ALIASES.get(mode, mode)}"))
        elif text.startswith("/"):
            started = self._start(lambda: self.chat.dispatch(text))
        else:
            attachments = editable.attachments if editable is not None else ()
            revision = editable.revision if editable is not None else None
            skill = self.selected_skill
            started = self._start(
                lambda: self.chat.submit_editor(text, attachments, revision, skill=skill), draft_text=text,
            )
            if started:
                self.selected_skill = None
        if started:
            self.history_older = False
            return False
        return True

    async def _copy_answer(self) -> str:
        seq, turn_id = max(
            ((line.seq, block.turn_id) for block in self.transcript.blocks for line in block.lines
             if line.kind == ItemKind.MODEL_RESPONSE and line.text.startswith("Assistant: ")),
            default=(0, ""),
        )
        if not seq:
            return "当前窗口里还没有可复制的回答"
        items = await asyncio.to_thread(self.session.turn_history, turn_id, before_seq=seq + 1, limit=1)
        content = items[-1].payload.get("content") if items and items[-1].seq == seq else None
        return await classic.copy_markdown(content if isinstance(content, str) else "")

    def _skip(self) -> None:
        if self.approval is not None:
            self.skipped = self.approval.key
            self._queued_verdict = None
            self._focus_editor()

    def _decide(self, verdict: Verdict) -> None:
        approval = self.approval
        if approval is not None and self._approval_visible() and self._buttons_have_focus():
            if self.action is not None and not self.action.done():
                if self._queued_verdict is None:
                    self._queued_verdict = approval.key, verdict
                return
            self._start(lambda: self.chat.respond_to_approval(approval.turn_id, approval.request.request_seq, verdict))

    def _finish_action(self, task: asyncio.Task[None]) -> None:
        if self.action is not task or task.cancelled() or self.app.is_done:
            return
        pending, self._queued_verdict = self._queued_verdict, None
        approval = self.approval
        if pending is not None and approval is not None and self._approval_key() == pending[0]:
            self._start(
                lambda: self.chat.respond_to_approval(approval.turn_id, approval.request.request_seq, pending[1]),
            )

    def _start(self, run: Callable[[], Awaitable[ChatOutput]], *, draft_text: str | None = None) -> bool:
        if self.action is not None and not self.action.done():
            self.notice = "busy: another chat operation is active"
            return False
        self.notice = ""
        self.action = asyncio.create_task(self._run_action(run, draft_text))
        self.action.add_done_callback(self._finish_action)
        return True

    async def _run_action(self, run: Callable[[], Awaitable[ChatOutput]], draft_text: str | None) -> None:
        try:
            result = await run()
            notice = ""
            if isinstance(result, TurnResult):
                notice = f"Turn {result.turn_id} {result.status.value}" + (
                    f" · {result.reason}" if result.reason else ""
                )
                if result.unknown_calls:
                    notice += f" · outcome unknown: {', '.join(result.unknown_calls)}"
                if result.output:
                    turn = await asyncio.to_thread(self.session.status, result.turn_id)
                    if turn.binding.get("operator_tool") is not None:
                        self.command_output.text = render_operator_output(result.output)[:16_384]
                await self._set_approval(result)
            elif result:
                notice = result.splitlines()[0]
                if "\n" in result or len(result) > 96:
                    self.command_output.text = result[:16_384]
                await self._refresh_approval()
            failed = isinstance(result, TurnResult) and result.status in (TurnStatus.FAILED, TurnStatus.CANCELLED)
            restore = failed or (not isinstance(result, TurnResult) and draft_text is not None)
            await self._read_draft(restore=restore, fallback=draft_text)
            self.notice = notice
        except ExitChat:
            self.app.exit()
        except Exception as exc:  # noqa: BLE001 — keep the terminal open on failed display or draft I/O
            self.notice = f"error: {type(exc).__name__}: {exc}"
            if draft_text is not None and not self.editor.text:
                self.editor.text = draft_text
                self.editor.buffer.cursor_position = len(draft_text)
        finally:
            self.capabilities.refresh()
            self.app.invalidate()

    async def _read_draft(
        self, *, restore: bool = False, restore_failed: bool = False, fallback: str | None = None,
    ) -> None:
        self.draft = await asyncio.to_thread(self.session.draft)
        failed_draft = self.draft is not None and self.draft.turn_status in ("failed", "cancelled")
        if not (restore or restore_failed and failed_draft) or self.editor.text:
            return
        if self.draft is not None and self.draft.editable:
            self.editor.text = self.draft.text
            self.editor.buffer.cursor_position = len(self.draft.text)
            if self.selected_skill is None:
                self.selected_skill = self.draft.skill
        elif fallback and self.draft is None:
            self.editor.text = fallback
            self.editor.buffer.cursor_position = len(fallback)

    async def _set_approval(self, result: TurnResult | None) -> None:
        if result is None or not result.pending_approvals:
            if self.approval is not None and (result is None or self.approval.turn_id == result.turn_id):
                if self.app.layout.has_focus(self.details) or self._buttons_have_focus():
                    self._focus_editor()
                self.approval = None
            return
        request = result.pending_approvals[0]
        if self.approval is not None and self.approval.key == (result.turn_id, request.request_seq):
            return
        prefix = await asyncio.to_thread(
            self.session.turn_history, result.turn_id, before_seq=request.request_seq + 1, limit=1,
        )
        payload = dict(prefix[-1].payload) if prefix and prefix[-1].seq == request.request_seq else {}
        permission = payload.get("permission")
        arguments = payload.get("input", {})
        targets = payload.get("targets", ())
        target_labels: list[str] = []
        if self.classic is not None and isinstance(targets, (list, tuple)):
            for target in targets:
                if not isinstance(target, Mapping) or not isinstance(value := target.get("value"), str):
                    continue
                if target.get("kind") == "path" and Path(value).is_relative_to(self.session.workspace):
                    value = str(Path(value).relative_to(self.session.workspace))
                target_labels.append(f"目标 {value}")
        summary = "\n".join(
            (
                f"{request.tool_name} · request {request.request_seq} · call {request.call_id}",
                *target_labels,
                *((f"Digest {request.args_digest}",) if self.classic is None else ()),
                f"Effects {', '.join(request.effects)}",
                *(
                    ("原因 " + reason,)
                    if isinstance(permission, Mapping) and isinstance(reason := permission.get("reason"), str)
                    else ()
                ),
                json.dumps({"input": arguments, "targets": targets}, indent=2, ensure_ascii=False, default=dict),
            )
        )
        self.approval = PendingApproval(result.turn_id, request, summary)
        self.details.text = classic.safe_terminal_text(summary)
        if (
            self.app.layout.has_focus(self.details) or self._buttons_have_focus()
            or self.app.layout.has_focus(self.editor) and not self.editor.text
        ):
            self.app.layout.focus(self.details)

    def _render_history(self) -> None:
        if self.history_older:
            return
        if self.classic is not None:
            lines: list[TranscriptLine] = []
            for block in self.transcript.blocks:
                lines.extend(line for line in block.lines if line.text)
                if delta := self.transcript.preview(block.turn_id):
                    lines.append(TranscriptLine(0, f"Assistant: {delta}", ItemKind.MODEL_RESPONSE))
            lines.extend(line for line in self.transcript.thread_lines if line.text)
            self.classic.update(lines, follow=not self.app.layout.has_focus(self.history))
            return
        assert isinstance(self.history, TextArea)
        rows = []
        for block in self.transcript.blocks:
            rows.append(f"Turn {block.turn_id} · {block.status.value}")
            rows.extend(line.text for line in block.lines if line.text)
        rows.extend(line.text for line in self.transcript.thread_lines)
        for block in self.transcript.live:
            if delta := self.transcript.preview(block.turn_id):
                rows.append(delta)
        rendered = "\n".join(rows)
        if rendered == self.history.text:
            return
        previous = self.history.buffer.cursor_position
        self.history.text = rendered
        if not self.app.layout.has_focus(self.history):
            self.history.buffer.cursor_position = len(self.history.text)
        else:
            self.history.buffer.cursor_position = min(previous, len(rendered))

    async def _older_page(self, before_seq: int) -> None:
        items = await asyncio.to_thread(self.session.recent_items, before_seq=before_seq, limit=_PAGE)
        if items:
            self.history_cursor = items[0].seq
            self.history_older = True
            if self.classic is not None:
                lines = [TranscriptLine(item.seq, self._format(item), item.kind) for item in items]
                self.classic.show_page([line for line in lines if line.text])
            else:
                assert isinstance(self.history, TextArea)
                self.history.text = "\n".join(self._format(item) for item in items)
        else:
            self.notice = "Beginning of history"
        self.app.invalidate()

    async def _apply_page(self, items: Sequence[Item]) -> bool:
        if not items:
            return False
        recovered = {}
        for turn_id in self.transcript.missing_turn_ids(items):
            first = next(item for item in items if item.turn_id == turn_id)
            recovered[turn_id] = await asyncio.to_thread(
                self.session.turn_history, turn_id, before_seq=first.seq, limit=31,
            )
        self.transcript.apply_page(items, recovered=recovered)
        self._render_history()
        plan = self.transcript.plan
        if plan is not None:
            steps = "\n".join(f"[{step.status}] {step.step}" for step in plan.steps)
            self.plan.text = "\n".join(filter(None, (plan.explanation, steps)))
        return any(item.kind in (ItemKind.TURN_STATUS, ItemKind.APPROVAL_REQUEST) for item in items)

    async def _refresh_approval(self) -> None:
        def read_pauses() -> list[TurnResult]:
            turns = self.session.recent_turns(limit=8, status="paused")
            return [self.session.result(turn.turn_id) for turn in turns]

        results = await asyncio.to_thread(read_pauses)
        approval = next((result for result in results if result.pending_approvals), None)
        await self._set_approval(approval)
        unknown = [
            f"Turn {result.turn_id}\n"
            f"/resume {result.turn_id} --reconcile {call_id}=ok|failed"
            for result in results for call_id in result.unknown_calls
        ]
        if not unknown and self.app.layout.has_focus(self.unsettled):
            self._focus_editor()
        self.unsettled.text = "\n".join(unknown[:32])

    async def _read_transcript(self) -> None:
        try:
            await self._read_draft(restore=True)
            tail = await asyncio.to_thread(self.session.recent_items, limit=_PAGE)
            self.history_cursor = tail[0].seq if tail else None
            await self._apply_page(tail)
            await self._refresh_approval()
            while True:
                if self.chat.executor is not self.event_session:
                    self.event_session.unsubscribe(self.subscription)
                    self.event_session = self.chat.executor
                    self.subscription = self.event_session.subscribe()
                preview_changed = False
                try:
                    hints = [await asyncio.wait_for(self.subscription.queue.get(), timeout=0.15)]
                    for _ in range(63):
                        if self.subscription.queue.empty():
                            break
                        hints.append(self.subscription.queue.get_nowait())
                    for hint in hints:
                        if isinstance(hint, ModelOutputDelta) and hint.kind == "text":
                            self.transcript.append_delta(hint.turn_id, hint.text)
                            preview_changed = True
                except TimeoutError:
                    pass
                page = await asyncio.to_thread(self.session.items, after_seq=self.transcript.cursor, limit=_PAGE)
                if self.history_cursor is None and page:
                    self.history_cursor = page[0].seq
                if await self._apply_page(page):
                    await self._refresh_approval()
                    await self._read_draft(restore_failed=True)
                if preview_changed and not page:
                    self._render_history()
                self.app.invalidate()
        except Exception as exc:  # noqa: BLE001 — an invalid log should remain visible without trapping input
            self.notice = f"error reading transcript: {exc}"
            self.app.invalidate()

    async def run(self) -> None:
        poll = asyncio.create_task(self._read_transcript())
        try:
            await self.app.run_async(handle_sigint=False)
        finally:
            self.event_session.unsubscribe(self.subscription)
            poll.cancel()
            await asyncio.gather(poll, return_exceptions=True)
            if self.action is not None and not self.action.done():
                with suppress(ValueError):
                    self.chat.interrupt()
                self.action.cancel()
                await asyncio.gather(self.action, return_exceptions=True)


async def run_terminal(chat: Chat, format_item: Callable[[Item], str], *, use_classic: bool = True) -> None:
    await TerminalChat(chat, format_item, use_classic=use_classic).run()
