"""Keyboard and mouse controls for the chat capability panel."""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Callable
from functools import partial

from prompt_toolkit.application import get_app
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import ConditionalContainer, Dimension, HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType
from prompt_toolkit.widgets import Frame, TextArea

from praxis.interfaces.capabilities import Capabilities, Capability, Category
from praxis.interfaces.tui.classic import safe_terminal_text

_TABS: tuple[tuple[Category, str], ...] = (("mcp", "MCP"), ("skill", "Skills"), ("plugin", "插件"))
_EMPTY = {"mcp": "还没有配置 MCP 服务", "skill": "在 .agents/skills/<名称>/SKILL.md 中添加 Skill"}
_VISIBLE = 6


class CapabilityPanel:
    def __init__(
        self, capabilities: Capabilities, *, dispatch: Callable[[str], bool],
        select_skill: Callable[[str | None], None], focus_editor: Callable[[], None],
    ) -> None:
        self.capabilities = capabilities
        self.dispatch = dispatch
        self.select_skill = select_skill
        self.focus_editor = focus_editor
        self.opened = False
        self.editing = False
        self.index = 0
        self.selected = 0
        self.rows: tuple[Capability, ...] = ()
        self.loading = False
        self.error = ""
        self.detail = False
        self._revision = 0
        self.control = FormattedTextControl(self._list, focusable=True, show_cursor=False)
        self.command = TextArea(multiline=False, height=1, prompt="> ", accept_handler=self._submit_command)
        self.view = Frame(
            HSplit([
                Window(FormattedTextControl(self._tabs), height=1),
                Window(self.control, height=Dimension(min=2, preferred=_VISIBLE, weight=2)),
                ConditionalContainer(
                    Window(FormattedTextControl(self._detail), height=Dimension(min=1, max=3), wrap_lines=True),
                    filter=Condition(lambda: self.detail),
                ),
                Window(FormattedTextControl(self._actions), height=Dimension(min=1, max=3), wrap_lines=True),
                ConditionalContainer(self.command, filter=Condition(lambda: self.editing)),
            ]),
            title="能力 · ← → 切换 · ↑ ↓ 选择 · Enter 详情 · Esc 返回",
        )

    @property
    def category(self) -> Category:
        return _TABS[self.index][0]

    def show(self, category: Category | None = None) -> None:
        self.opened = True
        self._tab(self.index if category is None else next(i for i, tab in enumerate(_TABS) if tab[0] == category))

    def close(self) -> None:
        self.opened = self.editing = False
        self.focus_editor()

    def _tab(self, index: int) -> None:
        if index != self.index:
            self.rows = ()
            self.selected = 0
        self.index = index
        self.detail = self.editing = False
        get_app().layout.focus(self.control)
        self.refresh()

    def refresh(self) -> None:
        if not self.opened:
            return
        self._revision += 1
        self.loading = True
        self.error = ""
        get_app().create_background_task(self._load(self.category, self._revision))

    async def _load(self, category: Category, revision: int) -> None:
        app = get_app()
        try:
            rows = await asyncio.to_thread(self.capabilities.rows, category)
            error = ""
        except (OSError, ValueError) as exc:
            rows, error = (), str(exc)
        if revision == self._revision:
            current = self._current()
            self.rows, self.error, self.loading = rows, error, False
            self.selected = next(
                (i for i, row in enumerate(rows) if current is not None and row.name == current.name),
                min(self.selected, max(len(rows) - 1, 0)),
            )
            app.invalidate()

    def _current(self) -> Capability | None:
        return self.rows[self.selected] if self.rows else None

    def _mouse(self, action: Callable[[], None]) -> Callable[[MouseEvent], object]:
        def clicked(event: MouseEvent) -> object:
            if event.event_type == MouseEventType.MOUSE_UP:
                action()
                return None
            return NotImplemented

        return clicked

    def _tabs(self) -> StyleAndTextTuples:
        return [
            ("class:capability.selected" if i == self.index else "class:capability.tab", f"  {label}  ",
             self._mouse(partial(self._tab, i)))
            for i, (_, label) in enumerate(_TABS)
        ]

    def _list(self) -> StyleAndTextTuples:
        if not self.rows:
            label = self.error or ("正在读取…" if self.loading else _EMPTY.get(self.category, "没有插件"))
            return [("", "  " + safe_terminal_text(label))]
        offset = max(0, self.selected - _VISIBLE + 1)
        fragments: StyleAndTextTuples = []
        for i, row in enumerate(self.rows[offset:offset + _VISIBLE], offset):
            name = " ".join(safe_terminal_text(row.name).splitlines())
            selected = i == self.selected
            fragments.append((
                "class:capability.selected" if selected else "",
                f"{'›' if selected else ' '} {name}   ·   {safe_terminal_text(row.state)}\n",
                self._mouse(partial(self._select, i, detail=True)),
            ))
        return fragments

    def _select(self, index: int, *, detail: bool) -> None:
        self.selected, self.detail = index, detail
        get_app().layout.focus(self.control)

    def _detail(self) -> str:
        current = self._current()
        return safe_terminal_text(current.detail) if current is not None else ""

    def _actions(self) -> StyleAndTextTuples:
        if self.editing:
            return [("class:capability.tab", "编辑命令后按 Enter 执行，Esc 取消。带空格的路径请加引号。")]
        row = self._current()
        actions = [("r", "重载工具" if self.category == "plugin" else "刷新")]
        match self.category:
            case "mcp":
                actions.extend([("a", "添加 HTTP"), ("s", "添加 Stdio")])
                if row is not None:
                    actions.append(("e", "禁用" if row.enabled else "启用"))
                    actions.append(("d", "移除"))
                    if row.oauth and row.enabled:
                        actions.append(("l", "OAuth 登录"))
            case "skill":
                if row is not None and row.enabled:
                    actions.append(("u", "本轮使用"))
                actions.append(("c", "清除 Skill 选择"))
            case "plugin":
                actions.extend([("i", "安装"), ("z", "从 ZIP 安装")])
                if row is not None and not row.state.startswith("未安装"):
                    actions.append(("e", "禁用" if row.enabled else "启用"))
        return [
            ("class:capability.tab", f"  {key.upper()} {label}  ", self._mouse(partial(self._act, key)))
            for key, label in actions
        ]

    def _act(self, key: str) -> None:
        row = self._current()
        if key == "r":
            suffix = " browser" if self.category == "plugin" else ""
            self.dispatch(f"/{self.category} reload{suffix}")
        elif key == "e" and row is not None and self.category in {"mcp", "plugin"}:
            action = "disable" if row.enabled else "enable"
            self.dispatch(f"/{self.category} {action} {shlex.quote(row.name)}")
        elif key == "l" and self.category == "mcp" and row is not None and row.oauth and row.enabled:
            self.dispatch(f"/mcp login {shlex.quote(row.name)}")
        elif self.category == "skill":
            if key == "u" and row is not None and row.enabled:
                self.select_skill(row.name)
                self.close()
            elif key == "c":
                self.select_skill(None)
                self.close()
        elif self.category == "mcp":
            if key == "d" and row is not None:
                self._edit(f"/mcp remove {shlex.quote(row.name)}")
            elif key == "a":
                self._edit("/mcp add http NAME --url URL --oauth --tool TOOL")
            elif key == "s":
                self._edit("/mcp add stdio NAME --command COMMAND --tool TOOL")
        elif key == "i":
            self.dispatch("/plugin install browser")
        elif key == "z":
            self._edit('/plugin install browser --from "/path/to/browser.zip"')

    def _edit(self, command: str) -> None:
        self.editing = True
        self.command.text = command
        self.command.buffer.cursor_position = len(command)
        get_app().layout.focus(self.command)

    def _submit_command(self, _buffer: object) -> bool:
        if self.dispatch(self.command.text.strip()):
            self.editing = False
            get_app().layout.focus(self.control)
            return False
        return True

    def bind(self, keys: KeyBindings) -> None:
        listing = Condition(lambda: self.opened and not self.editing) & has_focus(self.control)

        @keys.add("left", filter=listing)
        @keys.add("right", filter=listing)
        @keys.add("tab", filter=listing)
        def tab(event: KeyPressEvent) -> None:
            step = -1 if event.key_sequence[0].key == "left" else 1
            self._tab((self.index + step) % len(_TABS))

        @keys.add("up", filter=listing)
        @keys.add("down", filter=listing)
        def choose(event: KeyPressEvent) -> None:
            if self.rows:
                step = -1 if event.key_sequence[0].key == "up" else 1
                self._select((self.selected + step) % len(self.rows), detail=self.detail)

        @keys.add("enter", filter=listing, eager=True)
        def detail(_event: KeyPressEvent) -> None:
            if self.rows:
                self.detail = not self.detail

        @keys.add("escape", filter=Condition(lambda: self.opened), eager=True)
        def close(_event: KeyPressEvent) -> None:
            if self.editing:
                self.editing = False
                get_app().layout.focus(self.control)
            else:
                self.close()

        def action(event: KeyPressEvent) -> None:
            self._act(event.data)

        for key in ("r", "e", "s", "a", "l", "d", "u", "c", "i", "z"):
            keys.add(key, filter=listing)(action)
