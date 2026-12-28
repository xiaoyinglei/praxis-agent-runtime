"""Reusable rendering and input components from the established terminal UI."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from functools import lru_cache
from urllib.parse import urlsplit

import regex
from prompt_toolkit.application import get_app, run_in_terminal
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples, to_formatted_text
from prompt_toolkit.history import History
from prompt_toolkit.key_binding import ConditionalKeyBindings, KeyBindings, KeyPressEvent, merge_key_bindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Dimension, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Button, TextArea
from rich.console import Console
from rich.markdown import Markdown
from rich.style import Style as RichStyle
from rich.text import Text
from rich.theme import Theme
from wcwidth import wcswidth

from praxis.interfaces.chat import REGISTRY
from praxis.interfaces.sdk import ItemKind
from praxis.interfaces.tui.transcript import TranscriptLine

DEFAULT_HISTORY_ENTRIES = 100
DEFAULT_HISTORY_BYTES = 64 * 1024


_ANSI_ESCAPE = regex.compile(r"(?:\x1b\][^\x07]*(?:\x07|\x1b\\))|(?:\x1b\[[0-?]*[ -/]*[@-~])")
_UNSAFE_CONTROL = regex.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_GRAPHEME = regex.compile(r"\X")


def safe_terminal_text(value: str) -> str:
    """Remove terminal control sequences without changing durable data."""

    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    without_ansi = _ANSI_ESCAPE.sub("", normalized)
    return _UNSAFE_CONTROL.sub("", without_ansi)


def display_rows(value: str, *, width: int) -> list[str]:
    """Wrap text by terminal cells while preserving grapheme clusters."""

    if width < 1:
        raise ValueError("terminal width must be positive")
    rows: list[str] = []
    for logical_line in safe_terminal_text(value).expandtabs(4).split("\n"):
        current: list[str] = []
        current_width = 0
        for cluster in _GRAPHEME.findall(logical_line):
            cluster_width = wcswidth(cluster)
            if cluster_width < 0:
                cluster = "�"
                cluster_width = 1
            if current and current_width + cluster_width > width:
                rows.append("".join(current))
                current = []
                current_width = 0
            current.append(cluster)
            current_width += cluster_width
        rows.append("".join(current))
    return rows


_LINK_ESCAPE = re.compile(r"\x1b\]8;[^\x1b\x07]*(?:\x1b\\|\x07)")


def _web_link(url: str) -> bool:
    """Only render control-free HTTP(S) hyperlinks; never run a server-side opener."""
    if any(char.isspace() or ord(char) < 32 or 127 <= ord(char) <= 159 for char in url):
        return False
    try:
        parsed = urlsplit(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname) and not parsed.username
    except ValueError:
        return False


@lru_cache(maxsize=128)
def _markdown(text: str, width: int, color: bool) -> StyleAndTextTuples:
    markdown = Markdown(safe_terminal_text(text), code_theme="ansi_light")
    sources: dict[str, str] = {}
    for block in markdown.parsed:
        children = block.children or []
        for index, token in enumerate(children):
            if token.type == "image":
                if not _web_link(str(token.attrs.get("src", ""))):
                    token.attrs["src"] = ""
            if token.type != "link_open":
                continue
            url = str(token.attrs.get("href", ""))
            if not _web_link(url):
                token.attrs["href"] = ""
                continue
            label = []
            for child in children[index + 1:]:
                if child.type == "link_close":
                    break
                if child.type in {"text", "code_inline"}:
                    label.append(child.content)
            title = "".join(label).strip()
            sources.setdefault(url, title if title and title != url else str(urlsplit(url).hostname))
    stream = io.StringIO()
    console = Console(
        file=stream, width=width, force_terminal=True, no_color=not color,
        theme=Theme({"markdown.code": "bold", "markdown.code_block": "none",
                     "markdown.link": "underline", "markdown.link_url": "underline"}),
    )
    console.print(markdown, end="")
    if sources:
        console.print(Text("\n网页引用", style="bold"))
        for index, (url, title) in enumerate(sources.items(), 1):
            source = Text(f"  [{index}] ")
            source.append(title, style=RichStyle(link=url, underline=True))
            domain = str(urlsplit(url).hostname)
            if title != domain:
                source.append(f" · {domain}", style="dim")
            console.print(source)
            # Keep one logical URL in native scrollback for clients that detect
            # visible URLs but do not support OSC 8 labels. Never crop the target.
            console.print(Text("      " + url, style=RichStyle(link=url, dim=True)), soft_wrap=True)
    # ANSI only understands CSI styling. Pass renderer-generated OSC 8 links as
    # zero-width escapes so their URL/id bytes never become visible characters.
    rendered = _LINK_ESCAPE.sub(lambda match: "\001" + match.group() + "\002", stream.getvalue().rstrip("\n"))
    return list(to_formatted_text(ANSI(rendered)))


def _answer_fragments(text: str, width: int, color: bool) -> StyleAndTextTuples:
    rendered = _markdown(text, max(1, width - 2), color)
    return [("class:assistant", "● "),
            *((style, value.replace("\n", "\n  ")) for style, value, *_ in rendered), ("", "\n")]


_COMPOSER_BINDINGS = KeyBindings()


@_COMPOSER_BINDINGS.add(Keys.BracketedPaste, eager=True)
def _paste_multiline(event: KeyPressEvent) -> None:
    text = event.data.replace("\r\n", "\n").replace("\r", "\n")
    event.current_buffer.insert_text(text)


@_COMPOSER_BINDINGS.add("backspace", eager=True)
def _delete_previous_grapheme(event: KeyPressEvent) -> None:
    buffer = event.current_buffer
    if buffer.selection_state is not None:
        data = buffer.cut_selection()
        event.app.clipboard.set_data(data)
        return
    cursor = buffer.cursor_position
    if cursor == 0:
        return
    for match in _GRAPHEME.finditer(buffer.text):
        if match.start() < cursor <= match.end():
            buffer.document = Document(
                buffer.text[: match.start()] + buffer.text[match.end() :],
                cursor_position=match.start(),
            )
            return


@_COMPOSER_BINDINGS.add("delete", eager=True)
def _delete_next_grapheme(event: KeyPressEvent) -> None:
    buffer = event.current_buffer
    if buffer.selection_state is not None:
        data = buffer.cut_selection()
        event.app.clipboard.set_data(data)
        return
    cursor = buffer.cursor_position
    for match in _GRAPHEME.finditer(buffer.text):
        if match.start() <= cursor < match.end():
            buffer.document = Document(
                buffer.text[: match.start()] + buffer.text[match.end() :],
                cursor_position=match.start(),
            )
            return


@_COMPOSER_BINDINGS.add("left", eager=True)
def _move_left_one_grapheme(event: KeyPressEvent) -> None:
    buffer = event.current_buffer
    cursor = buffer.cursor_position
    for match in _GRAPHEME.finditer(buffer.text):
        if match.start() < cursor <= match.end():
            buffer.cursor_position = match.start()
            if buffer.selection_state is not None:
                buffer.exit_selection()
            return


@_COMPOSER_BINDINGS.add("right", eager=True)
def _move_right_one_grapheme(event: KeyPressEvent) -> None:
    buffer = event.current_buffer
    cursor = buffer.cursor_position
    for match in _GRAPHEME.finditer(buffer.text):
        if match.start() <= cursor < match.end():
            buffer.cursor_position = match.end()
            if buffer.selection_state is not None:
                buffer.exit_selection()
            return


class BoundedPromptHistory(History):
    """Process-local prompt history with deterministic memory bounds."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_HISTORY_ENTRIES,
        max_bytes: int = DEFAULT_HISTORY_BYTES,
    ) -> None:
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("history limits must be positive")
        super().__init__()
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._storage: list[str] = []
        self._storage_bytes = 0

    def load_history_strings(self) -> Iterable[str]:
        yield from reversed(self._storage)

    def store_string(self, string: str) -> None:
        # append_string owns storage so it can update both prompt_toolkit's
        # loaded view and the byte budget atomically.
        del string

    def append_string(self, string: str) -> None:
        if not string.strip():
            return
        encoded_bytes = len(string.encode("utf-8"))
        if encoded_bytes > self._max_bytes:
            return
        self._storage.append(string)
        self._storage_bytes += encoded_bytes
        self._loaded_strings.insert(0, string)
        self._loaded = True
        while (
            len(self._storage) > self._max_entries
            or self._storage_bytes > self._max_bytes
        ):
            removed = self._storage.pop(0)
            self._storage_bytes -= len(removed.encode("utf-8"))
            self._loaded_strings.pop()


STYLE = Style.from_dict({
    "header": "bold fg:#d97757",
    "user": "bold",
    "assistant": "bold fg:#d97757",
    "status": "dim",
    "notice": "dim",
    "group": "bold",
    "tool": "fg:#388b9d",
    "detail": "",
    "added": "fg:#3c9d82",
    "removed": "fg:#c55b62",
    "button.focused": "reverse bold",
    "capability.tab": "fg:#398b9d",
    "capability.selected": "reverse bold",
})

_TOOL_ITEMS = frozenset((ItemKind.TOOL_DISPATCH, ItemKind.TOOL_RESULT))
_DIAGNOSTIC_ITEMS = frozenset((
    ItemKind.TURN_STATUS, ItemKind.APPROVAL_REQUEST, ItemKind.APPROVAL_REVIEW, ItemKind.APPROVAL_DECISION,
    ItemKind.APPROVAL_CONSUMED, ItemKind.COMPACTION_BOUNDARY, ItemKind.SUMMARY,
))


def is_command_prefix(text: str) -> bool:
    return text.startswith("/") and not any(char.isspace() for char in text)


def composer(accept_handler: Callable[[object], bool]) -> TextArea:
    commands = {f"/{name}": command.help for name, command in REGISTRY.items()}
    commands["/copy"] = "复制最近回答的原始 Markdown"
    commands["/permissions"] = "选择审批模式"
    editor = TextArea(
        prompt="❯ ", multiline=True, wrap_lines=True, height=Dimension(min=1, max=6),
        dont_extend_height=True,
        history=BoundedPromptHistory(), completer=WordCompleter(list(commands), sentence=True, meta_dict=commands),
    )
    editor.buffer.complete_while_typing = Condition(lambda: is_command_prefix(editor.text))
    bindings = KeyBindings()

    @bindings.add("enter")
    def send(event: KeyPressEvent) -> None:
        buffer = editor.buffer
        prefix = editor.text
        completions = buffer.complete_state
        if (
            completions is not None and completions.completions and is_command_prefix(prefix)
            and prefix not in commands
            and completions.original_document.text == prefix
            and completions.completions[0].text.startswith(prefix)
        ):
            buffer.go_to_completion(0)
            buffer.complete_state = None
            return
        buffer.complete_state = None
        if not accept_handler(buffer):
            buffer.reset(append_to_history=True)

    @bindings.add("c-j", eager=True)
    def newline(event: KeyPressEvent) -> None:
        editor.buffer.insert_text("\n")

    editor.control.key_bindings = ConditionalKeyBindings(
        merge_key_bindings([bindings, _COMPOSER_BINDINGS]), filter=has_focus(editor),
    )
    return editor


class ConversationView:
    """Foldable transcript using the old UI's Markdown and display-cell formatting."""

    def __init__(self) -> None:
        self._rows: tuple[TranscriptLine, ...] = ()
        self._expanded: set[int] = set()
        self._fold_rows: dict[int, int] = {}
        self._pointer = 0
        self._last_row = 0
        self._follow = True
        self._show_diagnostics = False
        self._revision = 0
        self._cache_key: tuple[int, int, int | None] = (0, 0, None)
        self._cached: StyleAndTextTuples = []
        self.control = FormattedTextControl(self.fragments, focusable=True, get_cursor_position=self.cursor)
        self.window = Window(self.control, height=Dimension(min=3, weight=1), always_hide_cursor=True)

    def update(self, rows: Sequence[TranscriptLine], *, follow: bool) -> None:
        incoming = tuple(rows)
        if self._rows != incoming:
            self._rows = incoming
            self._expanded.intersection_update(row.seq for row in incoming if row.kind in _TOOL_ITEMS)
            self._revision += 1
        if follow:
            self._follow = True

    def cursor(self) -> Point:
        return Point(0, self._last_row if self._follow else min(self._pointer, self._last_row))

    def move(self, amount: int) -> None:
        row = self.cursor().y
        self._follow = False
        self._pointer = max(0, min(row + amount, self._last_row))

    def show_page(self, rows: Sequence[TranscriptLine]) -> None:
        self.update(rows, follow=False)
        self._follow = False
        self._pointer = 0

    def follow_tail(self) -> None:
        self._follow = True

    def toggle(self) -> None:
        if (seq := self._fold_rows.get(self.cursor().y)) is not None:
            self._toggle(seq)

    def toggle_all(self) -> None:
        tools = {row.seq for row in self._rows if row.kind in _TOOL_ITEMS}
        self._show_diagnostics = not self._show_diagnostics
        self._expanded = tools if self._show_diagnostics else set()
        self._revision += 1

    def _toggle(self, seq: int) -> None:
        self._expanded.symmetric_difference_update((seq,))
        self._revision += 1

    def fragments(self) -> StyleAndTextTuples:
        width = max(4, get_app().output.get_size().columns - 1)
        pointer = None if self._follow else self._pointer
        key = (self._revision, width, pointer)
        if self._cache_key == key:
            return self._cached
        output: StyleAndTextTuples = []
        self._fold_rows.clear()
        line_number = 0
        for row in self._rows:
            if row.kind in _DIAGNOSTIC_ITEMS and not self._show_diagnostics:
                continue
            if row.kind == ItemKind.MODEL_RESPONSE and row.text.startswith("Assistant: "):
                answer = _answer_fragments(row.text.removeprefix("Assistant: "), width, "NO_COLOR" not in os.environ)
                output.extend(answer)
                line_number += sum(value.count("\n") for _, value, *_ in answer)
                continue
            value = row.text
            if row.kind in _TOOL_ITEMS:
                expanded = row.seq in self._expanded
                title, _, detail = value.partition("\n")
                folded = ("▾ " if expanded else "▸ ") + title
                rows = display_rows(folded, width=width)
                self._fold_rows.update(dict.fromkeys(range(line_number, line_number + len(rows)), row.seq))

                def click(event: MouseEvent, seq: int = row.seq) -> None:
                    if event.event_type == MouseEventType.MOUSE_UP and event.button == MouseButton.LEFT:
                        get_app().layout.focus(self.window)
                        self._follow = False
                        self._pointer = event.position.y
                        self._toggle(seq)

                output.extend(
                    ("class:tool reverse" if index == pointer else "class:tool", part + "\n", click)
                    for index, part in enumerate(rows, start=line_number)
                )
                line_number += len(rows)
                if not expanded or not detail:
                    continue
                value = "\n".join("  " + part for part in detail.split("\n"))
                style = "detail"
            elif row.kind == ItemKind.USER_MESSAGE:
                value = "❯ " + value.removeprefix("You: ")
                style = "user"
            else:
                style = "group" if row.seq == 0 else "notice"
            rows = display_rows(value, width=width)
            for part in rows:
                row_style = style
                if style == "detail" and part.lstrip().startswith(("+", "-")):
                    row_style = "added" if part.lstrip().startswith("+") else "removed"
                marker = " reverse" if line_number == pointer else ""
                output.append((f"class:{row_style}{marker}", part + "\n"))
                line_number += 1
        self._last_row = max(0, line_number - 1)
        self._cached, self._cache_key = output, key
        return output


class ApprovalButton(Button):
    """Click only on a matching press/release for the same visible request."""

    def __init__(
        self, label: str, handler: Callable[[], None], request: Callable[[], tuple[str, int] | None],
        input_sequence: Callable[[], int],
    ) -> None:
        self._request = request
        self._input_sequence = input_sequence
        self._pressed: tuple[Point, tuple[str, int], int] | None = None
        super().__init__(label, handler, width=14, left_symbol="[", right_symbol="]")

    def _get_text_fragments(self) -> StyleAndTextTuples:
        return [(style, value, self._click) for style, value, *_ in super()._get_text_fragments()]

    def _click(self, event: MouseEvent) -> None:
        request = self._request()
        sequence = self._input_sequence()
        if event.event_type == MouseEventType.MOUSE_DOWN and event.button == MouseButton.LEFT and request:
            self._pressed = event.position, request, sequence
        elif (
            event.event_type == MouseEventType.MOUSE_UP and event.button == MouseButton.LEFT
            and request and self._pressed == (event.position, request, sequence - 1)
        ):
            self._pressed = None
            get_app().layout.focus(self)
            if self.handler is not None:
                self.handler()
        else:
            self._pressed = None


async def copy_markdown(text: str) -> str:
    if not text:
        return "当前会话里还没有可复制的回答"
    data = text.encode()
    if sys.platform == "darwin" and not (os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY")):
        try:
            process = await asyncio.create_subprocess_exec("pbcopy", stdin=asyncio.subprocess.PIPE)
            try:
                await asyncio.wait_for(process.communicate(data), timeout=3)
            except (TimeoutError, asyncio.CancelledError):
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                await process.communicate()
                raise
            if process.returncode == 0:
                return "已复制最近回答的 Markdown"
        except (OSError, TimeoutError):
            pass
        return "复制失败，可使用终端原生选取"
    if len(data) > 64 * 1024:
        return "回答较长，可使用终端原生选取"

    output = get_app().output
    payload = base64.b64encode(data).decode("ascii")

    def request() -> None:
        output.write_raw(f"\x1b]52;c;{payload}\x07")
        output.flush()

    await run_in_terminal(request)
    return "已请求终端复制，可检查系统剪贴板"
