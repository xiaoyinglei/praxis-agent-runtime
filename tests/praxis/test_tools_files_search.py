"""Task 10/11:read 行模式、list_files 与 search_text 内置工具。

阶段 1 的 read 只做字节分页;Task 10 按设计 §6 移植清单补齐行模式与
list_files 的确定性目录清单语义。Task 11 追加 search_text(打包 ripgrep +
隔离 worker)与 R-T11-2 的逐条目 deny 过滤。read 既有字节模式用例自
test_tools_builtin.py 迁移至此(断言逐条保留,不弱化)。

仓库无 pytest-asyncio:与 test_tools_builtin.py 同风格,asyncio.run 包装。
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from praxis import composition
from praxis.core import permission
from praxis.core.pipeline import ExecCtx
from praxis.interfaces.sdk import ScriptedAdapter, open_session
from praxis.protocol.items import ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.models import ModelResponse, Usage
from praxis.protocol.permission import PermissionContext, PermissionUpdate, SandboxAvailability
from praxis.protocol.policy import (
    NetworkPolicy,
    PathRule,
    PermissionPolicy,
    path_access,
    resolve_policy,
)
from praxis.protocol.sandbox import SandboxSpec, ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResultStatus,
    ToolEffect,
    ToolValidationError,
)
from praxis.store.turns import create_turn
from praxis.tools.builtins import search as search_module
from praxis.tools.builtins.filesystem import (
    create_list_files_tool,
    create_read_tool,
    create_write_tool,
)
from praxis.tools.builtins.search import create_search_text_tool
from praxis.tools.builtins.search_worker import LIMITS
from tests.praxis.tool_facts import dispatch


def _fake_sandbox(permissions: PermissionContext | None = None) -> ToolExecContext:
    """S-1:search_text 现在是 EXECUTE_PROCESS,run 必须有已编译沙箱。

    这些用例验证搜索语义而非沙箱强制;用 identity 前缀(``env``)模拟管道
    已编译好的 spec,真实座位带强制在 acceptance 的 S-1 用例中验证。
    """
    return ToolExecContext(
        sandbox=SandboxSpec(
            backend="seatbelt",
            argv_prefix=("/usr/bin/env",),
            scratch_dir=tempfile.gettempdir(),
        ),
        permissions=permissions,
    )


def run(tool: Any, arguments: dict[str, Any]) -> Any:
    exec_ctx = _fake_sandbox() if tool.definition.name == "search_text" else ToolExecContext()
    return asyncio.run(tool.run(arguments, exec_ctx))


def run_with(tool: Any, arguments: dict[str, Any], exec_ctx: ToolExecContext) -> Any:
    return asyncio.run(tool.run(arguments, exec_ctx))


def _permission_ctx(workspace: Path, *rules: PathRule) -> PermissionContext:
    return PermissionContext(
        workspace=str(workspace),
        policy=PermissionPolicy(filesystem=tuple(rules)),
        mode="on-request",
    )


# ---------------------------------------------------------------------------
# 自 test_tools_builtin.py 迁移:read 字节模式既有断言(逐条保留)
# ---------------------------------------------------------------------------


def test_read_pages_and_next_offset(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("a" * 100)
    tool = create_read_tool(tmp_path)
    r = run(tool, {"path": "f.txt", "max_bytes": 40})
    assert r.output["text"] == "a" * 40
    assert r.evidence["next_offset"] == 40
    assert r.output["truncated"]
    # 续页直到读完:offset 链必须精确覆盖 100 字节
    offset = r.evidence["next_offset"]
    total = len(r.output["text"])
    while offset is not None:
        r = run(tool, {"path": "f.txt", "offset": offset, "max_bytes": 40})
        total += len(r.output["text"])
        offset = r.evidence["next_offset"]
    assert total == 100
    assert r.evidence["size_bytes"] == 100


def test_read_missing_file(tmp_path: Path) -> None:
    tool = create_read_tool(tmp_path)
    r = run(tool, {"path": "nope.txt"})
    assert r.status is ResultStatus.ERROR
    assert r.error is not None
    assert r.error.code == "not_found"


def test_read_binary_file(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02\xff" * 16)
    tool = create_read_tool(tmp_path)
    r = run(tool, {"path": "blob.bin"})
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "binary_file"
    assert r.evidence["is_binary"]
    assert r.evidence["size_bytes"] == 64


def test_runner_cannot_supply_call_identity(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("hello")
    r = run(create_read_tool(tmp_path), {"path": "f.txt"})
    assert not hasattr(r, "call_id") and not hasattr(r, "name")
    assert r.public("real").call_id == "real"


def test_read_byte_mode_metadata_shape_unchanged(tmp_path: Path) -> None:
    # 行模式不得污染字节模式 metadata:既有四个键一字不改
    (tmp_path / "f.txt").write_text("a" * 10)
    r = run(create_read_tool(tmp_path), {"path": "f.txt", "max_bytes": 5})
    assert set(r.evidence) == {"is_binary", "size_bytes", "next_offset", "truncated"}


def test_read_byte_mode_multibyte_boundary_no_replacement_char(tmp_path: Path) -> None:
    # max_bytes=4 切在"你"(3 字节)与"好"之间:页尾不得产出 U+FFFD
    (tmp_path / "cn.txt").write_text("你好世界", encoding="utf-8")
    r = run(create_read_tool(tmp_path), {"path": "cn.txt", "max_bytes": 4})
    assert "�" not in r.output["text"]
    assert r.output["text"] == "你"
    assert r.evidence["next_offset"] == 3


# ---------------------------------------------------------------------------
# read 行模式
# ---------------------------------------------------------------------------


def test_read_lines_returns_line_metadata(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("one\ntwo\nthree\nfour\n")
    r = run(create_read_tool(tmp_path), {"path": "f.txt", "start_line": 2, "max_lines": 2})
    assert r.status is ResultStatus.OK
    assert r.output["text"] == "two\nthree"
    assert r.evidence["start_line"] == 2
    assert r.evidence["end_line"] == 3
    assert r.evidence["next_start_line"] == 4
    assert r.evidence["line_count"] == 2
    assert r.output["truncated"]


def test_read_lines_max_lines_alone_starts_at_line_one(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("one\ntwo\nthree\n")
    r = run(create_read_tool(tmp_path), {"path": "f.txt", "max_lines": 1})
    assert r.output["text"] == "one"
    assert r.evidence["start_line"] == 1
    assert r.evidence["end_line"] == 1
    assert r.evidence["next_start_line"] == 2


def test_read_lines_to_eof_has_no_next_start_line(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("one\ntwo\n")
    r = run(create_read_tool(tmp_path), {"path": "f.txt", "start_line": 1})
    assert r.output["text"] == "one\ntwo"
    assert r.evidence["line_count"] == 2
    assert r.evidence["end_line"] == 2
    assert r.evidence["next_start_line"] is None
    assert not r.output["truncated"]


def test_read_lines_without_trailing_newline_keeps_last_line(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("one\ntwo")
    r = run(create_read_tool(tmp_path), {"path": "f.txt", "start_line": 1, "max_lines": 5})
    assert r.output["text"] == "one\ntwo"
    assert r.evidence["line_count"] == 2
    assert r.evidence["next_start_line"] is None
    assert not r.output["truncated"]


def test_read_lines_trailing_newline_has_no_phantom_line(tmp_path: Path) -> None:
    # EOF 换行不是额外一行;真正的空行("one\n\n")才计一行
    tool = create_read_tool(tmp_path)
    (tmp_path / "one.txt").write_text("one\n")
    r = run(tool, {"path": "one.txt", "start_line": 1})
    assert r.output["text"] == "one"
    assert r.evidence["line_count"] == 1
    assert r.evidence["next_start_line"] is None
    (tmp_path / "blank.txt").write_text("one\n\n")
    r = run(tool, {"path": "blank.txt", "start_line": 1})
    assert r.output["text"] == "one\n"
    assert r.evidence["line_count"] == 2


def test_read_lines_beyond_eof_is_empty_result(tmp_path: Path) -> None:
    # 超界不是错误:空内容 + next_start_line=None
    (tmp_path / "f.txt").write_text("one\ntwo\n")
    r = run(create_read_tool(tmp_path), {"path": "f.txt", "start_line": 9, "max_lines": 3})
    assert r.status is ResultStatus.OK
    assert not (r.error is not None)
    assert r.output["text"] == ""
    assert r.evidence["line_count"] == 0
    assert r.evidence["end_line"] is None
    assert r.evidence["next_start_line"] is None
    assert not r.output["truncated"]


def test_read_lines_multibyte_utf8_no_replacement_char(tmp_path: Path) -> None:
    # 每行含 3 字节汉字;行边界翻页不得产生 U+FFFD
    expected = [f"第{i}行中文内容" for i in range(1, 31)]
    (tmp_path / "cn.txt").write_text("\n".join(expected) + "\n", encoding="utf-8")
    tool = create_read_tool(tmp_path)
    r = run(tool, {"path": "cn.txt", "start_line": 5, "max_lines": 10})
    assert "�" not in r.output["text"]
    assert r.output["text"].split("\n") == expected[4:14]
    assert r.evidence["next_start_line"] == 15
    # 续页同样不产生替换字符
    nxt = run(tool, {"path": "cn.txt", "start_line": 15, "max_lines": 10})
    assert "�" not in nxt.output["text"]
    assert nxt.output["text"].split("\n") == expected[14:24]


def test_read_lines_binary_file_is_result(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02\xff" * 16)
    r = run(create_read_tool(tmp_path), {"path": "blob.bin", "start_line": 1})
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "binary_file"
    assert r.evidence["size_bytes"] == 64


def test_read_lines_huge_single_line_is_bounded(tmp_path: Path) -> None:
    # I-1:8MB 单行不得无界阻塞;页首超预算单行 → 有界预览 + 可见提示 + 游标前进。
    (tmp_path / "huge.txt").write_bytes(b"x" * 8_000_000 + b"\n")
    started = time.monotonic()
    r = run(create_read_tool(tmp_path), {"path": "huge.txt", "start_line": 1, "max_lines": 200})
    assert time.monotonic() - started < 3
    assert r.status is ResultStatus.OK
    assert not (
        r.output["truncated"] and r.evidence["next_start_line"] == r.evidence["start_line"] and r.output["text"] == ""
    )
    assert r.evidence["line_exceeds_budget"] is True
    assert r.evidence["line_count"] == 1
    assert r.evidence["next_start_line"] == 2
    assert r.output["truncated"]
    assert "�" not in r.output["text"]
    assert r.output["text"].startswith("x")
    assert "line exceeds the line-mode byte budget" in r.output["text"]
    # 预览仍受页预算约束(提示行不计入预算)
    assert len(r.output["text"].encode("utf-8")) < 1_000_000 + 200


def test_read_lines_over_budget_line_advances_cursor(tmp_path: Path) -> None:
    # 复审 fix round 2:超预算单行不是无前进死路——游标推进后同一文件能继续读
    (tmp_path / "f.txt").write_bytes(b"y" * 2_000_000 + b"\nsecond\n")
    tool = create_read_tool(tmp_path)
    first = run(tool, {"path": "f.txt", "start_line": 1, "max_lines": 200})
    assert first.evidence["line_exceeds_budget"] is True
    start = first.evidence["start_line"]
    next_start = first.evidence["next_start_line"]
    assert next_start == start + 1  # 游标真的前进,不是自循环
    assert not (first.output["truncated"] and next_start == start and first.output["text"] == "")
    second = run(tool, {"path": "f.txt", "start_line": next_start, "max_lines": 200})
    assert second.output["text"] == "second"
    assert second.evidence["line_exceeds_budget"] is False
    assert second.evidence["next_start_line"] is None
    assert not second.output["truncated"]


def test_read_lines_million_line_file_is_bounded(tmp_path: Path) -> None:
    (tmp_path / "many.txt").write_text("x\n" * 1_000_000)
    started = time.monotonic()
    r = run(create_read_tool(tmp_path), {"path": "many.txt", "start_line": 1, "max_lines": 200})
    assert time.monotonic() - started < 3
    assert r.evidence["line_count"] == 200
    assert r.evidence["next_start_line"] == 201
    assert r.output["truncated"]
    # 翻到文件尾部附近也不得无界阻塞
    started = time.monotonic()
    tail = run(create_read_tool(tmp_path), {"path": "many.txt", "start_line": 999_900, "max_lines": 200})
    assert time.monotonic() - started < 3
    assert tail.evidence["line_count"] == 101
    assert tail.evidence["next_start_line"] is None
    assert not tail.output["truncated"]


def test_read_lines_byte_budget_stops_on_whole_line(tmp_path: Path) -> None:
    # 内部字节预算与 max_lines 同时生效:在整行边界收口,给出可续读的 next_start_line
    (tmp_path / "wide.txt").write_text(("a" * 1_000 + "\n") * 1_200)
    r = run(create_read_tool(tmp_path), {"path": "wide.txt", "start_line": 1, "max_lines": 2_000})
    assert r.status is ResultStatus.OK
    assert r.output["truncated"]
    line_count = r.evidence["line_count"]
    assert 0 < line_count < 1_200
    assert len(r.output["text"].encode("utf-8")) <= 1_000_000
    assert r.evidence["next_start_line"] == line_count + 1
    # 续页从收口处继续,不丢行也不重复
    nxt = run(
        create_read_tool(tmp_path),
        {"path": "wide.txt", "start_line": r.evidence["next_start_line"], "max_lines": 2_000},
    )
    assert nxt.output["text"].split("\n")[0] == "a" * 1_000


def test_read_rejects_mixed_line_and_byte_modes(tmp_path: Path) -> None:
    # 行/字节模式互斥:同时给 → 校验错误(管道归 invalid_input)
    tool = create_read_tool(tmp_path)
    with pytest.raises(ToolValidationError):
        tool.validate_input({"path": "f.txt", "start_line": 1, "offset": 0})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"path": "f.txt", "max_lines": 2, "max_bytes": 10})
    # 单一模式仍然合法
    tool.validate_input({"path": "f.txt", "start_line": 1})
    tool.validate_input({"path": "f.txt", "offset": 0})
    tool.validate_input({"path": "f.txt", "max_bytes": 10})


def test_read_lines_schema_bounds(tmp_path: Path) -> None:
    tool = create_read_tool(tmp_path)
    with pytest.raises(ToolValidationError):
        tool.validate_input({"path": "f.txt", "start_line": 0})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"path": "f.txt", "max_lines": 0})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"path": "f.txt", "max_lines": 2_001})


# ---------------------------------------------------------------------------
# list_files
# ---------------------------------------------------------------------------


def test_list_files_deterministic_sorted_entries(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("xy")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "inner.txt").write_text("z")
    tool = create_list_files_tool(tmp_path)
    r = run(tool, {"path": "."})
    assert r.status is ResultStatus.OK
    parsed = []
    for line in r.output["text"].split("\n"):
        kind, size, relative = line.split("\t")
        assert kind in {"d", "f", "l"}
        assert int(size) >= 0
        parsed.append((kind, relative))
    # 每层按名字排序 + 前序深搜,目录列出并进入
    assert parsed == [("d", "a"), ("f", "a/inner.txt"), ("f", "b.txt")]
    assert not r.evidence["truncated"]
    assert r.evidence["next_cursor"] is None
    # 同一输入两次调用输出逐字节相同
    assert run(tool, {"path": "."}).output["text"] == r.output["text"]


def test_list_files_truncated_at_max_entries(tmp_path: Path) -> None:
    for name in ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt"):
        (tmp_path / name).write_text(name)
    r = run(create_list_files_tool(tmp_path), {"max_entries": 3})
    relative = [line.split("\t")[2] for line in r.output["text"].split("\n")]
    assert relative == ["a.txt", "b.txt", "c.txt"]
    assert r.evidence["truncated"] is True
    assert r.evidence["next_cursor"] == "d.txt"


def test_list_files_skips_floor_subtrees(tmp_path: Path) -> None:
    # .git/.praxis/.agent_memory 子树跳过(由 FLOOR_ENTRIES 派生)
    for name in (".git", ".praxis", ".agent_memory"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "inside.txt").write_text("x")
    (tmp_path / "keep.txt").write_text("k")
    r = run(create_list_files_tool(tmp_path), {"path": ".", "include_hidden": True})
    relative = [line.split("\t")[2] for line in r.output["text"].split("\n")]
    assert relative == ["keep.txt"]


def test_list_files_floor_match_is_casefolded(tmp_path: Path) -> None:
    # 地板名匹配与 floor_reason 一致:NFC + casefold(单独目录,避开大小写不敏感 FS 冲突)
    (tmp_path / ".GIT").mkdir()
    (tmp_path / ".GIT" / "inside.txt").write_text("x")
    (tmp_path / "keep.txt").write_text("k")
    r = run(create_list_files_tool(tmp_path), {"path": ".", "include_hidden": True})
    relative = [line.split("\t")[2] for line in r.output["text"].split("\n")]
    assert relative == ["keep.txt"]


def test_list_files_skips_nested_floor_subtree(tmp_path: Path) -> None:
    # 地板目录的子条目同样跳过(不只是工作区顶层)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / ".git").mkdir()
    (tmp_path / "sub" / ".git" / "config").write_text("x")
    (tmp_path / "sub" / "keep.txt").write_text("k")
    r = run(create_list_files_tool(tmp_path), {"path": ".", "include_hidden": True})
    relative = [line.split("\t")[2] for line in r.output["text"].split("\n")]
    assert relative == ["sub", "sub/keep.txt"]


def test_list_files_unreadable_directory_is_fail_open(tmp_path: Path) -> None:
    # 读路径对畸形输入是结果不是异常:不可读子树跳过,其余照常列出
    (tmp_path / "ok.txt").write_text("x")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "secret.txt").write_text("s")
    os.chmod(blocked, 0)
    try:
        if os.access(blocked, os.R_OK):
            pytest.skip("permission bits not enforced for this user")
        r = run(create_list_files_tool(tmp_path), {"path": "."})
        assert r.status is ResultStatus.OK
        relative = [line.split("\t")[2] for line in r.output["text"].split("\n")]
        assert "blocked" in relative
        assert "blocked/secret.txt" not in relative
        assert "ok.txt" in relative
    finally:
        os.chmod(blocked, 0o755)


def test_list_files_rejects_empty_path(tmp_path: Path) -> None:
    with pytest.raises(ToolValidationError):
        create_list_files_tool(tmp_path).validate_input({"path": ""})


def test_list_files_include_hidden_controls_dotfiles(tmp_path: Path) -> None:
    (tmp_path / ".secret").write_text("s")
    (tmp_path / "visible.txt").write_text("v")
    tool = create_list_files_tool(tmp_path)
    hidden_off = [line.split("\t")[2] for line in run(tool, {"path": "."}).output["text"].split("\n")]
    assert hidden_off == ["visible.txt"]
    hidden_on = [
        line.split("\t")[2] for line in run(tool, {"path": ".", "include_hidden": True}).output["text"].split("\n")
    ]
    assert hidden_on == [".secret", "visible.txt"]


def test_list_files_lists_symlinks_without_following(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "inner").mkdir()
    (workspace / "inner" / "f.txt").write_text("x")
    (workspace / "escape").symlink_to(outside)
    (workspace / "inside_link").symlink_to(workspace / "inner")
    (workspace / "file_link").symlink_to(workspace / "inner" / "f.txt")

    r = run(create_list_files_tool(workspace), {"path": "."})
    lines = [line.split("\t") for line in r.output["text"].split("\n")]
    by_path = {relative: kind for kind, _size, relative in lines}
    # 符号链接一律按 l 列出,指向工作区外也只列出不进入
    assert by_path["escape"] == "l"
    assert by_path["inside_link"] == "l"
    assert by_path["file_link"] == "l"
    # 不跟随任何 symlink:不得出现 link/ 下的子条目
    assert sorted(by_path) == ["escape", "file_link", "inner", "inner/f.txt", "inside_link"]


def test_list_files_missing_directory_is_result(tmp_path: Path) -> None:
    r = run(create_list_files_tool(tmp_path), {"path": "nope"})
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "not_found"
    assert r.evidence["truncated"] is False


def test_list_files_file_target_is_result(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x")
    r = run(create_list_files_tool(tmp_path), {"path": "f.txt"})
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "not_found"


def test_list_files_rejects_escape_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tool = create_list_files_tool(workspace)
    with pytest.raises(ToolValidationError):
        run(tool, {"path": "../outside"})
    with pytest.raises(ToolValidationError):
        tool.resolve_use({"path": "../outside"})


def test_read_target_retains_requested_path_and_canonical_target(workspace: Path) -> None:
    canonical = workspace / "document.txt"
    canonical.write_text("fixture", encoding="utf-8")
    alias = workspace / "alias.txt"
    alias.symlink_to(canonical)

    target, = create_read_tool(workspace).resolve_use({"path": alias.name}).targets
    assert target.value == str(canonical.resolve())
    assert target.policy_paths() == (str(workspace.resolve() / alias.name), str(canonical.resolve()))


def test_list_files_policy_and_resolve_use(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "sub").mkdir()
    tool = create_list_files_tool(workspace)
    assert tool.definition.name == "list_files"
    assert tool.static_effects == frozenset({ToolEffect.READ_WORKSPACE})
    assert tool.idempotent and tool.concurrency_safe
    assert tool.cancellation_mode is CancellationMode.COOPERATIVE
    assert tool.interrupt_behavior is InterruptBehavior.CANCEL
    assert tool.timeout_seconds == 15
    assert tool.max_model_output_bytes == 200_000
    # 默认 "." 合法:target 就是工作区根(目录清单允许根,读文件不允许)
    root_use = tool.resolve_use({})
    assert root_use.effects == frozenset({ToolEffect.READ_WORKSPACE})
    assert root_use.targets[0].value == str(workspace.resolve())
    sub_use = tool.resolve_use({"path": "sub"})
    assert sub_use.targets[0].value == str((workspace / "sub").resolve())


def test_list_files_max_entries_schema_bounds(tmp_path: Path) -> None:
    tool = create_list_files_tool(tmp_path)
    with pytest.raises(ToolValidationError):
        tool.validate_input({"max_entries": 0})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"max_entries": 2_001})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"path": "x" * 4_097})
    tool.validate_input({"max_entries": 2_000})


def test_read_and_write_still_shared_workspace_guards(tmp_path: Path) -> None:
    # 围栏回归:allow_root 只为 list_files 开口,read/write 仍拒绝越界与工作区根
    (tmp_path / "f.txt").write_text("x")
    with pytest.raises(ToolValidationError):
        run(create_read_tool(tmp_path), {"path": "../escape"})
    with pytest.raises(ToolValidationError):
        run(create_write_tool(tmp_path), {"path": "../escape", "content": "x"})
    with pytest.raises(ToolValidationError):
        run(create_read_tool(tmp_path), {"path": "."})
    with pytest.raises(ToolValidationError):
        run(create_write_tool(tmp_path), {"path": ".", "content": "x"})


# ---------------------------------------------------------------------------
# search_text(Task 11:打包 ripgrep + 隔离 worker)
# ---------------------------------------------------------------------------


def test_search_finds_literal_and_regex(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("a.b literal\naxb regex\n", encoding="utf-8")
    tool = create_search_text_tool(tmp_path)
    literal = run(tool, {"pattern": "a.b", "regex": False})
    assert literal.status is ResultStatus.OK
    assert "f.txt:1: a.b literal" in literal.output["text"]
    assert "f.txt:2: axb regex" not in literal.output["text"]
    regex = run(tool, {"pattern": "a.b", "regex": True})
    assert "f.txt:1: a.b literal" in regex.output["text"]
    assert "f.txt:2: axb regex" in regex.output["text"]


@pytest.mark.parametrize("context_lines,max_results", [(1, 1), (1.0, 1), (1, 1.0)])
def test_context_lines_and_max_results(
    tmp_path: Path, context_lines: int | float, max_results: int | float,
) -> None:
    (tmp_path / "f.txt").write_text(
        "one\nMATCH-a\ntwo\nthree\nMATCH-b\nfour\n", encoding="utf-8"
    )
    r = run(
        create_search_text_tool(tmp_path),
        {"pattern": "MATCH", "context_lines": context_lines, "max_results": max_results},
    )
    assert r.status is ResultStatus.OK
    # 上下文行以 "- " 前缀;匹配行是 "<相对路径>:<行号>: <行内容>"
    assert r.output["text"] == "- one\nf.txt:2: MATCH-a\n- two"
    assert r.evidence["total_matches"] == 1
    assert r.output["truncated"]


def test_line_char_cap_marks_truncated(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x" * 600 + " needle\n", encoding="utf-8")
    r = run(create_search_text_tool(tmp_path), {"pattern": "needle"})
    assert r.status is ResultStatus.OK
    assert r.output["truncated"]
    assert r.evidence["truncated"] is True
    assert r.output["text"] == "f.txt:1: " + "x" * LIMITS["max_line_chars"]


def test_symlink_and_agent_memory_skipped(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "o.txt").write_text("needle outside", encoding="utf-8")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "real.txt").write_text("needle real", encoding="utf-8")
    (workspace / "link.txt").symlink_to(outside / "o.txt")
    (workspace / "link_dir").symlink_to(outside)
    (workspace / ".agent_memory").mkdir()
    (workspace / ".agent_memory" / "secret.txt").write_text("needle memory", encoding="utf-8")

    r = run(create_search_text_tool(workspace), {"pattern": "needle"})
    assert "needle real" in r.output["text"]
    assert "outside" not in r.output["text"]
    assert "memory" not in r.output["text"]
    assert r.evidence["total_matches"] == 1


def test_backend_missing_error_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> Path:
        raise FileNotFoundError("no packaged rg")

    monkeypatch.setattr(search_module, "rg_path", missing)
    r = run(create_search_text_tool(tmp_path), {"pattern": "x"})
    assert r.status is ResultStatus.ERROR
    assert r.error is not None
    assert r.error.code == "search_backend_unavailable"


def test_search_refuses_to_spawn_without_sandbox(tmp_path: Path) -> None:
    """S-1 静态断言:没有已编译 argv_prefix 时绝不裸跑宿主解释器。

    行为面断言(比 AST 匹配更稳):``exec_ctx.sandbox is None`` → 直接
    ``search_backend_unavailable``,不发生任何子进程。
    """
    (tmp_path / "f.txt").write_text("needle\n", encoding="utf-8")
    r = asyncio.run(
        create_search_text_tool(tmp_path).run({"pattern": "needle"}, ToolExecContext())
    )
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "search_backend_unavailable"
    assert "sandbox" in r.error.message

    # 源码面:唯一 spawn 点必须展开编译出的 argv_prefix(防止回归成裸 sys.executable)。
    source = Path(search_module.__file__).read_text(encoding="utf-8")
    assert "create_subprocess_exec(" in source
    spawn = source.split("create_subprocess_exec(", 1)[1][:200]
    assert "*spec.argv_prefix" in spawn


def test_search_and_list_files_hide_private_dir_inside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-2:PRAXIS_CONFIG_DIR 落在工作区内时,目录级遍历也不得泄密。"""
    private = tmp_path / "hostcfg"
    private.mkdir()
    (private / "credentials").write_text("TOP-SECRET-TOKEN\n", encoding="utf-8")
    (tmp_path / "public.txt").write_text("public needle\n", encoding="utf-8")
    monkeypatch.setenv("PRAXIS_CONFIG_DIR", str(private))

    searched = run(create_search_text_tool(tmp_path), {"pattern": "TOP-SECRET-TOKEN"})
    assert searched.status is ResultStatus.OK
    assert "TOP-SECRET-TOKEN" not in searched.output["text"]
    assert searched.evidence["skipped_denied"] >= 1

    listed = run(create_list_files_tool(tmp_path), {"path": ".", "include_hidden": True})
    assert listed.status is ResultStatus.OK
    assert "hostcfg" not in listed.output["text"]
    assert "public.txt" in listed.output["text"]  # 阳性对照:正常条目仍可见


@pytest.mark.parametrize("aliased", [False, True])
def test_worker_isolated_env_and_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, aliased: bool) -> None:
    # worker 必须经沙箱前缀 + -I + child_env + cwd="/" + 独立进程组:不继承宿主 PYTHONPATH。
    (tmp_path / "f.txt").write_text("needle\n", encoding="utf-8")
    captured: dict[str, Any] = {}
    real = asyncio.create_subprocess_exec
    interpreter = Path(sys.executable)
    if aliased:
        alias = tmp_path / "python-bin-alias"
        alias.symlink_to(interpreter.parent, target_is_directory=True)
        monkeypatch.setattr(sys, "executable", str(alias / interpreter.name))

    async def spy(*args: Any, **kwargs: Any) -> Any:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return await real(*args, **kwargs)

    monkeypatch.setenv("PYTHONPATH", "/tmp/host-only-path")
    monkeypatch.setattr(search_module.asyncio, "create_subprocess_exec", spy)
    r = run(create_search_text_tool(tmp_path), {"pattern": "needle"})
    assert r.status is ResultStatus.OK
    args = captured["args"]
    # S-1:已编译沙箱前缀在真实命令之前(fake spec 用 identity `env` 前缀)。
    assert args[0] == "/usr/bin/env"
    assert args[1] == str(interpreter.parent.resolve() / interpreter.name)
    assert args[2:5] == ("-I", "-B", "-c")
    env = captured["kwargs"]["env"]
    # child_env 唯一构造:固定 PATH、HOME/TMPDIR 指向 scratch,不继承宿主 env。
    assert "PYTHONPATH" not in env
    scratch = os.path.realpath(tempfile.gettempdir())
    assert env["HOME"] == scratch and env["TMPDIR"] == scratch
    assert env["PATH"].split(os.pathsep)[0] == os.path.join(
        os.path.realpath(tmp_path), ".venv", "bin"
    )
    assert captured["kwargs"]["cwd"] == "/"
    assert captured["kwargs"]["start_new_session"] is True


def test_invalid_regex_goes_to_metadata_not_content(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("x\n", encoding="utf-8")
    r = run(create_search_text_tool(tmp_path), {"pattern": "(", "regex": True})
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    # rg 的 stderr 只进 metadata(前 2000 字符),模型可见内容保持简短
    stderr = r.evidence["stderr"]
    assert isinstance(stderr, str) and stderr
    assert len(stderr) <= 2_000
    assert "(" not in r.error.message


def test_search_metadata_limits_matrix(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("needle\n", encoding="utf-8")
    r = run(create_search_text_tool(tmp_path), {"pattern": "needle"})
    assert r.evidence["backend"] == "ripgrep-bin"
    assert dict(r.evidence["limits"]) == LIMITS
    assert set(LIMITS) == {
        "max_file_bytes",
        "max_total_bytes",
        "max_files",
        "max_output_bytes",
        "max_backend_bytes",
        "max_line_chars",
    }


def test_search_exact_file_reports_searched_file_path(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("needle\n", encoding="utf-8")
    r = run(create_search_text_tool(tmp_path), {"pattern": "needle", "path": "f.txt"})
    assert r.evidence["searched_file_path"] == "f.txt"


def test_search_policy_and_resolve_use(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tool = create_search_text_tool(workspace)
    assert tool.definition.name == "search_text"
    assert tool.static_effects == frozenset(
        {ToolEffect.READ_WORKSPACE, ToolEffect.EXECUTE_PROCESS}
    )
    assert tool.idempotent and tool.concurrency_safe
    assert tool.cancellation_mode is CancellationMode.COOPERATIVE
    assert tool.interrupt_behavior is InterruptBehavior.CANCEL
    assert tool.timeout_seconds == 15
    assert tool.max_model_output_bytes == 2_000_000
    root_use = tool.resolve_use({})
    assert root_use.effects == frozenset(
        {ToolEffect.READ_WORKSPACE, ToolEffect.EXECUTE_PROCESS}
    )
    assert root_use.targets[0].value == str(workspace.resolve())
    sub = workspace / "sub"
    sub.mkdir()
    assert tool.resolve_use({"path": "sub"}).targets[0].value == str(sub.resolve())


def test_search_schema_bounds(tmp_path: Path) -> None:
    tool = create_search_text_tool(tmp_path)
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": ""})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x" * 2_001})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x", "context_lines": 51})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x", "max_results": 0})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x", "max_results": 201})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x", "glob": "g" * 513})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x", "path": "p" * 4_097})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"pattern": "x", "regex": "yes"})
    tool.validate_input({"pattern": "x", "regex": None, "context_lines": 50, "max_results": 200})


def test_search_rejects_escape_path(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    with pytest.raises(ToolValidationError):
        run(create_search_text_tool(workspace), {"pattern": "x", "path": "../outside"})


# ---------------------------------------------------------------------------
# R-T11-2:目录型读取工具逐条目执行 deny(decide 仍是唯一裁决函数)
# ---------------------------------------------------------------------------


def test_search_skips_denied_file(tmp_path: Path) -> None:
    (tmp_path / "public.txt").write_text("needle public", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("needle secret", encoding="utf-8")
    ctx = _permission_ctx(tmp_path, PathRule(path="secret.txt", access="deny"))
    r = run_with(
        create_search_text_tool(tmp_path),
        {"pattern": "needle"},
        _fake_sandbox(ctx),
    )
    assert "needle public" in r.output["text"]
    assert "needle secret" not in r.output["text"]
    assert r.evidence["skipped_denied"] >= 1


def test_list_files_denied_subtree_is_invisible(tmp_path: Path) -> None:
    private = tmp_path / "private"
    private.mkdir()
    (private / "secret.txt").write_text("s", encoding="utf-8")
    (tmp_path / "public.txt").write_text("p", encoding="utf-8")
    ctx = _permission_ctx(tmp_path, PathRule(path="private", access="deny"))
    r = run_with(
        create_list_files_tool(tmp_path),
        {"path": "."},
        ToolExecContext(permissions=ctx),
    )
    relative = [line.split("\t")[2] for line in r.output["text"].split("\n")]
    assert relative == ["public.txt"]


def test_denied_file_does_not_leak_and_decide_stays_denied(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    (tmp_path / "public.txt").write_text("public", encoding="utf-8")
    ctx = _permission_ctx(tmp_path, PathRule(path="secret.txt", access="deny"))
    exec_ctx = _fake_sandbox(ctx)

    # 执行侧:目录级搜索把 denied 文件排除,内容原文不泄露
    searched = run_with(
        create_search_text_tool(tmp_path), {"pattern": "TOPSECRET"}, exec_ctx
    )
    assert "TOPSECRET" not in searched.output["text"]
    assert searched.evidence["skipped_denied"] >= 1

    # decide 仍是唯一裁决函数:read/search 的精确 target 都被 denied——
    # 执行侧过滤没有、也不能把决策翻成 allow。
    read_tool = create_read_tool(tmp_path)
    search_tool = create_search_text_tool(tmp_path)
    assert permission.decide(read_tool, read_tool.resolve_use({"path": "secret.txt"}), ctx).is_deny
    assert permission.decide(search_tool, search_tool.resolve_use({"path": "secret.txt"}), ctx).is_deny

    # 过滤复用同一份规则代数(不是第二套合并器)
    resolved = resolve_policy(ctx.policy, tmp_path)
    assert path_access(resolved, tmp_path / "secret.txt", write=False) is False


def test_pipeline_forwards_permissions_to_search(
    store: Any, bus: Any, workspace: Path
) -> None:
    # R-T11-2 接线:execute 必须把 ctx.permissions 放进 ToolExecContext,
    # 否则目录级搜索在真实管道里仍会读穿 deny 子路径。
    (workspace / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    (workspace / "public.txt").write_text("needle public", encoding="utf-8")
    policy = PermissionPolicy(
        filesystem=(PathRule(path="secret.txt", access="deny"),),
        # EXECUTE_PROCESS 的 command-network 闸:默认 ask 会先于 floor/allow,
        # 本用例只验证执行侧逐条目过滤,因此显式 allow。
        network=NetworkPolicy(decision="allow"),
    )
    permissions = PermissionContext(
        workspace=str(workspace),
        policy=policy,
        mode="on-request",
        # S-1:EXECUTE_PROCESS 的 decide 第 7 步要求沙箱可用(fake availability)。
        sandbox=SandboxAvailability(backend="seatbelt", available=True),
    )
    created = create_turn(store, turn_id="turn-search", thread_id="thread-search", binding={})
    ctx = ExecCtx(
        store=store,
        bus=bus,
        workspace=workspace,
        tools={"search_text": create_search_text_tool(workspace)},
        permissions=permissions,
        turn_id=created.turn_id,
        thread_id=created.thread_id,
        policy_revision=policy.revision,
        # S-1:search_text 是 EXECUTE_PROCESS;此用例验证权限转发,用 identity
        # 前缀模拟管道已编译沙箱(真实 seatbelt 强制在 acceptance/S-1 用例)。
        compile_sandbox=lambda _permissions, _use, _root: SandboxSpec(
            backend="seatbelt",
            argv_prefix=("/usr/bin/env",),
            scratch_dir=tempfile.gettempdir(),
        ),
    )
    result = asyncio.run(
        dispatch(
            ToolCall(
                call_id="c1",
                name="search_text",
                input={"pattern": "TOPSECRET"},
            ),
            ctx,
        )
    )
    assert result.status is ResultStatus.OK
    assert "TOPSECRET" not in result.output["text"]
    assert result.evidence["skipped_denied"] >= 1


# ---------------------------------------------------------------------------
# 复审补齐:覆盖层(I-1)、空结果、.agent_memory 语义、worker 进程组回收
# ---------------------------------------------------------------------------


def _script_call(call_id: str, name: str, arguments: dict[str, object] | None = None) -> ModelResponse:
    return ModelResponse(
        content="",
        tool_calls=(ToolCall(call_id=call_id, name=name, input=arguments or {}),),
        usage=Usage(0, 0),
        finish_reason="tool_calls",
    )


def _script_stop(text: str) -> ModelResponse:
    return ModelResponse(content=text, tool_calls=(), usage=Usage(0, 0), finish_reason="stop")


def _tool_result_for(session: Any, call_id: str) -> Any:
    matches = [
        item
        for item in session.items()
        if item.kind == ItemKind.TOOL_RESULT and item.payload.get("call_id") == call_id
    ]
    assert matches, f"no tool_result for {call_id!r}"
    return matches[-1]


def _result_text(item: Any) -> str:
    return item.payload["output"]["text"]


def test_search_no_match_returns_empty_ok(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_text("hello world\n", encoding="utf-8")
    r = run(create_search_text_tool(tmp_path), {"pattern": "absent-token"})
    assert r.status is ResultStatus.OK
    assert r.output["text"] == ""
    assert r.evidence["total_matches"] == 0
    assert r.evidence["truncated"] is False
    assert r.evidence["skipped_denied"] == 0
    assert not r.output["truncated"]


@pytest.mark.parametrize("layer", ("session_rules", "once_rules"))
def test_custom_overlay_deny_hides_secret(tmp_path: Path, layer: str) -> None:
    # 直构 PermissionContext 的覆盖层形状(test_permission_pipeline.py:200):
    # decide 会 deny 精确 target,目录级搜索也必须把该文件排除。
    (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    (tmp_path / "public.txt").write_text("public needle", encoding="utf-8")
    ctx = _permission_ctx(tmp_path)
    ctx = replace(ctx, **{layer: (PathRule(path="secret.txt", access="deny"),)})
    r = run_with(
        create_search_text_tool(tmp_path),
        {"pattern": "TOPSECRET"},
        _fake_sandbox(ctx),
    )
    assert "TOPSECRET" not in r.output["text"]
    assert r.evidence["skipped_denied"] >= 1


def test_once_update_deny_applies_to_search(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 真 Session.update_permission(destination="once"):once 覆盖层是 deny 进入
    # 目录过滤的唯一通道(apply_update 不把它折进 policy)。
    # S-1:search_text 现在走 EXECUTE_PROCESS 裁决;用 fake availability + identity
    # 沙箱前缀把本用例限定在"权限覆盖层进入目录过滤"这一点上(network allow
    # 避免默认 command-network ask 主导决策)。
    (workspace / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    (workspace / "public.txt").write_text("public needle", encoding="utf-8")
    monkeypatch.setattr(
        composition, "probe_backend", lambda: SandboxAvailability(backend="seatbelt", available=True)
    )
    monkeypatch.setattr(
        composition,
        "compile_sandbox",
        lambda *args, **kwargs: SandboxSpec(
            backend="seatbelt",
            argv_prefix=("/usr/bin/env",),
            scratch_dir=tempfile.gettempdir(),
        ),
    )
    monkeypatch.setattr(composition, "finalize_sandbox", lambda *args: None)
    session = open_session(
        workspace,
        ScriptedAdapter(
            [_script_call("c1", "search_text", {"pattern": "TOPSECRET"}), _script_stop("done")]
        ),
        policy=PermissionPolicy(network=NetworkPolicy(decision="allow")),
    )
    try:
        session.update_permission(
            PermissionUpdate(rule=PathRule(path="secret.txt", access="deny"), destination="once")
        )
        asyncio.run(session.submit("find the token"))
        item = _tool_result_for(session, "c1")
        assert "TOPSECRET" not in _result_text(item)
        assert item.payload["evidence"]["skipped_denied"] >= 1
    finally:
        session.close()


def test_agent_memory_target_is_invalid_input(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    (workspace / ".agent_memory").mkdir(parents=True)
    (workspace / ".agent_memory" / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    r = run(
        create_search_text_tool(workspace),
        {"pattern": "TOPSECRET", "path": ".agent_memory"},
    )
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "agent memory is not searchable" in r.error.message


def _spawn_sleeping_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[list[int], Path]:
    """把 worker bootstrap 换成"再生一个孙进程 + 记录 pid"再 sleep。

    孙进程留在 worker 的进程组里:若 ``_stop_worker`` 从杀组退化为杀单进程,
    孙进程仍活着,``killpg(pgid, 0)`` 探针会失败。
    """
    (tmp_path / "f.txt").write_text("needle\n", encoding="utf-8")
    pids: list[int] = []
    real = asyncio.create_subprocess_exec

    async def spy(*args: Any, **kwargs: Any) -> Any:
        proc = await real(*args, **kwargs)
        pids.append(proc.pid)
        return proc

    monkeypatch.setattr(search_module.asyncio, "create_subprocess_exec", spy)
    grandchild_pidfile = tmp_path / "grandchild.pid"
    bootstrap = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open({str(grandchild_pidfile)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    monkeypatch.setattr(search_module, "_bootstrap", lambda: bootstrap)
    return pids, grandchild_pidfile


def _read_grandchild_pid(pidfile: Path, budget: float = 6.0) -> int:
    deadline = time.monotonic() + budget
    while not pidfile.exists():
        assert time.monotonic() < deadline, "worker never spawned its grandchild"
        time.sleep(0.01)
    return int(pidfile.read_text().strip())


def _assert_pid_dead(pid: int, budget: float = 6.0) -> None:
    deadline = time.monotonic() + budget
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        assert time.monotonic() < deadline, f"worker pid {pid} survived; expected group kill"
        time.sleep(0.05)


def _assert_group_dead(pgid: int, budget: float = 6.0) -> None:
    """进程组内已无成员:杀单进程而非整组的实现会在这里失败。"""
    deadline = time.monotonic() + budget
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        assert time.monotonic() < deadline, f"process group {pgid} survived; expected group kill"
        time.sleep(0.05)


def test_worker_process_group_killed_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids, grandchild_pidfile = _spawn_sleeping_worker(monkeypatch, tmp_path)

    async def scenario() -> None:
        tool = create_search_text_tool(tmp_path)
        task = asyncio.create_task(tool.run({"pattern": "needle"}, _fake_sandbox()))
        deadline = time.monotonic() + 6.0
        while not pids or not grandchild_pidfile.exists():
            assert time.monotonic() < deadline, "worker never spawned its grandchild"
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert pids
    grandchild = _read_grandchild_pid(grandchild_pidfile)
    _assert_group_dead(pids[0])
    _assert_pid_dead(grandchild)


def test_worker_process_group_killed_on_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids, grandchild_pidfile = _spawn_sleeping_worker(monkeypatch, tmp_path)
    monkeypatch.setattr(search_module, "_WORKER_TIMEOUT_SECONDS", 1.0)
    r = run(create_search_text_tool(tmp_path), {"pattern": "needle"})
    assert r.status is ResultStatus.TIMEOUT
    assert r.error.code == "timeout"
    assert pids
    grandchild = _read_grandchild_pid(grandchild_pidfile)
    _assert_group_dead(pids[0])
    _assert_pid_dead(grandchild)


@pytest.mark.parametrize(
    "args",
    [
        {"offset": 2.0, "max_bytes": 2.0},
        {"start_line": 2.0, "max_lines": 1.0},
    ],
)
def test_read_normalizes_integral_float_bounds(tmp_path: Path, args: dict[str, float]) -> None:
    (tmp_path / "data.txt").write_text("a\nb\nc\n")
    tool = create_read_tool(tmp_path)
    with_floats = run(tool, {"path": "data.txt", **args})
    with_ints = run(tool, {"path": "data.txt", **{name: int(value) for name, value in args.items()}})
    assert with_floats == with_ints


def test_list_files_normalizes_integral_float_limit(tmp_path: Path) -> None:
    (tmp_path / "one").touch()
    (tmp_path / "two").touch()
    tool = create_list_files_tool(tmp_path)
    assert type(tool.validate_input({"max_entries": 1.0})["max_entries"]) is int
    assert run(tool, {"max_entries": 1.0}) == run(tool, {"max_entries": 1})
    with pytest.raises(ToolValidationError):
        tool.validate_input({"max_entries": 1.5})


@pytest.mark.parametrize("tool_name", ["write", "apply_patch"])
def test_delivery_writer_rejects_stale_preimage(tmp_path: Path, tool_name: str) -> None:
    import hashlib

    from praxis.tools.builtins.patch import create_apply_patch_tool

    target = tmp_path / "note.txt"
    target.write_bytes(b"current\n")
    target.chmod(0o640)
    stale = hashlib.sha256(b"historical\n").hexdigest()
    context = ToolExecContext(workspace_preimages={str(target): (stale, 0o640)})
    if tool_name == "write":
        tool = create_write_tool(tmp_path)
        arguments = {"path": "note.txt", "content": "written"}
    else:
        tool = create_apply_patch_tool(tmp_path)
        arguments = {"patch": "*** Begin Patch\n*** Update File: note.txt\n@@\n-current\n+patched\n*** End Patch"}
    result = run_with(tool, arguments, context)
    assert result.status is ResultStatus.ERROR
    assert "preimage" in result.error.message
    assert target.read_bytes() == b"current\n"


@pytest.mark.parametrize("page", [{"offset": 1, "max_bytes": 2}, {"start_line": 2, "max_lines": 1}])
def test_delivery_read_and_write_share_raw_file_evidence(tmp_path: Path, page: dict[str, int]) -> None:
    import hashlib
    import stat

    target = tmp_path / "note.txt"
    original = b"first\r\nsecond\r\nthird\r\n"
    target.write_bytes(original)
    target.chmod(0o751)
    no_preimage = ToolExecContext(workspace_preimages={})
    writer = create_write_tool(tmp_path)
    write_args = {"path": "note.txt", "content": "written\n"}
    missing = run_with(writer, write_args, no_preimage)
    assert missing.error.code == "baseline_required"
    assert "preimage required" in missing.error.message
    assert target.read_bytes() == original

    read = run_with(create_read_tool(tmp_path), {"path": "note.txt", **page}, no_preimage)
    assert read.status is ResultStatus.OK and read.output["truncated"]
    before = {"sha256": hashlib.sha256(original).hexdigest(), "mode": 0o751}
    assert read.evidence["file_preimage"] == {"path": str(target), **before}
    result = run_with(writer, write_args, ToolExecContext(workspace_preimages={
        str(target): (before["sha256"], before["mode"]),
    }))
    assert result.status is ResultStatus.OK
    assert stat.S_IMODE(target.stat().st_mode) == 0o751
    assert result.evidence["file_changes"] == (
        {
            "path": str(target),
            "before": before,
            "after": {
                "sha256": hashlib.sha256(b"written\n").hexdigest(),
                "mode": stat.S_IMODE(target.stat().st_mode),
            },
        },
    )
    assert target.read_bytes() == b"written\n"


def test_directory_pages_resume_inclusive_and_recheck_visibility(tmp_path: Path) -> None:
    for name in ("a", "b with spaces", "c", "d"):
        (tmp_path / name).write_text(name)
    tool = create_list_files_tool(tmp_path)
    assert "cursor" in tool.definition.input_schema["properties"]
    first = run(tool, {"max_entries": 1})
    cursor = first.evidence["next_cursor"]
    second = run(tool, {"max_entries": 2, "cursor": cursor})
    assert [line.split("\t")[-1] for line in second.output["text"].splitlines()] == ["b with spaces", "c"]
    third = run(tool, {"cursor": second.evidence["next_cursor"]})
    assert third.output["text"].endswith("d") and not third.output["truncated"]
    (tmp_path / "b with spaces").unlink()
    assert run(tool, {"cursor": cursor}).error.code == "invalid_cursor"
    assert run(tool, {"cursor": "../outside"}).error.code == "invalid_cursor"


def test_search_matches_resume_across_files(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("hit 1\nhit 2\nhit 3\n")
    (tmp_path / "b").write_text("hit 4\nhit 5\n")
    tool = create_search_text_tool(tmp_path)
    assert "offset" in tool.definition.input_schema["properties"]
    args = {"pattern": "hit", "max_results": 2, "context_lines": 0}
    first = run(tool, args)
    second = run(tool, {**args, "offset": first.evidence["next_offset"]})
    third = run(tool, {**args, "offset": second.evidence["next_offset"]})
    assert [line[-1] for result in (first, second, third) for line in result.output["text"].splitlines()] == list(
        "12345"
    )
    assert third.evidence["next_offset"] is None and not third.output["truncated"]


def test_directory_cursor_cannot_resume_at_newly_denied_path(tmp_path: Path) -> None:
    (tmp_path / "a").touch()
    (tmp_path / "private").touch()
    tool = create_list_files_tool(tmp_path)
    cursor = run(tool, {"max_entries": 1}).evidence["next_cursor"]
    assert cursor == "private"
    permissions = _permission_ctx(tmp_path, PathRule(path="private", access="deny"))
    result = run_with(tool, {"cursor": cursor}, ToolExecContext(permissions=permissions))
    assert result.error.code == "invalid_cursor"
    assert "private" not in result.error.message
