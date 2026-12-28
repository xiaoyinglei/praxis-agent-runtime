"""Task 12/13 内置工具:inspect_data_file(本文件 Task 12 建,Task 13 追加 apply_patch)。

全部用例跑**真实解析**:xlsx/xlsm 用 openpyxl 现造,pdf 用 pymupdf 现造,
csv/tsv/json 直接写文本;不 mock openpyxl/fitz/csv。

R-T12-2 的核心回归:表头按 1-based ``start_row`` 直接定位,绝不叠加旧 B8 形态的
"header = row-1 又 skiprows=range(header)" 双重偏移。表头在第 1/3/5 行的
CSV 与工作表各有用例,列名逐字断言。

仓库无 pytest-asyncio:与 test_tools_files_search.py 同风格,asyncio.run 包装。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from praxis.core import permission
from praxis.core.pipeline import ExecCtx
from praxis.protocol.items import ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PermissionPolicy, ToolRule
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResultStatus,
    ToolEffect,
    ToolValidationError,
)
from praxis.store.turns import create_turn
from praxis.tools.builtins import data as data_module
from praxis.tools.builtins.data import _MAX_INSPECTABLE_BYTES, create_inspect_data_file_tool
from praxis.tools.builtins.patch import (
    AddFile,
    DeleteFile,
    UpdateFile,
    create_apply_patch_tool,
    parse_patch,
)
from tests.praxis.tool_facts import dispatch


def run(tool: Any, arguments: dict[str, Any]) -> Any:
    return asyncio.run(tool.run(arguments, ToolExecContext()))


def inspect(workspace: Path, name: str, **arguments: Any) -> Any:
    return run(create_inspect_data_file_tool(workspace), {"path": name, **arguments})


def make_workbook(path: Path, sheets: dict[str, list[list[Any]]]) -> None:
    from openpyxl import Workbook

    workbook = Workbook()
    workbook.remove(workbook.active)
    for title, rows in sheets.items():
        worksheet = workbook.create_sheet(title)
        for row_index, row in enumerate(rows, start=1):
            for column_index, value in enumerate(row, start=1):
                if value is not None:
                    worksheet.cell(row=row_index, column=column_index, value=value)
    workbook.save(path)


def make_pdf(path: Path, pages: int) -> None:
    import pymupdf

    document = pymupdf.open()
    for index in range(pages):
        page = document.new_page()
        page.insert_text((72, 72), f"page-{index + 1}-text")
    document.save(path)
    document.close()


# ---------------------------------------------------------------------------
# R-T12-2:表头按 1-based start_row 直接定位(不得双重偏移)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
@pytest.mark.parametrize("start", [1, 3, 5])
def test_source_row_is_one_based(tmp_path: Path, suffix: str, start: int) -> None:
    rows = [["noise"]] * (start - 1) + [["name", "age"], ["a", "1"], ["b", "2"]]
    path = tmp_path / ("t." + suffix)
    if suffix == "csv":
        path.write_text("".join(",".join(row) + "\n" for row in rows), encoding="utf-8")
    else:
        make_workbook(path, {"Data": rows})
    result = inspect(tmp_path, path.name, start_row=start)
    assert result.error is None
    assert not result.output["truncated"]
    (table,) = result.output["tables"]
    assert table["rows"] == (("name", "age"), ("a", "1"), ("b", "2"))
    assert (table["row_count"], table["column_count"]) == (len(rows), 2)


@pytest.mark.parametrize(
    ("height", "width", "second", "limits", "expected"),
    [
        (20, 2, 20, {}, [[("A", 10)], [("A", 10), ("B", 10)], [("B", 10)]]),
        (100, 20, 30, {"max_rows": 100, "max_columns": 20}, [[("A", 100)], [("B", 30)]]),
        (120, 20, 30, {"max_rows": 100, "max_columns": 20}, [[("A", 100)], [("A", 20), ("B", 30)]]),
        (120, 20, 5, {"max_rows": 100, "max_columns": 20}, [[("A", 100)], [("A", 20), ("B", 5)]]),
        (30, 100, 5, {"max_rows": 100, "max_columns": 100}, [[("A", 20)], [("A", 10), ("B", 5)]]),
    ],
)
def test_pages_cover_each_row_once_and_share_cell_budget(
    tmp_path: Path,
    height: int,
    width: int,
    second: int,
    limits: dict[str, int],
    expected: list[list[tuple[str, int]]],
) -> None:
    sheets = {
        name: [[f"{name}{i}:{j}" for j in range(width)] for i in range(count)]
        for name, count in (("A", height), ("B", second))
    }
    make_workbook(tmp_path / "t.xlsx", sheets)
    seen: dict[str, list[list[str]]] = {"A": [], "B": []}
    for page in expected:
        sheet = page[0][0]
        r = inspect(
            tmp_path,
            "t.xlsx",
            sheet_offset=list(sheets).index(sheet),
            start_row=len(seen[sheet]) + 1,
            max_characters=32000,
            **limits,
        )
        assert r.error is None
        tables = r.output["tables"]
        assert [(t["name"], len(t["rows"])) for t in tables] == page
        assert sum(len(row) for t in tables for row in t["rows"]) <= 2000
        for table in tables:
            key = table["name"]
            seen[key].extend(list(row) for row in table["rows"])
            if len(seen[key]) < len(sheets[key]):
                assert table is tables[-1]
                assert table["truncated_cells"] == ((len(seen[key]) + 1, 1),)
                assert table["row_count"] is None
            else:
                assert table["truncated_cells"] == ()
                assert table["row_count"] == len(sheets[key])
        assert r.output["truncated"] == (seen != sheets)
    assert seen == sheets


def test_column_truncated_table_owns_the_sheet_cursor(tmp_path: Path) -> None:
    make_workbook(tmp_path / "t.xlsx", {"A": [["a1"]], "B": [["b1", "b2"], ["b3", "b4"]], "C": [["c1"]]})
    first = inspect(tmp_path, "t.xlsx", max_columns=1).output
    assert first["truncated"]
    a, b = first["tables"]
    assert a["rows"] == (("a1",),)
    assert b["rows"] == (("b1",), ("b3",))
    assert b["truncated_cells"] == ((1, 2),)
    second = inspect(tmp_path, "t.xlsx", sheet_offset=1, start_column=2, max_columns=1).output
    b, c = second["tables"]
    assert b["rows"] == (("b2",), ("b4",))
    assert c["rows"] == (("c1",),)
    assert not second["truncated"]


def test_max_sheets_paging(tmp_path: Path) -> None:
    make_workbook(tmp_path / "t.xlsx", {k: [[k]] for k in "ABC"})
    first = inspect(tmp_path, "t.xlsx", max_sheets=2).output
    second = inspect(tmp_path, "t.xlsx", sheet_offset=2).output
    assert first["truncated"] and not second["truncated"]
    assert [t["name"] for t in first["tables"] + second["tables"]] == list("ABC")


def test_row_pagination_advances_without_gaps_or_repeats(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("".join(f"{i}\n" for i in range(1, 26)))
    seen = []
    for start in (1, 11, 21):
        page = inspect(tmp_path, "t.csv", start_row=start, max_rows=10).output
        (table,) = page["tables"]
        seen.extend(int(row[0]) for row in table["rows"])
        assert page["truncated"] == (start < 21)
        assert table["truncated_cells"] == (((start + 10, 1),) if start < 21 else ())
    assert seen == list(range(1, 26))


def test_start_row_beyond_eof_is_empty_result_not_error(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    r = inspect(tmp_path, "t.csv", start_row=9)
    assert r.error is None and not r.output["truncated"]
    (table,) = r.output["tables"]
    assert table["rows"] == ()
    assert table["row_count"] == 2 and table["column_count"] == 2


def test_long_cell_text_is_shortened_and_recorded(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("col\n" + "x" * 3000 + "\n")
    r = inspect(tmp_path, "t.csv")
    assert r.output["truncated"]
    (table,) = r.output["tables"]
    assert table["truncated_cells"] == ((2, 1),)
    assert table["rows"][1][0].endswith("…")


def test_column_pagination_reports_next_column(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("a,b,c,d\n1,2,3,4\n")
    first = inspect(tmp_path, "t.csv", max_columns=2).output
    second = inspect(tmp_path, "t.csv", start_column=3, max_columns=2).output
    assert first["truncated"] and not second["truncated"]
    assert first["tables"][0]["truncated_cells"] == ((1, 3),)
    assert first["tables"][0]["rows"] == (("a", "b"), ("1", "2"))
    assert second["tables"][0]["rows"] == (("c", "d"), ("3", "4"))


def test_parse_runs_in_thread_and_event_loop_stays_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "t.csv").write_text("name\nvalue\n", encoding="utf-8")
    real = data_module._inspect_data_file

    def slowed(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.4)
        return real(*args, **kwargs)

    monkeypatch.setattr(data_module, "_inspect_data_file", slowed)
    tool = create_inspect_data_file_tool(tmp_path)

    async def scenario() -> tuple[int, Any]:
        ticks = 0

        async def spinner() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(spinner())
        try:
            result = await tool.run({"path": "t.csv"}, ToolExecContext())
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return ticks, result

    ticks, result = asyncio.run(scenario())
    # 0.4s 的同步解析若占死循环,ticks 只能是 0;线程里跑则应 ~40 次
    assert ticks >= 10
    assert result.status is ResultStatus.OK


def test_tool_contract_declares_thread_limits(tmp_path: Path) -> None:
    tool = create_inspect_data_file_tool(tmp_path)
    assert tool.definition.name == "inspect_data_file"
    assert tool.interrupt_behavior is InterruptBehavior.FINISH_CURRENT
    assert tool.cancellation_mode is CancellationMode.COOPERATIVE
    assert tool.timeout_seconds == 60
    assert tool.max_model_output_bytes == 500_000
    assert tool.idempotent is True
    assert tool.concurrency_safe is True
    assert tool.static_effects == frozenset({ToolEffect.READ_WORKSPACE})
    # 线程不可杀的事实必须写进模型可见的工具描述
    assert "cannot be killed" in tool.definition.description


def test_resolve_use_targets_the_file(tmp_path: Path) -> None:
    tool = create_inspect_data_file_tool(tmp_path)
    use = tool.resolve_use({"path": "t.csv"})
    assert use.effects == frozenset({ToolEffect.READ_WORKSPACE})
    assert [target.value for target in use.targets] == [str((tmp_path / "t.csv").resolve())]


# ---------------------------------------------------------------------------
# 错误码:data_inspection_failed / not_found
# ---------------------------------------------------------------------------


def test_oversized_file_rejected(tmp_path: Path) -> None:
    # 稀疏文件:stat 即超限,不读 200 MiB 内容
    target = tmp_path / "big.csv"
    with target.open("wb") as stream:
        stream.truncate(_MAX_INSPECTABLE_BYTES + 1)
    r = inspect(tmp_path, "big.csv")
    assert r.status is ResultStatus.ERROR
    assert r.error is not None
    assert r.error.code == "data_inspection_failed"
    assert "200 MiB" in r.error.message
    assert not r.evidence


@pytest.mark.parametrize("name", ["t.txt", "t.xls", "t.doc"])
def test_unsupported_format_is_data_inspection_failed(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_text("whatever", encoding="utf-8")
    r = inspect(tmp_path, name)
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "data_inspection_failed"
    assert "unsupported" in r.error.message
    assert not r.evidence


def test_missing_file_is_not_found(tmp_path: Path) -> None:
    r = inspect(tmp_path, "nope.csv")
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "not_found"
    assert "not found" in r.error.message
    assert not r.evidence


def test_parse_error_message_is_bounded_and_does_not_echo_content(tmp_path: Path) -> None:
    # 畸形 JSON 的错误消息只描述位置,不得回显文件内容
    secret = "SECRET-" * 2_000
    (tmp_path / "t.json").write_text('{"k": ' + secret + "}", encoding="utf-8")
    r = inspect(tmp_path, "t.json")
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "data_inspection_failed"
    assert "SECRET" not in r.error.message
    assert len(r.error.message) <= 1_000
    assert "  " not in r.error.message
    assert not r.evidence


def test_sheet_name_with_sheet_offset_is_invalid_input(tmp_path: Path) -> None:
    tool = create_inspect_data_file_tool(tmp_path)
    with pytest.raises(ToolValidationError) as excinfo:
        tool.validate_input({"path": "t.xlsx", "sheet_name": "Data", "sheet_offset": 1})
    assert "sheet_name" in str(excinfo.value) and "sheet_offset" in str(excinfo.value)


def test_unknown_sheet_name_is_data_inspection_failed(tmp_path: Path) -> None:
    make_workbook(tmp_path / "t.xlsx", {"Data": [["a"]]})
    r = inspect(tmp_path, "t.xlsx", sheet_name="Nope")
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "data_inspection_failed"


# ---------------------------------------------------------------------------
# 格式覆盖:json / tsv / pdf / xlsx(公式不求值、按 sheet_name 选择)
# ---------------------------------------------------------------------------


def test_json_object_preview(tmp_path: Path) -> None:
    (tmp_path / "t.json").write_text(
        json.dumps({"b": 1, "a": [1, 2], "c": None}), encoding="utf-8"
    )
    r = inspect(tmp_path, "t.json")
    assert r.status is ResultStatus.OK
    assert json.loads(r.output["text"]) == {"b": 1, "a": [1, 2], "c": None}
    assert not r.output["truncated"]


def test_json_array_and_preview_truncation(tmp_path: Path) -> None:
    (tmp_path / "t.json").write_text(json.dumps(list(range(500))), encoding="utf-8")
    r = inspect(tmp_path, "t.json", max_characters=100)
    assert r.output["truncated"]
    assert r.output["text"] == json.dumps(list(range(500)), separators=(",", ":"))[:100]
    assert "text" not in r.evidence


def test_json_over_8mib_is_rejected_before_parsing(tmp_path: Path) -> None:
    # I-1:JSON 全量物化 → 专属 8 MiB 准入,超限走结果而不是 OOM
    target = tmp_path / "big.json"
    with target.open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)
    r = inspect(tmp_path, "big.json")
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "data_inspection_failed"
    assert "8 MiB" in r.error.message
    assert "preview limit" in r.error.message
    assert not r.evidence
    # 准入在哈希之前:拒绝路径不会把整个文件再流一遍


def test_json_nan_has_dedicated_error(tmp_path: Path) -> None:
    # json.load 接受 NaN/Infinity,但 allow_nan=False 的 dump 会抛;专门消息明确化
    (tmp_path / "t.json").write_text('{"v": NaN, "n": Infinity}', encoding="utf-8")
    r = inspect(tmp_path, "t.json")
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "data_inspection_failed"
    assert "NaN" in r.error.message
    assert not r.evidence


def test_tsv_uses_tab_delimiter(tmp_path: Path) -> None:
    (tmp_path / "t.tsv").write_text("name\tage\na\t1\n", encoding="utf-8")
    r = inspect(tmp_path, "t.tsv")
    assert r.status is ResultStatus.OK
    assert r.output["tables"][0]["rows"] == (("name", "age"), ("a", "1"))


def test_pdf_pages_and_truncation(tmp_path: Path) -> None:
    make_pdf(tmp_path / "t.pdf", pages=3)
    r = inspect(tmp_path, "t.pdf", max_pages=2)
    assert r.status is ResultStatus.OK
    assert r.output["page_count"] == 3
    assert r.output["truncated"]
    assert "page-1-text" in r.output["text"]
    assert "page-2-text" in r.output["text"]
    assert "page-3-text" not in r.output["text"]


def test_csv_field_beyond_default_limit_is_truncated_not_failed(tmp_path: Path) -> None:
    # 默认 csv 字段上限 128 KiB 会让 200k 字符的字段炸掉整份文件;抬高后应正常截断
    (tmp_path / "t.csv").write_text("a,b\n" + "x" * 200_000 + ",1\n", encoding="utf-8")
    r = inspect(tmp_path, "t.csv")
    assert r.status is ResultStatus.OK
    assert r.error is None
    assert r.output["truncated"]
    assert "…" in r.output["tables"][0]["rows"][1][0]


def test_pdf_total_text_is_bounded_by_max_characters(tmp_path: Path) -> None:
    import pymupdf

    target = tmp_path / "t.pdf"
    document = pymupdf.open()
    first = document.new_page()
    first.insert_textbox(pymupdf.Rect(20, 20, 580, 800), "A" * 2_000, fontsize=8)
    second = document.new_page()
    second.insert_text((72, 72), "SECOND-PAGE")
    document.save(target)
    document.close()
    r = inspect(tmp_path, "t.pdf", max_characters=100)
    assert r.status is ResultStatus.OK
    assert r.output["page_count"] == 2
    assert r.output["truncated"]
    assert r.output["text"].count("A") == 100  # 聚合文本总量不超过 max_characters
    assert "SECOND-PAGE" not in r.output["text"]
    assert len(r.output["text"]) == 100


def test_xlsx_formula_is_not_evaluated(tmp_path: Path) -> None:
    make_workbook(tmp_path / "t.xlsx", {"Data": [["a", "b"], [1, 2], ["=SUM(A2:B2)"]]})
    r = inspect(tmp_path, "t.xlsx")
    assert r.status is ResultStatus.OK
    assert r.output["tables"][0]["rows"][2][0] == "=SUM(A2:B2)"


def test_xlsx_sheet_name_selects_one_sheet(tmp_path: Path) -> None:
    make_workbook(
        tmp_path / "t.xlsx",
        {"Data": [["first-only"]], "Second": [["second-only"]]},
    )
    r = inspect(tmp_path, "t.xlsx", sheet_name="Second")
    assert r.status is ResultStatus.OK
    (sheet,) = r.output["tables"]
    assert sheet["name"] == "Second"
    assert sheet["rows"] == (("second-only",),)
    assert not r.output["truncated"]


def test_pdf_failure_on_second_page_keeps_first_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pymupdf

    make_pdf(tmp_path / "t.pdf", pages=3)
    original = pymupdf.Document.load_page

    def interrupted(document: Any, index: int) -> Any:
        if index == 1:
            raise ValueError("unreadable page")
        return original(document, index)

    monkeypatch.setattr(pymupdf.Document, "load_page", interrupted)
    result = inspect(tmp_path, "t.pdf")
    assert result.error.code == "parse_error" and "Page 2" in result.error.message
    assert result.output == {"text": "page-1-text\n", "page_count": 3, "truncated": True}
    assert result.evidence["size_bytes"] == (tmp_path / "t.pdf").stat().st_size


def test_success_metadata_has_exactly_the_contract_keys(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    r = inspect(tmp_path, "t.csv")
    assert set(r.evidence) == {"sha256", "size_bytes"}
    assert len(r.evidence["sha256"]) == 64
    assert r.evidence["size_bytes"] == (tmp_path / "t.csv").stat().st_size


# ===========================================================================
# Task 13: apply_patch(codex 多文件 hunk 格式的进程内实现)
#
# R-T13-1 effects 动态化;R-T13-2 逐文件 target;R-T13-3 跨文件非事务 +
# 单文件原子;R-T13-4 完整性检查留在工具内,权限/地板一概交给管道。
# ===========================================================================

_FAILURE_MESSAGE = (
    "patch failed. Earlier hunks may already have changed files; "
    "inspect the workspace before retrying."
)


def _patch(*sections: str) -> str:
    return "*** Begin Patch\n" + "\n".join(sections) + "\n*** End Patch\n"


def run_patch(workspace: Path, patch: str) -> Any:
    return run(create_apply_patch_tool(workspace), {"patch": patch})


def _abs(workspace: Path, *parts: str) -> str:
    return str((workspace / Path(*parts)).resolve())


def _permission_ctx(
    workspace: Path,
    *,
    mode: str = "on-request",
    tools: tuple[ToolRule, ...] = (),
) -> PermissionContext:
    return PermissionContext(
        workspace=str(workspace),
        policy=PermissionPolicy(tools=tools),
        mode=mode,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# R-T13-2:逐个涉及路径(含 Move to 目标)都是 kind="path" 的 target
# ---------------------------------------------------------------------------


def test_apply_patch_targets_are_per_file_for_permission(tmp_path: Path) -> None:
    patch = _patch(
        "*** Update File: a.py\n@@\n-old-a\n+new-a",
        "*** Update File: b.py\n@@\n-old-b\n+new-b",
    )
    use = create_apply_patch_tool(tmp_path).resolve_use({"patch": patch})
    assert sorted(t.value for t in use.targets) == sorted(_abs(tmp_path, name) for name in ("a.py", "b.py"))
    # R-T13-1:纯 Update 只声明读写,不声明 DESTRUCTIVE
    assert use.effects == frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.WRITE_WORKSPACE})


def test_move_destination_is_also_a_target(tmp_path: Path) -> None:
    patch = _patch("*** Update File: old.py\n*** Move to: moved/new.py\n@@\n-a\n+b")
    use = create_apply_patch_tool(tmp_path).resolve_use({"patch": patch})
    assert sorted(t.value for t in use.targets) == sorted(
        (_abs(tmp_path, "old.py"), _abs(tmp_path, "moved", "new.py"))
    )


# ---------------------------------------------------------------------------
# R-T13-1:effects 动态化——Delete 才追加 DESTRUCTIVE(S5 强制审批)
# ---------------------------------------------------------------------------


def test_update_only_patch_is_allowed_by_workspace_write_grant(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    use = tool.resolve_use({"patch": _patch("*** Update File: a.py\n@@\n-old\n+new")})
    decision = permission.decide(tool, use, _permission_ctx(tmp_path))
    assert decision.is_allow
    assert decision.reason == "policy-grant"


def test_update_only_patch_is_allowed_by_star_rule(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    use = tool.resolve_use({"patch": _patch("*** Add File: a.py\n+new")})
    decision = permission.decide(
        tool, use, _permission_ctx(tmp_path, tools=(ToolRule(pattern="*", decision="allow"),))
    )
    assert decision.is_allow
    assert decision.reason == "rule"


def test_delete_patch_asks_even_with_star_allow_rule(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    use = tool.resolve_use({"patch": _patch("*** Delete File: a.py")})
    assert use.effects == frozenset(
        {ToolEffect.READ_WORKSPACE, ToolEffect.WRITE_WORKSPACE, ToolEffect.DESTRUCTIVE}
    )
    ctx = _permission_ctx(tmp_path, tools=(ToolRule(pattern="*", decision="allow"),))
    assert permission.decide(tool, use, ctx).is_ask


def test_bypass_allows_delete_but_floor_still_denies(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    ordinary = tool.resolve_use({"patch": _patch("*** Delete File: a.py")})
    assert permission.decide(tool, ordinary, _permission_ctx(tmp_path, mode="bypass")).is_allow
    protected = tool.resolve_use({"patch": _patch("*** Delete File: .git/config")})
    decision = permission.decide(tool, protected, _permission_ctx(tmp_path, mode="bypass"))
    assert decision.is_deny
    assert decision.reason.startswith("floor:")


# ---------------------------------------------------------------------------
# 应用语义:多文件/多 hunk、Add/Delete/Move、摘要与 metadata
# ---------------------------------------------------------------------------


def test_hunks_apply_and_report_applied_files(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    patch = _patch(
        "*** Update File: a.py\n@@\n one\n-two\n+TWO\n@@\n four\n+five",
    )
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.OK
    assert r.error is None
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "one\nTWO\nthree\nfour\nfive\n"
    assert r.evidence["applied_files"] == (_abs(tmp_path, "a.py"),)
    assert "updated a.py" in r.output["text"]


def test_add_delete_move(tmp_path: Path) -> None:
    (tmp_path / "old.py").write_text("alpha\nbeta\n", encoding="utf-8")
    (tmp_path / "gone.py").write_text("bye\n", encoding="utf-8")
    patch = _patch(
        "*** Add File: new.py\n+line1\n+line2",
        "*** Update File: old.py\n*** Move to: moved.py\n@@\n-alpha\n+ALPHA",
        "*** Delete File: gone.py",
    )
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.OK
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "line1\nline2\n"
    assert not (tmp_path / "old.py").exists()
    assert (tmp_path / "moved.py").read_text(encoding="utf-8") == "ALPHA\nbeta\n"
    assert not (tmp_path / "gone.py").exists()
    assert set(r.evidence["applied_files"]) == {
        _abs(tmp_path, "new.py"),
        _abs(tmp_path, "old.py"),
        _abs(tmp_path, "moved.py"),
        _abs(tmp_path, "gone.py"),
    }
    assert "moved old.py -> moved.py" in r.output["text"]


# ---------------------------------------------------------------------------
# R-T13-3:跨文件非事务(不回滚、不残留),单文件原子(tmp + replace)
# ---------------------------------------------------------------------------


def test_failure_is_not_transactional_and_says_so(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("a-old\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("b-old\n", encoding="utf-8")
    patch = _patch(
        "*** Update File: a.py\n@@\n-a-old\n+a-new",
        "*** Update File: b.py\n@@\n-wrong\n+b-new",
    )
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.ERROR
    assert r.error is not None
    assert r.error.code == "patch_failed"
    assert r.output["failed_file"] == _abs(tmp_path, "b.py")
    assert r.output["applied_files"] == (_abs(tmp_path, "a.py"),)
    assert _FAILURE_MESSAGE in r.error.message
    # 已改的不回滚;失败文件保持完整原样(绝不出现半个文件)
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "a-new\n"
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "b-old\n"
    assert r.evidence["applied_files"] == (_abs(tmp_path, "a.py"),)
    assert r.evidence["failed_file"] == _abs(tmp_path, "b.py")
    assert r.evidence["hunk_index"] == 0
    assert r.evidence["expected_context_line"] == "wrong"
    # tmp 文件已清理(os.replace 消费);目录里不残留隐藏临时文件
    assert [child.name for child in tmp_path.iterdir() if child.name.startswith(".")] == []


# ---------------------------------------------------------------------------
# R-T13-4:完整性拒绝(与权限无关),权限判定不在这里
# ---------------------------------------------------------------------------


def test_symlink_target_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "real.py").write_text("hello\n", encoding="utf-8")
    (tmp_path / "link.py").symlink_to(tmp_path / "real.py")
    r = run_patch(tmp_path, _patch("*** Update File: link.py\n@@\n-hello\n+bye"))
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "patch target is a symlink" in r.error.message
    assert (tmp_path / "real.py").read_text(encoding="utf-8") == "hello\n"


def test_escape_targets_are_rejected_before_use(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    # tmp_path.parent 在同一 pytest session 内被多个用例共享:用本用例唯一的名字避免碰撞
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir(exist_ok=True)
    (tmp_path / "dirlink").symlink_to(outside, target_is_directory=True)
    for bad in ("../escape.py", str(outside / "abs.py"), "dirlink/x.py"):
        with pytest.raises(ToolValidationError):
            tool.resolve_use({"patch": _patch(f"*** Add File: {bad}\n+x")})


def test_directory_target_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "adir").mkdir()
    r = run_patch(tmp_path, _patch("*** Update File: adir\n@@\n-x\n+y"))
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "not a regular file" in r.error.message


def test_malformed_patch_becomes_invalid_input_result(tmp_path: Path) -> None:
    r = run_patch(tmp_path, "not a patch")
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert r.evidence["failed_file"] is None


def test_patch_over_30000_chars_is_invalid_input(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    with pytest.raises(ToolValidationError):
        tool.validate_input({"patch": "x" * 30_001})


# ---------------------------------------------------------------------------
# 解析器为纯函数:畸形输入穷举
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "\n\n", "   \n\t\n"])
def test_empty_or_whitespace_patch_is_rejected(text: str) -> None:
    with pytest.raises(ToolValidationError):
        parse_patch(text)


@pytest.mark.parametrize(
    "text",
    [
        # 缺 Begin/End
        "*** Update File: a.py\n@@\n-a\n+b\n",
        # 未知头
        "*** Begin Patch\n*** Frobnicate: a.py\n*** End Patch\n",
        # 缺 @@
        "*** Begin Patch\n*** Update File: a.py\n-old\n+new\n*** End Patch\n",
        # 裸 *** Move to: 没有所属 Update
        "*** Begin Patch\n*** Move to: b.py\n*** End Patch\n",
        # 只有 Begin/End,没有操作
        "*** Begin Patch\n*** End Patch\n",
    ],
)
def test_structural_malformations_are_rejected(text: str) -> None:
    with pytest.raises(ToolValidationError):
        parse_patch(text)


def test_hunk_line_count_mismatch_is_rejected() -> None:
    # 头声明 old=2/new=2,实际 old=1/new=1
    with pytest.raises(ToolValidationError):
        parse_patch("*** Begin Patch\n*** Update File: a.py\n@@ -2,2 +2,2 @@\n-a\n+b\n*** End Patch\n")


def test_parse_patch_returns_typed_operations() -> None:
    ops = parse_patch(
        _patch(
            "*** Add File: a.py\n+x",
            "*** Delete File: b.py",
            "*** Update File: c.py\n*** Move to: d.py\n@@\n-y\n+z",
        )
    )
    assert isinstance(ops[0], AddFile)
    assert ops[0].lines == ("x",)
    assert isinstance(ops[1], DeleteFile)
    assert isinstance(ops[2], UpdateFile)
    assert ops[2].move_to == "d.py"


def test_heredoc_wrapper_is_stripped(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    wrapped = (
        "<<EOF\n*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n*** End Patch\nEOF"
    )
    ops = parse_patch(wrapped)
    assert len(ops) == 1
    assert isinstance(ops[0], UpdateFile)
    assert ops[0].path == "a.py"
    r = run_patch(tmp_path, wrapped)
    assert r.status is ResultStatus.OK
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "y\n"


def test_apply_patch_tool_contract(tmp_path: Path) -> None:
    tool = create_apply_patch_tool(tmp_path)
    assert tool.definition.name == "apply_patch"
    assert tool.idempotent is False
    assert tool.concurrency_safe is False
    assert tool.cancellation_mode is CancellationMode.MANAGED_PROCESS
    assert tool.interrupt_behavior is InterruptBehavior.CANCEL
    assert tool.timeout_seconds == 35
    assert tool.max_model_output_bytes == 50_000
    assert tool.static_effects == frozenset(
        {ToolEffect.READ_WORKSPACE, ToolEffect.WRITE_WORKSPACE, ToolEffect.DESTRUCTIVE}
    )


# ---------------------------------------------------------------------------
# 复审 I-1:Move 目标策略(自移动/已存在都是数据丢失,必须 invalid_input)
# ---------------------------------------------------------------------------

_PATCH_METADATA_KEYS = {
    "applied_files",
    "failed_file",
    "hunk_index",
    "expected_context_line",
    "move_incomplete",
}


def test_self_move_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("hello\n", encoding="utf-8")
    patch = _patch("*** Update File: a.py\n*** Move to: a.py\n@@\n-hello\n+bye")
    tool = create_apply_patch_tool(tmp_path)
    with pytest.raises(ToolValidationError) as excinfo:
        tool.resolve_use({"patch": patch})
    assert "must differ" in str(excinfo.value)
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "must differ" in r.error.message
    # 源文件既未被改写也未被删除
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "hello\n"
    assert r.evidence["applied_files"] == ()


def test_move_to_existing_destination_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("src\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("dest\n", encoding="utf-8")
    patch = _patch("*** Update File: a.py\n*** Move to: b.py\n@@\n-src\n+SRC")
    tool = create_apply_patch_tool(tmp_path)
    with pytest.raises(ToolValidationError) as excinfo:
        tool.resolve_use({"patch": patch})
    assert "already exists" in str(excinfo.value)
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "already exists" in r.error.message
    # 目标未被覆盖、源未被移动
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "dest\n"
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "src\n"


# ---------------------------------------------------------------------------
# 复审 #2/#3:解析计数溢出与 preflight 完整性(预检不过就不写)
# ---------------------------------------------------------------------------


def test_huge_hunk_count_is_validation_error() -> None:
    # CPython 4300 位 int 转换上限不得泄漏成裸 ValueError
    huge = "9" * 5_000
    with pytest.raises(ToolValidationError):
        parse_patch(
            "*** Begin Patch\n*** Update File: a.py\n"
            f"@@ -1,{huge} +1,1 @@\n-x\n+y\n*** End Patch\n"
        )


def test_preflight_failure_leaves_everything_untouched(tmp_path: Path) -> None:
    (tmp_path / "first.py").write_text("one\n", encoding="utf-8")
    patch = _patch(
        "*** Update File: first.py\n@@\n-one\n+ONE",
        "*** Update File: missing/a.py\n@@\n-x\n+y",
    )
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "does not exist" in r.error.message
    # 第二个目标父目录缺失在 preflight 就拒绝:第一个文件一个字节都没动
    assert (tmp_path / "first.py").read_text(encoding="utf-8") == "one\n"
    assert r.evidence["applied_files"] == ()


# ---------------------------------------------------------------------------
# 复审 #6/#7:Update 尺寸准入与换行风格保留
# ---------------------------------------------------------------------------


def test_oversized_update_target_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "big.txt"
    with target.open("wb") as stream:
        stream.truncate(64 * 1024 * 1024 + 1)
    r = run_patch(tmp_path, _patch("*** Update File: big.txt\n@@\n-a\n+b"))
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "invalid_input"
    assert "too large" in r.error.message
    assert r.evidence["applied_files"] == ()


def test_update_preserves_crlf_line_endings(tmp_path: Path) -> None:
    (tmp_path / "w.py").write_bytes(b"one\r\ntwo\r\n")
    r = run_patch(tmp_path, _patch("*** Update File: w.py\n@@\n-two\n+TWO"))
    assert r.status is ResultStatus.OK
    # 只改一行,不得把整文件换行风格换掉
    assert (tmp_path / "w.py").read_bytes() == b"one\r\nTWO\r\n"


# ---------------------------------------------------------------------------
# 复审 #8:Move 半成功(已写 dest、删源失败)的 metadata 必须诚实
# ---------------------------------------------------------------------------


def test_move_cleanup_failure_reports_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    real_unlink = os.unlink

    def failing_unlink(path: str | Path, *args: Any, **kwargs: Any) -> None:
        if Path(path).name.startswith(".praxis-write-old-"):
            raise OSError("simulated unlink failure")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", failing_unlink)
    r = run_patch(
        tmp_path, _patch("*** Update File: a.py\n*** Move to: moved.py\n@@\n-x\n+y")
    )
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "patch_failed"
    assert r.output["move_incomplete"] is True
    assert r.evidence["move_incomplete"] is True
    assert r.evidence["applied_files"] == (_abs(tmp_path, "moved.py"),)
    # dest 内容已写成,源文件仍在(半移动状态对调用方可见)
    assert (tmp_path / "moved.py").read_text(encoding="utf-8") == "y\n"
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x\n"


# ---------------------------------------------------------------------------
# 复审 #10:真 pipeline.execute 级别的 R-T13-1 两面
# ---------------------------------------------------------------------------


def test_pipeline_update_patch_executes(store: Any, bus: Any, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("old\n", encoding="utf-8")
    policy = PermissionPolicy()
    permissions = PermissionContext(workspace=str(tmp_path), policy=policy, mode="on-request")
    created = create_turn(store, turn_id="turn-apply-up", thread_id="thread-apply-up", binding={})
    ctx = ExecCtx(
        store=store,
        bus=bus,
        workspace=tmp_path,
        tools={"apply_patch": create_apply_patch_tool(tmp_path)},
        permissions=permissions,
        turn_id=created.turn_id,
        thread_id=created.thread_id,
        policy_revision=policy.revision,
    )
    result = asyncio.run(
        dispatch(
            ToolCall(
                call_id="c1",
                name="apply_patch",
                input={"patch": _patch("*** Update File: a.py\n@@\n-old\n+new")},
            ),
            ctx,
        )
    )
    assert result.status is ResultStatus.OK
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "new\n"


def test_pipeline_delete_patch_pauses_for_approval(
    store: Any, bus: Any, tmp_path: Path
) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    policy = PermissionPolicy(tools=(ToolRule(pattern="*", decision="allow"),))
    permissions = PermissionContext(workspace=str(tmp_path), policy=policy, mode="on-request")
    created = create_turn(store, turn_id="turn-apply-del", thread_id="thread-apply-del", binding={})
    ctx = ExecCtx(
        store=store,
        bus=bus,
        workspace=tmp_path,
        tools={"apply_patch": create_apply_patch_tool(tmp_path)},
        permissions=permissions,
        turn_id=created.turn_id,
        thread_id=created.thread_id,
        policy_revision=policy.revision,
    )
    result = asyncio.run(
        dispatch(
            ToolCall(
                call_id="c1",
                name="apply_patch",
                input={"patch": _patch("*** Delete File: a.py")},
            ),
            ctx,
        )
    )
    assert result.status is ResultStatus.PAUSED
    # 审批前绝不执行:删除没有发生,并留下 approval_request
    assert (tmp_path / "a.py").exists()
    kinds = [item.kind for item in store.read_turn_items(created.turn_id)]
    assert ItemKind.APPROVAL_REQUEST in kinds


def test_patch_metadata_key_set_is_exact(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    success = run_patch(tmp_path, _patch("*** Update File: a.py\n@@\n-x\n+y"))
    failure = run_patch(tmp_path, _patch("*** Update File: a.py\n@@\n-wrong\n+z"))
    invalid = run_patch(tmp_path, "not a patch")
    for result in (success, failure, invalid):
        assert set(result.evidence) == _PATCH_METADATA_KEYS
    assert success.evidence["move_incomplete"] is False


# ---------------------------------------------------------------------------
# 复审 round 2 N-1:匹配走归一化行,写回逐行原始终止符(混合换行/单 \r 可打补丁)
# ---------------------------------------------------------------------------


def test_update_preserves_lf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "lf.py"
    path.write_bytes(b"one\ntwo\n")
    r = run_patch(tmp_path, _patch("*** Update File: lf.py\n@@\n-two\n+TWO"))
    assert r.status is ResultStatus.OK
    assert path.read_bytes() == b"one\nTWO\n"


def test_update_preserves_mixed_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "mixed.py"
    path.write_bytes(b"one\r\ntwo\r\nthree\nfour\n")
    # 改 CRLF 行
    r = run_patch(tmp_path, _patch("*** Update File: mixed.py\n@@\n-two\n+TWO"))
    assert r.status is ResultStatus.OK
    assert path.read_bytes() == b"one\r\nTWO\r\nthree\nfour\n"
    # 再改 LF 行:其它行逐字节不变
    r = run_patch(tmp_path, _patch("*** Update File: mixed.py\n@@\n-three\n+THREE"))
    assert r.status is ResultStatus.OK
    assert path.read_bytes() == b"one\r\nTWO\r\nTHREE\nfour\n"


def test_update_preserves_lone_cr_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "classic.py"
    path.write_bytes(b"one\rtwo\r")
    r = run_patch(tmp_path, _patch("*** Update File: classic.py\n@@\n-two\n+TWO"))
    assert r.status is ResultStatus.OK
    assert path.read_bytes() == b"one\rTWO\r"


def test_update_preserves_no_trailing_newline(tmp_path: Path) -> None:
    path = tmp_path / "notail.py"
    path.write_bytes(b"one\ntwo")
    r = run_patch(tmp_path, _patch("*** Update File: notail.py\n@@\n-two\n+TWO"))
    assert r.status is ResultStatus.OK
    assert path.read_bytes() == b"one\nTWO"


# ---------------------------------------------------------------------------
# 复审 round 2 N-2:已经开始写之后的校验失败归 patch_failed(不是 invalid_input)
# ---------------------------------------------------------------------------


def test_post_write_validation_failure_is_patch_failed(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    patch = _patch(
        "*** Add File: b.py\n+new",
        "*** Update File: a.py\n*** Move to: b.py\n@@\n-x\n+y",
    )
    tool = create_apply_patch_tool(tmp_path)
    use = tool.resolve_use({"patch": patch})  # 此刻 b.py 尚不存在 → use 形成
    assert len(use.targets) == 2
    r = run_patch(tmp_path, patch)
    assert r.status is ResultStatus.ERROR
    assert r.error.code == "patch_failed"
    assert _FAILURE_MESSAGE in r.error.message
    # Add 已生效并被如实记录;Move 因 b.py 已存在被拒,源文件未被移动
    assert r.evidence["applied_files"] == (_abs(tmp_path, "b.py"),)
    assert (tmp_path / "b.py").read_text(encoding="utf-8") == "new\n"
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x\n"


def test_patch_delete_does_not_follow_replaced_parent_after_last_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.tools.builtins import patch as patch_module

    source = tmp_path / "ordinary"
    source.mkdir()
    (source / "file").write_text("original")
    protected = tmp_path / ".git"
    protected.mkdir()
    (protected / "file").write_text("preserve")
    inspect_target = patch_module._assert_regular_path
    calls = 0

    def swap_after_second_validation(workspace: Path, target: Path, *, must_exist: bool) -> None:
        nonlocal calls
        inspect_target(workspace, target, must_exist=must_exist)
        calls += 1
        if calls == 2:
            source.rename(tmp_path / "original")
            source.symlink_to(protected, target_is_directory=True)

    monkeypatch.setattr(patch_module, "_assert_regular_path", swap_after_second_validation)
    result = run_patch(tmp_path, _patch("*** Delete File: ordinary/file"))
    assert (protected / "file").read_text() == "preserve"
    assert result.status is ResultStatus.ERROR


def test_patch_move_does_not_follow_replaced_source_parent_after_destination_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.tools.builtins import patch as patch_module

    source = tmp_path / "ordinary"
    source.mkdir()
    (source / "file").write_text("original")
    protected = tmp_path / ".git"
    protected.mkdir()
    (protected / "file").write_text("preserve")
    write_text = patch_module.atomic_write_text

    def swap_after_destination_write(path: Path, content: str, **kwargs: Any) -> None:
        write_text(path, content, **kwargs)
        source.rename(tmp_path / "original")
        source.symlink_to(protected, target_is_directory=True)

    monkeypatch.setattr(patch_module, "atomic_write_text", swap_after_destination_write)
    result = run_patch(tmp_path, _patch("*** Update File: ordinary/file\n*** Move to: moved"))
    assert (protected / "file").read_text() == "preserve"
    assert (tmp_path / "moved").read_text() == "original"
    assert result.evidence["move_incomplete"] is True


def test_patch_rejects_editor_save_after_reading_hunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from praxis.tools.builtins import patch as patch_module

    file = tmp_path / "note.txt"
    file.write_text("original\n")
    apply_hunks = patch_module._apply_hunks

    def save_then_apply(*args: Any) -> str:
        saved = tmp_path / "editor-save"
        saved.write_text("editor version\n")
        saved.replace(file)
        return apply_hunks(*args)

    monkeypatch.setattr(patch_module, "_apply_hunks", save_then_apply)
    result = run_patch(tmp_path, _patch("*** Update File: note.txt\n@@\n-original\n+agent edit"))
    assert result.status is ResultStatus.ERROR
    assert file.read_text() == "editor version\n"
    assert result.evidence["applied_files"] == ()


def test_patch_move_preserves_source_and_late_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys

    from praxis.tools.builtins import patch as patch_module

    source = tmp_path / "source.txt"
    source.write_text("original\n")
    destination = tmp_path / "destination.txt"
    write_text = patch_module.atomic_write_text

    def create_then_install(path: Path, content: str, **kwargs: Any) -> None:
        if path == destination:
            subprocess.run(
                [sys.executable, "-c",
                 "from pathlib import Path; import sys; Path(sys.argv[1]).open('x').write('external\\n')",
                 str(path)],
                check=True,
            )
        write_text(path, content, **kwargs)

    monkeypatch.setattr(patch_module, "atomic_write_text", create_then_install)
    result = run_patch(tmp_path, _patch("*** Update File: source.txt\n*** Move to: destination.txt"))
    assert result.status is ResultStatus.ERROR
    assert source.read_text() == "original\n"
    assert destination.read_text() == "external\n"
    assert result.evidence["applied_files"] == ()


def test_patch_rejects_editor_save_immediately_before_displacing_preimage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praxis.tools.builtins import paths

    file = tmp_path / "note.txt"
    file.write_text("original\n")
    rename = paths.rename_noreplace

    def save_then_rename(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
        if src == file.name:
            saved = tmp_path / "editor-save"
            saved.write_text("editor version\n")
            saved.replace(file)
        rename(src_fd, src, dst_fd, dst)

    monkeypatch.setattr(paths, "rename_noreplace", save_then_rename)
    result = run_patch(tmp_path, _patch("*** Update File: note.txt\n@@\n-original\n+agent edit"))
    assert result.status is ResultStatus.ERROR
    assert file.read_text() == "editor version\n"
    assert list(tmp_path.iterdir()) == [file]


def test_delivery_move_reports_the_source_and_destination_images(tmp_path: Path) -> None:
    import hashlib

    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_bytes(b"before\n")
    source.chmod(0o640)
    before = hashlib.sha256(b"before\n").hexdigest()
    after = hashlib.sha256(b"after\n").hexdigest()
    tool = create_apply_patch_tool(tmp_path)
    result = asyncio.run(tool.run(
        {"patch": _patch("*** Update File: source.txt\n*** Move to: destination.txt\n@@\n-before\n+after")},
        ToolExecContext(workspace_preimages={str(source): (before, 0o640)}),
    ))
    assert result.status is ResultStatus.OK
    assert result.evidence["file_changes"] == (
        {"path": str(destination), "before": None, "after": {"sha256": after, "mode": 0o600}},
        {"path": str(source), "before": {"sha256": before, "mode": 0o640}, "after": None},
    )
    assert not source.exists() and destination.read_bytes() == b"after\n"
