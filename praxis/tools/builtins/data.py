"""Bounded data previews. Only the hash and byte count stay in the private file evidence."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from io import BufferedReader, TextIOWrapper
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast

import pymupdf
from openpyxl import load_workbook
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula

from praxis.protocol.json import JsonValue
from praxis.protocol.messages import ToolError
from praxis.protocol.sandbox import ToolExecContext
from praxis.protocol.tools import (
    CancellationMode,
    InterruptBehavior,
    ResolvedUse,
    Tool,
    ToolDefinition,
    ToolEffect,
    ToolReturn,
    ToolValidationError,
    json_schema_input,
)
from praxis.tools.builtins.paths import bound_workspace_path, open_regular_file, read_target

_MAX_INSPECTABLE_BYTES = 200 * 1024 * 1024
# JSON 全量物化(解析图 + 紧凑 dump)的专属准入上限:200 MiB 准入只适用于流式格式。
_MAX_JSON_INPUT_BYTES = 8 * 1024 * 1024
_MAX_CELL_CHARACTERS = 2_000
_MAX_GRID_CELLS = 2_000
_MAX_GRID_CHARACTERS = 32_000
# 单个 CSV/TSV 字段的读取上限(默认 128 KiB 会把"长值截断可续读"变成整份文件失败)。
_MAX_CSV_FIELD_CHARACTERS = _MAX_GRID_CELLS * _MAX_CELL_CHARACTERS
_MAX_ERROR_CHARACTERS = 1_000
_CSV_SNIFF_CHARACTERS = 16_384

type _Format = Literal["xlsx", "xlsm", "pdf", "csv", "tsv", "json", "unsupported"]


@dataclass
class _GridBudget:
    """本次调用所有 sheet 共享的单元格与字符预算(唯一口径)。"""

    cells: int = _MAX_GRID_CELLS
    characters: int = _MAX_GRID_CHARACTERS

    def text(self, value: object) -> tuple[str, bool]:
        rendered = _cell_text(value)
        limit = min(_MAX_CELL_CHARACTERS, self.characters)
        if limit == 0:
            return "", bool(rendered)
        shortened = len(rendered) > limit
        result = rendered[: max(0, limit - 1)] + "…" if shortened else rendered
        self.characters = max(0, self.characters - len(result))
        return result, shortened

    def reserve(self, rows: int, width: int) -> None:
        """一次页面的单元格消耗;不变量只在 _GridBudget 内维护。"""
        self.cells -= rows * width
        assert self.cells >= 0, "grid cell budget must never go negative"


@dataclass(frozen=True, slots=True)
class _TablePreview:
    name: str
    rows: list[list[str]]
    row_count: int | None
    column_count: int | None
    next_row: int | None
    next_column: int | None
    truncated_cells: list[tuple[int, int]]
    truncated: bool


_validate_preview = json_schema_input(
    json.loads(Path(__file__).with_name("inspect_data_file.return.schema.json").read_text(encoding="utf-8"))
)


_INSPECT_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "minLength": 1,
            "maxLength": 4_096,
            "description": "Workspace-relative or authorized absolute .xlsx/.xlsm/.csv/.tsv/.json/.pdf file.",
        },
        "max_rows": {
            "default": 10,
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Maximum raw rows per grid, including titles, headers and blanks (default 10).",
        },
        "start_row": {
            "default": 1,
            "type": "integer",
            "minimum": 1,
            "description": "One-based source row (worksheet row or logical CSV/TSV record).",
        },
        "start_column": {
            "default": 1,
            "type": "integer",
            "minimum": 1,
            "maximum": 16_384,
            "description": "One-based source column.",
        },
        "max_columns": {
            "default": 20,
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Maximum source columns per grid (default 20).",
        },
        "sheet_name": {
            "type": "string",
            "minLength": 1,
            "maxLength": 31,
            "description": "Read this worksheet only. Cannot be combined with sheet_offset.",
        },
        "sheet_offset": {
            "type": "integer",
            "minimum": 0,
            "description": "Zero-based worksheet offset when sheet_name is omitted.",
        },
        "max_sheets": {
            "default": 20,
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Maximum worksheets returned from one workbook (default 20).",
        },
        "max_pages": {
            "default": 10,
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "Maximum PDF pages returned (default 10).",
        },
        "max_characters": {
            "default": 8000,
            "type": "integer",
            "minimum": 100,
            "maximum": 100_000,
            "description": (
                "Maximum total characters for PDF/JSON preview, or combined grid cell text "
                "(hard cap 32000; default 8000)."
            ),
        },
    },
    "not": {"required": ("sheet_name", "sheet_offset")},
    "required": ("path",),
    "additionalProperties": False,
}

_validate_inspect_schema = json_schema_input(_INSPECT_INPUT_SCHEMA)


def create_inspect_data_file_tool(workspace: Path, *, external_read_dirs: tuple[str, ...] = ()) -> Tool:
    def validate_input(value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        if "sheet_name" in value and "sheet_offset" in value:
            raise ToolValidationError(path="$", message="sheet_name and sheet_offset cannot be combined")
        return _validate_inspect_schema(value)

    async def run(
        arguments: Mapping[str, JsonValue],
        exec_ctx: ToolExecContext,  # 进程内工具:不消费沙箱
    ) -> ToolReturn:
        args = validate_input(arguments)
        target = bound_workspace_path(workspace, cast("str", args["path"]), exec_ctx.resolved_use)
        # 解析是 CPU+IO 重活:放进线程,循环保持可调度(R-T12-1)。
        return await asyncio.to_thread(_inspect_data_file, target, args)

    def resolve_use(arguments: Mapping[str, JsonValue]) -> ResolvedUse:
        return ResolvedUse(
            effects=frozenset({ToolEffect.READ_WORKSPACE}),
            targets=(read_target(workspace, cast("str", arguments["path"]), external_read_dirs),),
        )

    return Tool(
        discovery_group="data",
        search_hint="inspect tables spreadsheets XLSX CSV PDF JSON 表格 数据 电子表格 文档",
        definition=ToolDefinition(
            name="inspect_data_file",
            description=(
                "Inspect XLSX/XLSM, PDF, CSV, TSV or JSON without returning binary bytes. "
                "PDF returns page_count, text and truncated. Tables return rows. "
                "Formulas are never evaluated. Sheet offsets start at zero. Row and column numbers start at one. "
                f"All sheets share a {_MAX_GRID_CELLS}-cell budget and a character limit "
                f"(hard cap {_MAX_GRID_CHARACTERS}). "
                f"truncated_cells lists shortened or omitted cells ({_MAX_CELL_CHARACTERS} characters per cell). "
                f"Files above {_MAX_INSPECTABLE_BYTES // (1024 * 1024)} MiB are rejected. "
                f"JSON limit {_MAX_JSON_INPUT_BYTES // (1024 * 1024)} MiB. "
                "The parser thread cannot be killed. Cancellation waits for it to finish."
            ),
            input_schema=_INSPECT_INPUT_SCHEMA,
            input_examples=(
                {"path": "reports/1.pdf", "max_pages": 1},
                {"path": "sales.xlsx", "sheet_name": "华东"},
                {"path": "sales.xlsx", "sheet_offset": 1, "max_sheets": 1},
            ),
        ),
        validate_input=validate_input,
        run=run,
        static_effects=frozenset({ToolEffect.READ_WORKSPACE}),
        resolve_use=resolve_use,
        idempotent=True,
        concurrency_safe=True,
        cancellation_mode=CancellationMode.COOPERATIVE,
        interrupt_behavior=InterruptBehavior.FINISH_CURRENT,
        timeout_seconds=60,
        max_model_output_bytes=500_000,
    )


# ---------------------------------------------------------------------------
# 解析入口(同步,由 run 放进线程)
# ---------------------------------------------------------------------------


def _failure(message: str, *, code: str = "data_inspection_failed") -> ToolReturn:
    return ToolReturn(error=ToolError(code, " ".join(message.split())[:_MAX_ERROR_CHARACTERS] or code))


def _inspect_data_file(target: Path, requests: Mapping[str, JsonValue]) -> ToolReturn:
    try:
        with open_regular_file(target) as source:
            return _inspect_open_file(source, target.name, _format_from_path(target), requests)
    except FileNotFoundError:
        return _failure(f"workspace data file not found: {requests['path']}", code="not_found")
    except (OSError, ValueError) as exc:
        return _failure(f"data inspection failed: {_bounded_error(exc)}")


def _inspect_open_file(
    source: BufferedReader,
    name: str,
    file_format: _Format,
    requests: Mapping[str, JsonValue],
) -> ToolReturn:
    before = os.fstat(source.fileno())
    size = before.st_size
    if size > _MAX_INSPECTABLE_BYTES:
        return _failure(f"data file exceeds the {_MAX_INSPECTABLE_BYTES // (1024 * 1024)} MiB inspection limit")
    if file_format == "unsupported":
        return _failure("unsupported data format; expected .xlsx, .xlsm, .pdf, .csv, .tsv, or .json")
    if file_format == "json" and size > _MAX_JSON_INPUT_BYTES:
        return _failure(f"JSON input exceeds the {_MAX_JSON_INPUT_BYTES // (1024 * 1024)} MiB preview limit")
    error = None
    try:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        # CSV and JSON can close their text wrappers without closing the evidence descriptor.
        with open(os.dup(source.fileno()), "rb") as reader:
            if file_format in ("xlsx", "xlsm"):
                output = _inspect_workbook(reader, requests)
            elif file_format in ("csv", "tsv"):
                output = _inspect_delimited(reader, name, requests, file_format)
            elif file_format == "pdf":
                output, error = _inspect_pdf(reader, requests, size)
            else:
                output = _inspect_json(reader, requests)
        after = os.fstat(source.fileno())
        if (size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            return _failure("File changed during inspection")
    except Exception as exc:  # noqa: BLE001 - parser failures are bounded tool errors.
        return _failure(_bounded_error(exc))
    value = ToolReturn(output=output, error=error, evidence={"sha256": digest, "size_bytes": size})
    fields: dict[str, JsonValue] = {"output": output, "evidence": value.evidence}
    if error:
        fields["error"] = {"code": error.code, "message": error.message}
    _validate_preview(fields)
    return value


def _table_output(previews: list[_TablePreview], more: int | None) -> JsonValue:
    return {
        "tables": tuple(
            {
                "name": p.name,
                "rows": tuple(tuple(row) for row in p.rows),
                "row_count": p.row_count,
                "column_count": p.column_count,
                "truncated_cells": tuple(p.truncated_cells),
            }
            for p in previews
        ),
        "truncated": more is not None or any(p.truncated for p in previews),
    }


def _inspect_workbook(source: BinaryIO, requests: Mapping[str, JsonValue]) -> JsonValue:
    sheet_name = _optional_str(requests, "sheet_name")
    sheet_offset = _int_argument(requests, "sheet_offset", 0)
    max_sheets = _int_argument(requests, "max_sheets", 20)
    request_start_row = _int_argument(requests, "start_row", 1)
    request_start_column = _int_argument(requests, "start_column", 1)
    workbook = load_workbook(source, read_only=True, data_only=False, keep_links=False)
    try:
        sheet_names = list(workbook.sheetnames)
        next_sheet: int | None = None
        if sheet_name is not None:
            selected = [workbook[sheet_name]]
        else:
            end = sheet_offset + max_sheets
            selected = list(workbook.worksheets[sheet_offset:end])
            next_sheet = end if end < len(sheet_names) else None
        budget = _GridBudget(
            characters=min(_int_argument(requests, "max_characters", 8_000), _MAX_GRID_CHARACTERS)
        )
        previews: list[_TablePreview] = []
        for index, worksheet in enumerate(selected):
            if budget.cells == 0:
                # 共享预算耗尽:本页到此为止,下一张表留给下一次 sheet_offset 页。
                if sheet_name is None:
                    next_sheet = sheet_offset + index
                break
            worksheet.reset_dimensions()
            records = worksheet.iter_rows()
            try:
                preview = _preview_grid(
                    worksheet.title,
                    records,
                    requests,
                    excel=True,
                    budget=budget,
                    # start_row/start_column 只对被选中的第一张表生效;
                    # 其余表从第 1 行/第 1 列开始,续页才不会跳掉后续表开头。
                    start_row=request_start_row if index == 0 else 1,
                    start_column=request_start_column if index == 0 else 1,
                )
            finally:
                records.close()
            previews.append(preview)
            if preview.next_row is not None or preview.next_column is not None:
                # 游标契约:被行/列截断的表必须是本页返回的最后一张,
                # next_sheet_offset 指向它自己(先用 next_row/next_column 读完)。
                if sheet_name is None:
                    next_sheet = sheet_offset + index
                break
        if sheet_name is None and next_sheet is not None:
            # 同一张表上的 sheet 游标只有在该表仍有前进的分页游标时才合法。
            if next_sheet == sheet_offset:
                assert previews and (
                    previews[-1].next_row is not None or previews[-1].next_column is not None
                ), "same-sheet sheet cursor requires an advancing table cursor"
            else:
                assert next_sheet > sheet_offset, "sheet cursor must not move backwards"
    finally:
        workbook.close()
    return _table_output(previews, next_sheet)


def _inspect_delimited(
    source: BinaryIO,
    name: str,
    requests: Mapping[str, JsonValue],
    file_format: Literal["csv", "tsv"],
) -> JsonValue:
    delimiter = "\t" if file_format == "tsv" else ","
    _raise_csv_field_limit()
    with TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(_CSV_SNIFF_CHARACTERS)
        stream.seek(0)
        if file_format == "csv" and sample:
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                pass
        preview = _preview_grid(
            name,
            csv.reader(stream, delimiter=delimiter, strict=True),
            requests,
            excel=False,
            budget=_GridBudget(
                characters=min(
                    _int_argument(requests, "max_characters", 8_000), _MAX_GRID_CHARACTERS
                )
            ),
            start_row=_int_argument(requests, "start_row", 1),
            start_column=_int_argument(requests, "start_column", 1),
        )
    return _table_output([preview], None)


def _inspect_pdf(
    source: BinaryIO,
    requests: Mapping[str, JsonValue],
    size_bytes: int,
) -> tuple[JsonValue, ToolError | None]:
    max_pages = _int_argument(requests, "max_pages", 10)
    max_characters = _int_argument(requests, "max_characters", 8_000)
    data = source.read(size_bytes + 1)
    if len(data) != size_bytes:
        raise ValueError("PDF changed while being read")
    document: Any = pymupdf.open(stream=data, filetype="pdf")  # type: ignore[no-untyped-call]
    try:
        if document.needs_pass:
            raise ValueError("encrypted PDF requires a password")
        page_count = document.page_count
        pages: list[str] = []
        remaining = max_characters
        truncated = False
        error = None
        for index in range(min(page_count, max_pages)):
            if remaining <= 0:
                break
            try:
                text = document.load_page(index).get_text("text")
            except Exception as exc:  # noqa: BLE001 - preserve completed pages even on a parser failure.
                if not pages:
                    raise
                error = ToolError("parse_error", f"Page {index + 1}: {_bounded_error(exc)}")
                break
            preview = text[:remaining]
            pages.append(preview)
            truncated |= len(preview) < len(text)
            remaining -= len(preview)
    finally:
        document.close()
    return {"page_count": page_count, "text": "".join(pages), "truncated": truncated or len(pages) < page_count}, error


def _inspect_json(source: BinaryIO, requests: Mapping[str, JsonValue]) -> JsonValue:
    limit = _int_argument(requests, "max_characters", 8000)
    with TextIOWrapper(source, encoding="utf-8-sig") as stream:
        value = json.load(stream)
    try:
        rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError as exc:
        raise ValueError("JSON contains NaN/Infinity, which is not valid JSON and cannot be previewed") from exc
    return {"text": rendered[:limit], "truncated": len(rendered) > limit}


def _preview_grid(
    name: str,
    records: Iterable[Sequence[object]],
    requests: Mapping[str, JsonValue],
    *,
    excel: bool,
    budget: _GridBudget,
    start_row: int,
    start_column: int,
) -> _TablePreview:
    """按 1-based 源坐标限界网格;不解释行语义、不信任 XLSX 声明尺寸。

    ``start_row``/``start_column`` 由调用方显式给出:多 sheet 分页时只有第一张
    被选表继承请求里的起点,其余表从第 1 行/第 1 列开始(否则续页会跳过后续表开头)。
    """
    max_rows = _int_argument(requests, "max_rows", 10)
    max_columns = _int_argument(requests, "max_columns", 20)

    width_limit = min(max_columns, budget.cells)
    row_limit = min(max_rows, budget.cells // width_limit)
    assert width_limit >= 1 and row_limit >= 1  # 共享预算只在完全耗尽时才停

    rows: list[list[str]] = []
    shortened: list[tuple[int, int]] = []
    total_rows = total_columns = page_columns = 0
    more_rows = False
    for row_number, record in enumerate(records, start=1):
        if row_number >= start_row and len(rows) == row_limit:
            more_rows = True
            break
        total_rows = row_number
        total_columns = max(total_columns, len(record))
        if row_number < start_row:
            continue
        page_columns = max(page_columns, len(record))
        values: list[str] = []
        begin = start_column - 1
        for column, cell in enumerate(record[begin : begin + width_limit], start_column):
            value = getattr(cell, "value", None) if excel else cell
            rendered, was_shortened = budget.text(value)
            if was_shortened:
                shortened.append((row_number, column))
            values.append(rendered)
        rows.append(values)

    width = min(width_limit, max(0, page_columns - start_column + 1))
    budget.reserve(len(rows), width)
    for values in rows:
        values.extend([""] * (width - len(values)))
    next_column = start_column + width if page_columns >= start_column + width else None
    next_row = start_row + len(rows) if more_rows else None
    # Task 10 教训:截断必须伴随前进的游标;断言把"截断但不前进"变成不可能。
    if more_rows:
        assert next_row is not None and next_row > start_row, "row truncation must advance"
    if next_column is not None:
        assert next_column > start_column, "column truncation must advance"
    truncated_cells = list(shortened)
    if more_rows:
        truncated_cells.append((cast(int, next_row), start_column))
    if next_column is not None:
        truncated_cells.append((start_row, next_column))
    return _TablePreview(
        name=name,
        rows=rows,
        row_count=None if more_rows else total_rows,
        column_count=None if more_rows else total_columns,
        next_row=next_row,
        next_column=next_column,
        truncated_cells=truncated_cells,
        truncated=more_rows or next_column is not None or bool(shortened),
    )


def _int_argument(
    requests: Mapping[str, JsonValue], name: str, default: int
) -> int:
    value = requests.get(name)
    return default if value is None else cast("int", value)


def _optional_str(requests: Mapping[str, JsonValue], name: str) -> str | None:
    value = requests.get(name)
    return None if value is None else cast("str", value)


def _format_from_path(path: Path) -> _Format:
    suffix = path.suffix.casefold()
    if suffix == ".xlsx":
        return "xlsx"
    if suffix == ".xlsm":
        return "xlsm"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"
    if suffix == ".json":
        return "json"
    return "unsupported"


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, ArrayFormula):
        rendered = value.text or json.dumps({"formula_type": "array", **dict(value)}, sort_keys=True)
    elif isinstance(value, DataTableFormula):
        rendered = json.dumps({"formula_type": "data_table", **dict(value)}, sort_keys=True)
    elif isinstance(value, (datetime, date, time)):
        rendered = value.isoformat()
    elif isinstance(value, float) and not math.isfinite(value):
        rendered = str(value)
    elif isinstance(value, bytes):
        rendered = f"<binary value: {len(value)} bytes>"
    else:
        rendered = str(value)
    return rendered


def _raise_csv_field_limit() -> None:
    """把 csv 模块的单字段读取上限抬到网格预算量级。

    默认 128 KiB 会让一个长文本字段把整份文件变成 data_inspection_failed,与
    "长值截断后可用 bash 读全"的描述矛盾。这是进程级设置的**单调放宽**;仍超过
    本上限的极端字段按结果返回失败,不会炸穿 turn。
    """
    if csv.field_size_limit() < _MAX_CSV_FIELD_CHARACTERS:
        csv.field_size_limit(_MAX_CSV_FIELD_CHARACTERS)


def _bounded_error(error: Exception) -> str:
    message = " ".join(str(error).split()) or type(error).__name__
    return message[:_MAX_ERROR_CHARACTERS]


__all__ = ["create_inspect_data_file_tool"]
