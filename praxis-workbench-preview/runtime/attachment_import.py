"""Turn desktop-selected files into bounded UTF-8 attachments."""

from __future__ import annotations

import csv
from base64 import b64decode
from io import BytesIO, StringIO
from pathlib import PurePath
from zipfile import ZipFile

import pymupdf
from lxml import etree
from openpyxl import load_workbook

from praxis.protocol.attachments import MAX_ATTACHMENT_BYTES

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".tiff", ".tif"}
MAX_IMPORT_BYTES = 8 * 1024 * 1024
MAX_BATCH_BYTES = 16 * 1024 * 1024
_EXCEL_NOTE = "\n[工作簿过大，附件仅包含已提取的表格内容。]\n".encode()
_TEXT_NOTE = "\n[文档文字过多，已截断。]\n".encode()
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _check_archive(archive: ZipFile) -> None:
    entries = archive.infolist()
    if len(entries) > 2048 or sum(entry.file_size for entry in entries) > 64 * 1024 * 1024:
        raise ValueError("文档解压后过大，请选择较小的文件。")


def _document_text(data: bytes, suffix: str) -> bytes:
    output = bytearray()
    limit = MAX_ATTACHMENT_BYTES - len(_TEXT_NOTE)

    def append(text: str) -> bool:
        block = (text + "\n").encode()
        available = limit - len(output)
        if len(block) <= available:
            output.extend(block)
            return True
        output.extend(block[:available].decode(errors="ignore").encode())
        output.extend(_TEXT_NOTE)
        return False

    try:
        if suffix == ".pdf":
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass:
                    raise ValueError("请先解锁 PDF。")
                for page in document:
                    text = page.get_text()
                    if text.strip() and not append(text):
                        break
        else:
            with ZipFile(BytesIO(data)) as archive:
                _check_archive(archive)
                with archive.open("word/document.xml") as stream:
                    for _, paragraph in etree.iterparse(
                        stream, events=("end",), resolve_entities=False, no_network=True,
                    ):
                        if paragraph.tag == _WORD + "p":
                            text = "".join(node.text or "" for node in paragraph.iter(_WORD + "t"))
                            if text and not append(text):
                                break
                            paragraph.clear()
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 — document parsers signal corrupt input in several ways
        raise ValueError("无法读取该文档，请检查文件格式。") from exc
    if not output.strip():
        raise ValueError("文档中没有可提取的文字。可将扫描页作为图片拖入识别。")
    return bytes(output)


def _workbook_text(data: bytes) -> bytes:
    try:
        with ZipFile(BytesIO(data)) as archive:
            _check_archive(archive)
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=False, keep_links=False)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 — workbook parsers raise several errors for non-Excel data
        raise ValueError("无法打开此 Excel 文件，请确认它是有效的 .xlsx 工作簿。") from exc

    output = bytearray("Excel 工作簿。首列是原行号，公式按原文保留。\n".encode())
    limit = MAX_ATTACHMENT_BYTES - len(_EXCEL_NOTE)
    partial = False
    line = StringIO()
    writer = csv.writer(line, delimiter="\t", lineterminator="\n")
    try:
        partial = len(workbook.worksheets) > 12
        for sheet in workbook.worksheets[:12]:
            title = f"\n工作表 {sheet.title}\n".encode()
            if len(output) + len(title) > limit:
                partial = True
                break
            output.extend(title)
            partial |= (sheet.max_column or 0) > 80
            rows = sheet.iter_rows(max_col=80, values_only=True)
            try:
                for number, cells in enumerate(rows, 1):
                    if number > 2000:
                        partial = True
                        break
                    last = next((i for i in range(len(cells), 0, -1) if cells[i - 1] is not None), 0)
                    if not last:
                        continue
                    writer.writerow((number, *cells[:last]))
                    encoded = line.getvalue().encode()
                    line.seek(0)
                    line.truncate()
                    if len(output) + len(encoded) > limit:
                        output.extend(_EXCEL_NOTE)
                        return bytes(output)
                    output.extend(encoded)
            finally:
                rows.close()
    except Exception as exc:  # noqa: BLE001 — source cells are decoded lazily by the workbook reader
        raise ValueError("无法读取此 Excel 文件的工作表。") from exc
    finally:
        workbook.close()
    if partial:
        output.extend(_EXCEL_NOTE)
    return bytes(output)


def desktop_attachments(files: list[dict]) -> list[tuple[str, bytes]]:
    total = 0
    prepared = []
    for file in files:
        name, encoded = file["name"], file["data"]
        if not isinstance(name, str) or not isinstance(encoded, str):
            raise ValueError("附件格式无效。")
        suffix = PurePath(name).suffix.lower()
        image_text = file.get("kind") == "image-text" and suffix in IMAGE_SUFFIXES
        if suffix in IMAGE_SUFFIXES and not image_text:
            raise ValueError("请将图片拖入工作台，或从附件按钮选择。")
        workbook = suffix in {".xlsx", ".xlsm"}
        document = suffix in {".docx", ".pdf"}
        limit = MAX_IMPORT_BYTES if workbook or document else MAX_ATTACHMENT_BYTES
        if len(encoded) > 4 * ((limit + 2) // 3):
            raise ValueError("文档附件最多 8 MiB，纯文本附件最多 64 KiB。")
        data = b64decode(encoded, validate=True)
        total += len(data)
        if len(data) > limit or total > MAX_BATCH_BYTES:
            raise ValueError("附件超过大小限制。请减少文件数量或拆分文档。")
        if workbook:
            data = _workbook_text(data)
        elif document:
            data = _document_text(data, suffix)
        prepared.append((name, data))
    return prepared
