"""Read spreadsheets (.ods, .xlsx) as text: each sheet as CSV under a heading.

Standard library only: both formats are zip archives of XML. Cells come back
as the text the spreadsheet shows for .ods (its stored display text) and as
the stored value for .xlsx (shared strings, numbers, booleans, and dates as
ISO dates when the cell has a date format; formulas give their last
computed value).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import re
import zipfile
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET

SHEET_SUFFIXES = {".ods", ".xlsx"}
MAX_XML_BYTES = 64 * 1024 * 1024   # uncompressed; guards against zip bombs
MAX_REPEAT = 1000                  # .ods repeats blank rows/columns to the sheet's edge

_ODS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}
_XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


class SheetError(Exception):
    """The file isn't a spreadsheet we can read."""


def read_sheets(path) -> list[tuple[str, list[list[str]]]]:
    """Every sheet as (name, rows), trailing blank rows and columns trimmed."""
    suffix = str(path).lower().rsplit(".", 1)[-1]
    try:
        with zipfile.ZipFile(path) as z:
            sheets = list(_ods(z) if suffix == "ods" else _xlsx(z))
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
        raise SheetError(f"not a readable .{suffix} file ({e})") from None
    return [(name, _trim(rows)) for name, rows in sheets]


def sheets_as_text(path) -> str:
    """The workbook as text: '## Sheet: name (R rows × C columns)' then CSV."""
    out = []
    for name, rows in read_sheets(path):
        width = max((len(r) for r in rows), default=0)
        out.append(f"## Sheet: {name} ({len(rows)} rows × {width} columns)")
        if rows:
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(r + [""] * (width - len(r)) for r in rows)
            out.append(buf.getvalue().rstrip("\n"))
        else:
            out.append("(empty)")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n" if out else "(no sheets)\n"


def _xml(z: zipfile.ZipFile, name: str) -> ET.Element:
    info = z.getinfo(name)
    if info.file_size > MAX_XML_BYTES:
        raise SheetError(f"{name} is {info.file_size // 1024 // 1024} MB uncompressed; not reading it")
    return ET.fromstring(z.read(name))


def _trim(rows: list[list[str]]) -> list[list[str]]:
    rows = [list(r) for r in rows]
    for r in rows:
        while r and r[-1] == "":
            r.pop()
    while rows and not rows[-1]:
        rows.pop()
    return rows


# -- OpenDocument (.ods) ---------------------------------------------------------------

def _q(prefix: str, tag: str) -> str:
    return f"{{{_ODS[prefix]}}}{tag}"


def _ods_text(cell: ET.Element) -> str:
    """A cell's display text: its paragraphs, with text:s spaces, tabs and line breaks."""
    def walk(el):
        parts = [el.text or ""]
        for child in el:
            if child.tag == _q("text", "s"):
                parts.append(" " * int(child.get(_q("text", "c"), "1")))
            elif child.tag == _q("text", "tab"):
                parts.append("\t")
            elif child.tag == _q("text", "line-break"):
                parts.append("\n")
            else:
                parts.append(walk(child))
            parts.append(child.tail or "")
        return "".join(parts)
    return "\n".join(walk(p) for p in cell.iter(_q("text", "p")))


def _ods(z: zipfile.ZipFile):
    root = _xml(z, "content.xml")
    for table in root.iter(_q("table", "table")):
        rows = []
        for row in table.iter(_q("table", "table-row")):
            cells = []
            for cell in row:
                if cell.tag not in (_q("table", "table-cell"), _q("table", "covered-table-cell")):
                    continue
                n = int(cell.get(_q("table", "number-columns-repeated"), "1"))
                text = _ods_text(cell)
                cells.extend([text] * (n if text else min(n, MAX_REPEAT)))
            n = int(row.get(_q("table", "number-rows-repeated"), "1"))
            blank = not any(cells)
            rows.extend([cells] * (min(n, MAX_REPEAT) if blank else n))
        yield table.get(_q("table", "name"), "Sheet"), rows


# -- Office Open XML (.xlsx) -------------------------------------------------------------

def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


# Built-in number formats that are dates or times (ECMA-376 §18.8.30).
_DATE_FORMATS = set(range(14, 23)) | {45, 46, 47}


def _date_styles(z: zipfile.ZipFile) -> set[int]:
    """Indexes of the cell styles (the `s` attribute) whose number format is a date."""
    if "xl/styles.xml" not in z.namelist():
        return set()
    root = _xml(z, "xl/styles.xml")
    dates = set(_DATE_FORMATS)
    for f in root.iter(_XL + "numFmt"):
        code = re.sub(r'"[^"]*"|\\.|\[[^\]]*\]', "", f.get("formatCode", ""))   # drop quoted text, escapes, [colours]
        if re.search(r"[dmyhs]", code, re.I):
            dates.add(int(f.get("numFmtId")))
    xfs = root.find(_XL + "cellXfs")
    return {i for i, xf in enumerate(xfs if xfs is not None else []) if int(xf.get("numFmtId", "0")) in dates}


def _excel_date(serial: str) -> str:
    """An Excel date serial (days since 1899-12-30) as an ISO date or date-time."""
    days = float(serial)
    when = dt.datetime(1899, 12, 30) + dt.timedelta(days=days)
    if days == int(days):
        return when.date().isoformat()
    if days < 1:
        return when.time().replace(microsecond=0).isoformat()
    return when.replace(microsecond=0).isoformat(sep=" ")


def _xlsx(z: zipfile.ZipFile):
    date_styles = _date_styles(z)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in _xml(z, "xl/sharedStrings.xml").iter(_XL + "si"):
            shared.append("".join(t.text or "" for t in si.iter(_XL + "t")))
    rels = {r.get("Id"): r.get("Target") for r in _xml(z, "xl/_rels/workbook.xml.rels").iter(_PKG_REL + "Relationship")}
    for sheet in _xml(z, "xl/workbook.xml").iter(_XL + "sheet"):
        target = rels.get(sheet.get(_REL + "id"), "")
        path = target.lstrip("/") if target.startswith("/") else str(PurePosixPath("xl") / target)
        grid: dict[int, dict[int, str]] = {}
        for i, row in enumerate(_xml(z, path).iter(_XL + "row")):
            r = int(row.get("r", i + 1)) - 1
            for j, c in enumerate(row.iter(_XL + "c")):
                col = _col(c.get("r")) if c.get("r") else j
                kind = c.get("t", "n")
                v = c.find(_XL + "v")
                if kind == "inlineStr":
                    val = "".join(t.text or "" for t in c.iter(_XL + "t"))
                elif v is None:
                    continue
                elif kind == "s":
                    val = shared[int(v.text)]
                elif kind == "b":
                    val = "TRUE" if v.text == "1" else "FALSE"
                elif kind == "n" and v.text and int(c.get("s", "0")) in date_styles:
                    try:
                        val = _excel_date(v.text)
                    except (ValueError, OverflowError):
                        val = v.text
                else:
                    val = v.text or ""
                grid.setdefault(r, {})[col] = val
        height = max(grid, default=-1) + 1
        rows = []
        for r in range(height):
            cells = grid.get(r, {})
            rows.append([cells.get(c, "") for c in range(max(cells, default=-1) + 1)])
        yield sheet.get("name", "Sheet"), rows
