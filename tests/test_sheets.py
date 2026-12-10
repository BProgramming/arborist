"""Spreadsheets through read_file: .ods and .xlsx as CSV, one section per sheet."""
from __future__ import annotations

import zipfile

import pytest

from sheets import SheetError, read_sheets, sheets_as_text

ODS_CONTENT = """<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:spreadsheet>
 <table:table table:name="Cards">
  <table:table-row><table:table-cell><text:p>Name</text:p></table:table-cell>
   <table:table-cell><text:p>Cost</text:p></table:table-cell></table:table-row>
  <table:table-row><table:table-cell><text:p>Bolt,<text:s text:c="2"/>red</text:p></table:table-cell>
   <table:table-cell office:value-type="float" office:value="1"><text:p>1</text:p></table:table-cell>
   <table:table-cell table:number-columns-repeated="16382"/></table:table-row>
  <table:table-row table:number-rows-repeated="3"><table:table-cell table:number-columns-repeated="2"/></table:table-row>
  <table:table-row><table:table-cell table:number-columns-repeated="2"><text:p>x</text:p></table:table-cell></table:table-row>
  <table:table-row table:number-rows-repeated="1048570"><table:table-cell table:number-columns-repeated="16384"/></table:table-row>
 </table:table>
 <table:table table:name="Empty"/>
</office:spreadsheet></office:body></office:document-content>"""

XL = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
XLSX_FILES = {
    "xl/workbook.xml": f'<workbook {XL} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                       '<sheets><sheet name="Deck" sheetId="1" r:id="rId1"/></sheets></workbook>',
    "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                  '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
    "xl/styles.xml": f'<styleSheet {XL}><numFmts><numFmt numFmtId="164" formatCode="[Red]dd/mm/yyyy"/></numFmts>'
                     '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="2"/></cellXfs></styleSheet>',
    "xl/sharedStrings.xml": f'<sst {XL}><si><t>Name</t></si><si><r><t>Light</t></r><r><t>ning</t></r></si></sst>',
    "xl/worksheets/sheet1.xml": f'<worksheet {XL}><sheetData>'
                                '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>Note</t></is></c></row>'
                                '<row r="3"><c r="A3" t="s"><v>1</v></c><c r="B3"><v>2.5</v></c><c r="C3" t="b"><v>1</v></c></row>'
                                '<row r="4"><c r="A4" s="1"><v>45413</v></c><c r="B4" s="2"><v>45413.5</v></c>'
                                '<c r="C4" s="3"><v>45413</v></c></row>'
                                '</sheetData></worksheet>',
}


@pytest.fixture
def ods(ws_root):
    p = ws_root / "cards.ods"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet")
        z.writestr("content.xml", ODS_CONTENT)
    return p


@pytest.fixture
def xlsx(ws_root):
    p = ws_root / "deck.xlsx"
    with zipfile.ZipFile(p, "w") as z:
        for name, data in XLSX_FILES.items():
            z.writestr(name, data)
    return p


def test_ods_sheets_and_repeats(ods):
    (name, rows), (name2, rows2) = read_sheets(ods)
    assert name == "Cards" and name2 == "Empty" and rows2 == []
    # Spaces kept, blank runs kept between data, the sheet's blank edge trimmed.
    assert rows == [["Name", "Cost"], ["Bolt,  red", "1"], [], [], [], ["x", "x"]]


def test_xlsx_shared_inline_bool_and_gaps(xlsx):
    assert read_sheets(xlsx) == [("Deck", [["Name", "", "Note"], [], ["Lightning", "2.5", "TRUE"],
                                          ["2024-05-01", "2024-05-01 12:00:00", "45413"]])]


def test_text_is_csv_per_sheet(ods):
    text = sheets_as_text(ods)
    assert text.startswith("## Sheet: Cards (6 rows × 2 columns)\nName,Cost\n\"Bolt,  red\",1\n")
    assert "## Sheet: Empty (0 rows × 0 columns)\n(empty)" in text


def test_read_file_returns_sheets_but_they_cannot_be_edited(ws_root, make_toolbox, xlsx):
    tb = make_toolbox()
    out = tb.call("read_file", {"path": "deck.xlsx"}).content
    assert "## Sheet: Deck" in out and "Lightning,2.5,TRUE" in out
    before = xlsx.read_bytes()
    edit = tb.call("edit_file", {"path": "deck.xlsx", "old_string": "Lightning", "new_string": "Bolt"}).content
    assert edit.startswith("error:") and xlsx.read_bytes() == before


def test_not_a_spreadsheet(ws_root, make_toolbox):
    (ws_root / "bad.ods").write_text("hello")
    with pytest.raises(SheetError):
        read_sheets(ws_root / "bad.ods")
    out = make_toolbox().call("read_file", {"path": "bad.ods"}).content
    assert "not a readable .ods file" in out
