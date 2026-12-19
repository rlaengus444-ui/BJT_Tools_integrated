"""In-memory worksheet validation. No Excel process or disk workbook is used."""
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import unittest
from xml.sax.saxutils import escape
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ir_feedback import excel_workbook as workbook


SPEC = workbook.WorkbookSpec("fixture.xlsx", "Main", "B13", "C13", "D13", "B5", "A13")
NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def fixture(formula="B13+C13", extra="", *, other="1", recommendation=None):
    data = BytesIO()
    if recommendation is None:
        recommendation = "<f>" + escape(formula) + "</f>"
    with zipfile.ZipFile(data, 'w') as book:
        book.writestr("xl/workbook.xml", f"""<workbook {NS}
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
          <sheets><sheet name="Main" r:id="r1"/><sheet name="A's" r:id="r2"/></sheets></workbook>""")
        book.writestr("xl/_rels/workbook.xml.rels", """<Relationships>
          <Relationship Id="r1" Target="worksheets/sheet1.xml"/>
          <Relationship Id="r2" Target="worksheets/sheet2.xml"/></Relationships>""")
        book.writestr("xl/worksheets/sheet1.xml", f"""<worksheet {NS}>
          <sheetData><row><c r="D13">{recommendation}</c>{extra}</row></sheetData></worksheet>""")
        book.writestr("xl/worksheets/sheet2.xml", f"""<worksheet {NS}>
          <sheetData><row><c r="A1"><f>{escape(other)}</f></c></row></sheetData></worksheet>""")
    return data.getvalue()


class WorkbookValidationTests(unittest.TestCase):
    def test_quoted_literals_and_escaped_sheet_names(self):
        for formula in ('IF(B13,"A14! B99 #REF! BAD()",C13)', 'IF(B13,"a""!""b",C13)',
                        "'A''s'!$B$14+Main!C13", "SUM($B$5:B13)"):
            with self.subTest(formula=formula):
                raw = fixture(formula)
                self.assertEqual(dict(first_row=13, last_row=13, max_column=4, sheet="Main",
                                      sha256=hashlib.sha256(raw).hexdigest()), workbook.inspect_workbook(SPEC, raw))
        self.assertEqual({"a's"}, workbook._referenced_sheets("'A''s'!$B$14"))
        self.assertEqual(set(), workbook._referenced_sheets(None))

    def test_unsafe_references_remain_errors(self):
        cases = [
            (fixture("A14"), "미래 층"),
            (fixture("SUM(B13:$B$14)"), "미래 층"),
            (fixture("'main'!$A$14"), "미래 층"),
            (fixture("'A''s'!A1", other="Main!B5"), "다른 시트"),
            (fixture("'A''s'!A1", other="'Main'!A3:C12"), "다른 시트"),
            (fixture("'A''s'!A1", other="Main!C13"), "다른 시트"),
            (fixture("Main:Other!A1"), "3차원"),
            (fixture("Missing!A1"), "참조한 워크시트"),
            (fixture("!A1"), "확인할 수 없는 워크시트"),
            (fixture("[external]A1"), "외부 참조"),
            (fixture("NOW()"), "지원하지 않는 Excel 함수"),
            (fixture(other="NOW()"), "지원하지 않는 Excel 함수"),
        ]
        for raw, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                workbook.inspect_workbook(SPEC, raw)

    def test_only_direct_children_in_the_spreadsheet_namespace_are_cell_values(self):
        for formula in ('<f xmlns="urn:other">1</f>', '<nested><f>1</f></nested>', '<v>1</v>'):
            with self.subTest(formula=formula), self.assertRaisesRegex(ValueError, "권장 IR 시작 셀"):
                workbook.inspect_workbook(SPEC, fixture(recommendation=formula))
        for extra, reason in (('<c r="C13"><f>1</f></c>', "입력 및 목표"),
                              ('<c r="B14"><f>1</f></c>', "층별 입력 열"),
                              ('<c r="E13"><v>0</v></c>', "지정하지 않은"),
                              ('<c r="E13"><is><t>1</t></is></c>', "지정하지 않은")):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, reason):
                workbook.inspect_workbook(SPEC, fixture(extra=extra))
        raw = fixture(extra='<c r="E13"><v xmlns="urn:other">1</v><ext><is/></ext></c>')
        self.assertEqual(5, workbook.inspect_workbook(SPEC, raw)["max_column"])
