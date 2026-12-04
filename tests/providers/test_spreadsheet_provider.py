import re
import zipfile

import pytest
from openpyxl import Workbook

from marker.providers.spreadsheet import SpreadSheetProvider

pytestmark = pytest.mark.cpu


def _write_workbook(path, cached_totals: dict[str, str] | None = None):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Region", "Q1", "Q2"])
    sheet.append(["North", 10, 20])
    sheet.append(["South", 30, 40])
    sheet.append(["Total", "=SUM(B2:B3)", "=SUM(C2:C3)"])
    sheet.merge_cells("A5:C5")
    sheet["A5"] = '=CONCAT("Q1 total: ", B4)'
    workbook.save(path)

    if cached_totals:
        # openpyxl cannot calculate formulas; store the results Excel would have cached.
        with zipfile.ZipFile(path) as zf:
            parts = {name: zf.read(name) for name in zf.namelist()}
        xml = parts["xl/worksheets/sheet1.xml"].decode()
        for formula, value in cached_totals.items():
            # a text result is stored with t="str"
            cell_type = "" if value.isdigit() else ' t="str"'
            xml = re.sub(
                rf"(<c r=\"[A-Z]+\d+\")>{re.escape(f'<f>{formula}</f>')}<v></v>",
                rf"\1{cell_type}><f>{formula}</f><v>{value}</v>",
                xml,
            )
        parts["xl/worksheets/sheet1.xml"] = xml.encode()
        with zipfile.ZipFile(path, "w") as zf:
            for name, data in parts.items():
                zf.writestr(name, data)


def test_xlsx_formula_cells_render_their_calculated_values(tmp_path):
    path = tmp_path / "totals.xlsx"
    _write_workbook(
        path,
        {
            "SUM(B2:B3)": "40",
            "SUM(C2:C3)": "60",
            'CONCAT("Q1 total: ", B4)': "Q1 total: 40",
        },
    )

    provider = SpreadSheetProvider.__new__(SpreadSheetProvider)
    html = provider._xlsx_to_html(str(path))

    assert "<td>Total</td><td>40</td><td>60</td>" in html
    assert '<td rowspan="1" colspan="3">Q1 total: 40</td>' in html
    assert "SUM(" not in html
    assert "CONCAT(" not in html


def test_xlsx_formula_cells_without_cached_values_keep_their_formula(tmp_path):
    path = tmp_path / "uncalculated.xlsx"
    _write_workbook(path)

    provider = SpreadSheetProvider.__new__(SpreadSheetProvider)
    html = provider._xlsx_to_html(str(path))

    assert "<td>Total</td><td>=SUM(B2:B3)</td><td>=SUM(C2:C3)</td>" in html
    assert "=CONCAT(&quot;Q1 total: &quot;, B4)" in html
