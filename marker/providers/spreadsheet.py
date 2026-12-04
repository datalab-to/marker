import html as html_lib
import os
import tempfile

from marker.providers.pdf import PdfProvider
from marker.providers.utils import safe_weasyprint_url_fetcher, validate_zip_archive

css = """
@page {
    size: A4 landscape;
    margin: 1.5cm;
}

table {
    width: 100%;
    border-collapse: collapse;
    break-inside: auto;
    font-size: 10pt;
}

tr {
    break-inside: avoid;
    page-break-inside: avoid;
}

td {
    border: 0.75pt solid #000;
    padding: 6pt;
}
"""


class SpreadSheetProvider(PdfProvider):
    def __init__(self, filepath: str, config=None):
        temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        self.temp_pdf_path = temp_pdf.name
        temp_pdf.close()

        # Convert XLSX to PDF
        try:
            validate_zip_archive(filepath)
            self.convert_xlsx_to_pdf(filepath)
            super().__init__(self.temp_pdf_path, config)
        except Exception as e:
            self._cleanup_temp_pdf()
            raise RuntimeError(f"Failed to convert {filepath} to PDF: {e}") from e

    def _cleanup_temp_pdf(self):
        if getattr(self, "temp_pdf_path", None) and os.path.exists(self.temp_pdf_path):
            try:
                os.remove(self.temp_pdf_path)
            except OSError:
                pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._cleanup_temp_pdf()

    def __del__(self):
        self._cleanup_temp_pdf()

    def convert_xlsx_to_pdf(self, filepath: str):
        from weasyprint import CSS, HTML

        html = self._xlsx_to_html(filepath)

        # We convert the HTML into a PDF
        HTML(
            string=html,
            url_fetcher=safe_weasyprint_url_fetcher(),
        ).write_pdf(
            self.temp_pdf_path, stylesheets=[CSS(string=css), self.get_font_css()]
        )

    def _xlsx_to_html(self, filepath: str) -> str:
        from openpyxl import load_workbook

        # Read the values Excel last calculated, which is what the sheet displays. The
        # default mode returns a formula cell's formula ("=SUM(B2:B9)") instead.
        workbook = load_workbook(filepath, data_only=True)
        # A workbook that was never calculated (e.g. written by a library) has no cached
        # values; fall back to the formula for those cells rather than dropping them.
        formula_workbook = load_workbook(filepath)

        html = ""
        if workbook is not None:
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                escaped_sheet = html_lib.escape(str(sheet_name))
                html += (
                    f"<div><h1>{escaped_sheet}</h1>"
                    + self._excel_to_html_table(sheet, formula_workbook[sheet_name])
                    + "</div>"
                )
        else:
            raise ValueError("Invalid XLSX file")
        return html

    @staticmethod
    def _get_merged_cell_ranges(sheet):
        merged_info = {}
        for merged_range in sheet.merged_cells.ranges:
            min_col, min_row, max_col, max_row = merged_range.bounds
            merged_info[(min_row, min_col)] = {
                "rowspan": max_row - min_row + 1,
                "colspan": max_col - min_col + 1,
                "range": merged_range,
            }
        return merged_info

    @staticmethod
    def _cell_html(cell, formula_sheet=None) -> str:
        value = cell.value
        if value is None and formula_sheet is not None:
            value = formula_sheet.cell(row=cell.row, column=cell.column).value
        return html_lib.escape(str(value)) if value is not None else ""

    def _excel_to_html_table(self, sheet, formula_sheet=None):
        merged_cells = self._get_merged_cell_ranges(sheet)

        html = "<table>"

        # Track cells we should skip due to being part of a merge range
        skip_cells = set()

        for row_idx, row in enumerate(sheet.rows, 1):
            html += "<tr>"
            for col_idx, cell in enumerate(row, 1):
                if (row_idx, col_idx) in skip_cells:
                    continue

                # Check if this cell is the start of a merged range
                merge_info = merged_cells.get((row_idx, col_idx))
                if merge_info:
                    # Add cells to skip
                    for r in range(row_idx, row_idx + merge_info["rowspan"]):
                        for c in range(col_idx, col_idx + merge_info["colspan"]):
                            if (r, c) != (row_idx, col_idx):
                                skip_cells.add((r, c))

                    # Add merged cell with rowspan/colspan
                    value = self._cell_html(cell, formula_sheet)
                    html += f'<td rowspan="{merge_info["rowspan"]}" colspan="{merge_info["colspan"]}">{value}'
                else:
                    # Regular cell
                    value = self._cell_html(cell, formula_sheet)
                    html += f"<td>{value}"

                html += "</td>"
            html += "</tr>"
        html += "</table>"
        return html
