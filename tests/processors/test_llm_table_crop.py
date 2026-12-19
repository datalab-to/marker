from unittest.mock import Mock

import pytest
from PIL import Image

from marker.processors.llm.llm_table import LLMTableProcessor
from marker.schema.blocks import Table, TableCell
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox


@pytest.mark.cpu
@pytest.mark.parametrize(
    "batch_size, expansion, cached, expected",
    [
        (60, 0, False, [(40, 40, 160, 160)]),
        (60, 0.1, False, [(28, 28, 172, 172)]),
        (2, 0.1, False, [(28, 28, 172, 120), (28, 120, 172, 172)]),
        (1, 0.1, False, [(28, 28, 172, 80), (28, 80, 172, 120), (28, 120, 172, 172)]),
        (2, 0.0125, False, [(38, 38, 162, 120), (38, 120, 162, 162)]),
        (2, 0.1, True, [(40, 40, 160, 120), (40, 120, 160, 160)]),
    ],
)
def test_table_batch_crops(batch_size, expansion, cached, expected):
    # Each pixel identifies its position on the high-resolution page.
    image = Image.new("RGB", (200, 200))
    image.putdata([(x, y, 0) for y in range(200) for x in range(200)])
    page = PageGroup(
        page_id=0, polygon=PolygonBox.from_bbox([0, 0, 100, 100]), highres_image=image
    )
    document = Document(filepath="table.pdf", pages=[page])
    table = Table(page_id=0, polygon=PolygonBox.from_bbox([20, 20, 80, 80]))
    if cached:
        table.highres_image = image.crop((40, 40, 160, 160))
    page.add_full_block(table)
    page.add_structure(table)
    for row in range(3):
        cell = TableCell(
            page_id=0,
            row_id=row,
            col_id=0,
            rowspan=1,
            colspan=1,
            is_header=False,
            text_lines=[str(row)],
            polygon=PolygonBox.from_bbox([22, 20 + row * 20, 78, 40 + row * 20]),
        )
        page.add_full_block(cell)
        table.add_structure(cell)

    service = Mock(
        return_value={"corrected_html": "<table><tr><td>A</td><td>B</td></tr></table>"}
    )
    processor = LLMTableProcessor(
        service,
        {
            "use_llm": True,
            "max_rows_per_batch": batch_size,
            "image_expansion_ratio": expansion,
        },
    )
    processor(document)

    assert [call.args[1] for call in service.call_args_list] == [
        image.crop(box) for box in expected
    ]
