from types import SimpleNamespace

import pytest

from marker.schema.blocks import BlockOutput
from marker.schema.polygon import PolygonBox
from marker.schema.text.line import Line

pytestmark = pytest.mark.cpu


def render_line(line_html: str, next_line_text: str) -> str:
    polygon = PolygonBox.from_bbox([0, 0, 10, 10])
    line = Line(polygon=polygon, page_id=0, block_id=0)
    next_line = Line(polygon=polygon, page_id=0, block_id=1)
    document = SimpleNamespace(
        get_block=lambda _: SimpleNamespace(raw_text=lambda _: next_line_text)
    )
    child = BlockOutput(html=line_html, polygon=polygon, id=line.id, children=[])
    return line.assemble_html(document, [child], [line.id, next_line.id], None)


@pytest.mark.parametrize(
    "line_html, next_line_text, expected",
    [
        # Regression for #458: Chinese and Japanese lines join without a space.
        ("因此会在 ", "页面上换行\n", "因此会在"),
        ("定めるもので ", "あり、すべての\n", "定めるもので"),
        ("勤務条件、 ", "休暇、賃金\n", "勤務条件、"),
        ("<b>東京 </b>", "大阪\n", "<b>東京</b>"),
        # Korean, English and mixed breaks are word boundaries and keep the space.
        ("한국어 ", "문단은\n", "한국어 "),
        ("enough to wrap ", "across lines\n", "enough to wrap "),
        ("東京 ", "Tokyo\n", "東京 "),
        ("Tokyo ", "東京\n", "Tokyo "),
    ],
)
def test_line_break_spacing(line_html, next_line_text, expected):
    assert render_line(line_html, next_line_text) == expected
