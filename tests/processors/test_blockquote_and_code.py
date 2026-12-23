import pytest

from marker.processors.blockquote import BlockquoteProcessor
from marker.processors.code import CodeProcessor
from marker.schema.blocks.code import Code
from marker.schema.blocks.text import Text
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox
from marker.schema.text.line import Line
from marker.schema.text.span import Span

pytestmark = pytest.mark.cpu


def _make_text_block(page: PageGroup, bbox: list[float], text: str, next_id: int) -> tuple[Text, int]:
    """Create a two-line Text block on ``page`` so BlockquoteProcessor evaluates it."""
    x0, y0, x1, y1 = bbox
    mid_y = (y0 + y1) / 2
    l1_poly = PolygonBox.from_bbox([x0, y0, x1, mid_y])
    l2_poly = PolygonBox.from_bbox([x0, mid_y, x1, y1])

    s1 = Span(
        polygon=l1_poly,
        text=text + "\n",
        font="Times",
        font_weight=400,
        font_size=12,
        minimum_position=0,
        maximum_position=len(text),
        formats=["plain"],
        page_id=0,
        block_id=next_id,
    )
    next_id += 1
    l1 = Line(polygon=l1_poly, page_id=0, block_id=next_id, structure=[s1.id])
    next_id += 1

    s2 = Span(
        polygon=l2_poly,
        text="second line\n",
        font="Times",
        font_weight=400,
        font_size=12,
        minimum_position=0,
        maximum_position=11,
        formats=["plain"],
        page_id=0,
        block_id=next_id,
    )
    next_id += 1
    l2 = Line(polygon=l2_poly, page_id=0, block_id=next_id, structure=[s2.id])
    next_id += 1

    tb = Text(
        polygon=PolygonBox.from_bbox(bbox),
        page_id=0,
        block_id=next_id,
        structure=[l1.id, l2.id],
    )
    next_id += 1

    for blk in (s1, l1, s2, l2, tb):
        page.children.append(blk)
    page.structure.append(tb.id)
    return tb, next_id


def _make_code_doc(line_specs: list[tuple[list[float], str]], page_width: float = 1000.0) -> tuple[Document, Code]:
    page = PageGroup(
        page_id=0,
        polygon=PolygonBox.from_bbox([0, 0, page_width, 1000]),
        children=[],
        structure=[],
    )
    next_id = 0
    line_ids = []
    for bbox, text in line_specs:
        poly = PolygonBox.from_bbox(bbox)
        span = Span(
            polygon=poly,
            text=text,
            font="Courier",
            font_weight=400,
            font_size=10,
            minimum_position=0,
            maximum_position=len(text),
            formats=["plain"],
            page_id=0,
            block_id=next_id,
        )
        next_id += 1
        line = Line(polygon=poly, page_id=0, block_id=next_id, structure=[span.id])
        next_id += 1
        page.children.extend([span, line])
        line_ids.append(line.id)

    code_block = Code(
        polygon=PolygonBox.from_bbox([0, 0, page_width, 500]),
        page_id=0,
        block_id=next_id,
        structure=line_ids,
    )
    page.children.append(code_block)
    page.structure.append(code_block.id)
    doc = Document(filepath="test.pdf", pages=[page])
    return doc, code_block


def test_blockquote_resets_level_when_following_block_exits_blockquote():
    page = PageGroup(
        page_id=0,
        polygon=PolygonBox.from_bbox([0, 0, 600, 800]),
        children=[],
        structure=[],
    )
    nid = 0
    b0, nid = _make_text_block(page, [100, 100, 500, 140], "Intro paragraph", nid)
    b1, nid = _make_text_block(page, [180, 160, 500, 200], "Quoted paragraph", nid)
    b2, nid = _make_text_block(page, [100, 220, 500, 260], "Normal paragraph", nid)

    doc = Document(filepath="test.pdf", pages=[page])
    BlockquoteProcessor({})(doc)

    assert b0.blockquote is False
    assert b0.blockquote_level == 0
    assert b1.blockquote is True
    assert b1.blockquote_level == 1
    assert b2.blockquote is False
    assert b2.blockquote_level == 0


def test_blockquote_continuation_nested_and_exit_levels():
    page = PageGroup(
        page_id=0,
        polygon=PolygonBox.from_bbox([0, 0, 600, 800]),
        children=[],
        structure=[],
    )
    nid = 0
    b0, nid = _make_text_block(page, [100, 100, 500, 140], "Body", nid)
    b1, nid = _make_text_block(page, [180, 160, 500, 200], "Quote level 1", nid)
    b2, nid = _make_text_block(page, [180, 220, 500, 260], "Quote level 1 cont", nid)
    b3, nid = _make_text_block(page, [260, 280, 500, 320], "Quote level 2", nid)
    b4, nid = _make_text_block(page, [100, 340, 500, 380], "Back to body", nid)

    doc = Document(filepath="test.pdf", pages=[page])
    BlockquoteProcessor({})(doc)

    assert (b1.blockquote, b1.blockquote_level) == (True, 1)
    assert (b2.blockquote, b2.blockquote_level) == (True, 1)
    assert (b3.blockquote, b3.blockquote_level) == (True, 2)
    assert (b4.blockquote, b4.blockquote_level) == (False, 0)


def test_code_processor_preserves_first_line_indentation():
    # avg_char_width = (90 + 20) / (9 + 2) = 10.0; line 0 is indented by 40px -> 4 spaces.
    doc, code_block = _make_code_doc(
        [
            ([140, 10, 230, 25], "return x\n"),
            ([100, 30, 120, 45], "}\n"),
        ]
    )
    CodeProcessor()(doc)
    assert code_block.code == "    return x\n}"


def test_code_processor_handles_wide_page_x_beyond_9999():
    # avg_char_width = (90 + 50) / (9 + 5) = 10.0; line 0 starts at x=12000 (> 9999).
    doc, code_block = _make_code_doc(
        [
            ([12000, 10, 12090, 25], "def f():\n"),
            ([12040, 30, 12090, 45], "pass\n"),
        ],
        page_width=15000.0,
    )
    CodeProcessor()(doc)
    assert code_block.code == "def f():\n    pass"
