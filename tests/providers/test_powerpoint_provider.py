import pytest
from pptx import Presentation
from pptx.util import Inches

from marker.providers.powerpoint import PowerPointProvider

pytestmark = pytest.mark.cpu


def _provider():
    return PowerPointProvider.__new__(PowerPointProvider)


def _add_line_break(paragraph, text):
    paragraph.add_line_break()
    paragraph.add_run().text = text


def test_pptx_text_keeps_line_breaks_between_words():
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    frame = slide.shapes.add_textbox(
        Inches(1), Inches(1), Inches(4), Inches(1)
    ).text_frame
    frame.text = "Revenue grew 10%"
    _add_line_break(frame.paragraphs[0], "Costs fell 5%")
    bullet = frame.add_paragraph()
    bullet.text = "Ada Lovelace"
    bullet.level = 1
    _add_line_break(bullet, "Analyst & <lead>")

    html = _provider()._handle_text(slide.shapes[0])

    assert html == (
        "<p>Revenue grew 10%<br>Costs fell 5%</p>"
        "<ul><li>Ada Lovelace<br>Analyst &amp; &lt;lead&gt;</li></ul>"
    )


def test_pptx_table_cells_keep_line_breaks_and_paragraphs():
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    table = slide.shapes.add_table(
        1, 2, Inches(1), Inches(1), Inches(4), Inches(1)
    ).table
    table.cell(0, 0).text = "Name"
    _add_line_break(table.cell(0, 0).text_frame.paragraphs[0], "Title")
    table.cell(0, 1).text = "first paragraph"
    table.cell(0, 1).text_frame.add_paragraph().text = "second paragraph"

    html = _provider()._handle_table(slide.shapes[0])

    assert "<td>Name<br>Title</td>" in html
    assert "<td>first paragraph<br>second paragraph</td>" in html
