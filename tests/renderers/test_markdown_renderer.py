import pytest

from marker.renderers.markdown import MarkdownRenderer
from marker.schema import BlockTypes
from marker.schema.blocks import TableCell


@pytest.mark.config({"page_range": [0], "disable_ocr": True})
def test_markdown_renderer(pdf_document):
    renderer = MarkdownRenderer()
    md = renderer(pdf_document).markdown

    # Verify markdown
    assert "# Subspace Adversarial Training" in md


@pytest.mark.config({"page_range": [0]})
def test_markdown_renderer_auto_ocr(pdf_document):
    renderer = MarkdownRenderer()
    md = renderer(pdf_document).markdown

    # Verify markdown
    assert "Subspace Adversarial Training" in md


@pytest.mark.config({"page_range": [0, 1], "paginate_output": True})
def test_markdown_renderer_pagination(pdf_document):
    renderer = MarkdownRenderer({"paginate_output": True})
    md = renderer(pdf_document).markdown

    assert "\n\n{0}-" in md
    assert "\n\n{1}-" in md


@pytest.mark.config({"page_range": [0, 1], "paginate_output": True})
def test_markdown_renderer_pagination_blank_last_page(pdf_document):
    # Clear all children and structure from the last page to simulate a blank page
    last_page = pdf_document.pages[-1]
    last_page.children = []
    last_page.structure = []

    renderer = MarkdownRenderer({"paginate_output": True})
    md = renderer(pdf_document).markdown

    # Should end with pagination marker and preserve trailing newlines
    assert md.endswith("}\n\n") or md.endswith(
        "}------------------------------------------------\n\n"
    )


@pytest.mark.config({"page_range": [0, 1]})
def test_markdown_renderer_metadata(pdf_document):
    renderer = MarkdownRenderer({"paginate_output": True})
    metadata = renderer(pdf_document).metadata
    assert "table_of_contents" in metadata


@pytest.mark.config({"page_range": [0, 1]})
def test_markdown_renderer_images(pdf_document):
    renderer = MarkdownRenderer({"extract_images": False})
    markdown_output = renderer(pdf_document)

    assert len(markdown_output.images) == 0
    assert "![](" not in markdown_output.markdown


@pytest.mark.config({"page_range": [5]})
def test_markdown_renderer_tables(pdf_document):
    table = pdf_document.contained_blocks((BlockTypes.Table,))[0]
    page = pdf_document.pages[0]

    cell = TableCell(
        polygon=table.polygon,
        text_lines=["54<i>.45</i>67<br>89<math>x</math>"],
        rowspan=1,
        colspan=1,
        row_id=0,
        col_id=0,
        is_header=False,
        page_id=page.page_id,
    )
    page.add_full_block(cell)
    table.structure = []
    table.add_structure(cell)

    renderer = MarkdownRenderer()
    md = renderer(pdf_document).markdown
    assert "54 <i>.45</i> 67<br>89 $x$" in md


@pytest.mark.cpu
@pytest.mark.parametrize(
    "bad_html",
    [
        '<img alt="unterminated attribute quote',
        "<style>body { color: red;",
        "<script>var x = 1;",
        "<!-- unclosed html comment",
    ],
)
def test_markdown_renderer_malformed_block_does_not_truncate_document(bad_html):
    from marker.schema.blocks import Text
    from marker.schema.document import Document
    from marker.schema.groups.page import PageGroup
    from marker.schema.polygon import PolygonBox

    bbox = PolygonBox.from_bbox([0, 0, 612, 792])
    page0 = PageGroup(page_id=0, polygon=bbox)
    b0 = page0.add_block(Text, PolygonBox.from_bbox([10, 10, 200, 40]))
    b0.html = "<p>Page zero intro</p>"
    b1 = page0.add_block(Text, PolygonBox.from_bbox([10, 50, 200, 80]))
    b1.html = bad_html
    b2 = page0.add_block(Text, PolygonBox.from_bbox([10, 90, 200, 120]))
    b2.html = "<p>Same page trailing paragraph</p>"
    page0.structure = [b0.id, b1.id, b2.id]

    page1 = PageGroup(page_id=1, polygon=bbox)
    b3 = page1.add_block(Text, PolygonBox.from_bbox([10, 10, 200, 40]))
    b3.html = "<p>Next page content survives</p>"
    page1.structure = [b3.id]

    doc = Document(filepath="malformed.pdf", pages=[page0, page1])
    md = MarkdownRenderer()(doc).markdown

    assert "Page zero intro" in md
    assert "Same page trailing paragraph" in md
    assert "Next page content survives" in md


@pytest.mark.cpu
def test_markdown_renderer_preserves_pagination_and_cross_page_continuation():
    from marker.schema.blocks import Text
    from marker.schema.document import Document
    from marker.schema.groups.page import PageGroup
    from marker.schema.polygon import PolygonBox

    bbox = PolygonBox.from_bbox([0, 0, 612, 792])
    page0 = PageGroup(page_id=0, polygon=bbox)
    b0 = page0.add_block(Text, PolygonBox.from_bbox([10, 10, 200, 40]))
    b0.html = '<p class="has-continuation" block-type="Text">hyphen-</p>'
    page0.structure = [b0.id]

    page1 = PageGroup(page_id=1, polygon=bbox)
    b1 = page1.add_block(Text, PolygonBox.from_bbox([10, 10, 200, 40]))
    b1.html = "<p>ated word</p>"
    page1.structure = [b1.id]

    doc = Document(filepath="continuation.pdf", pages=[page0, page1])
    assert MarkdownRenderer()(doc).markdown == "hyphenated word"

    paginated = MarkdownRenderer({"paginate_output": True})(doc).markdown
    assert "\n\n{0}------------------------------------------------\n\n" in paginated
    assert "\n\n{1}------------------------------------------------\n\n" in paginated
