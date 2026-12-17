import pytest

from marker.renderers.json import JSONRenderer
from marker.renderers.markdown import MarkdownRenderer
from marker.schema.polygon import PolygonBox


@pytest.mark.config({"page_range": [0]})
@pytest.mark.filename("A17_FlightPlan.pdf")
def test_disable_extract_images(pdf_document):
    renderer = MarkdownRenderer({"extract_images": False})
    md = renderer(pdf_document).markdown

    # Verify markdown
    assert "jpeg" not in md


@pytest.mark.config({"page_range": [0]})
@pytest.mark.filename("A17_FlightPlan.pdf")
def test_extract_images(pdf_document):
    renderer = MarkdownRenderer()
    md = renderer(pdf_document).markdown

    # Verify markdown
    assert "jpeg" in md


@pytest.mark.config({"page_range": [0]})
@pytest.mark.filename("A17_FlightPlan.pdf")
def test_zero_area_image_is_skipped(pdf_document):
    picture = next(
        block
        for block in pdf_document.pages[0].children
        if block.block_type in MarkdownRenderer.image_blocks
    )
    x0, y0, _, y1 = picture.polygon.bbox
    picture.polygon = PolygonBox.from_bbox([x0, y0, x0, y1])

    rendered = MarkdownRenderer()(pdf_document)
    assert not any(picture.id.to_path() in name for name in rendered.images)
    assert picture.id.to_path() not in rendered.markdown

    def image_ids(block):
        ids = set(block.images or {})
        for child in block.children or []:
            ids |= image_ids(child)
        return ids

    pages = JSONRenderer()(pdf_document).children
    assert str(picture.id) not in set().union(*(image_ids(page) for page in pages))
