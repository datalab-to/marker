import pytest
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw

from marker.output import save_output
from marker.renderers.markdown import MarkdownRenderer
from marker.schema.blocks import Picture
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox

pytestmark = pytest.mark.cpu


def image_document():
    image = Image.new("RGB", (1200, 800), "white")
    ImageDraw.Draw(image).line((100, 50, 1100, 750), fill="black", width=8)
    polygon = PolygonBox.from_bbox([0, 0, 600, 400])
    page = PageGroup(
        page_id=0, polygon=polygon, children=[], structure=[], highres_image=image
    )
    picture = page.add_block(Picture, polygon)
    page.add_structure(picture)
    return Document(filepath="synthetic.pdf", pages=[page])


def test_display_width_preserves_extracted_image(tmp_path):
    document = image_document()
    default = MarkdownRenderer()(document)
    configured = MarkdownRenderer({"markdown_image_width": 480})(document)
    name, image = next(iter(default.images.items()))

    assert f"![]({name})" in default.markdown
    tag = BeautifulSoup(configured.markdown, "html.parser").img
    assert tag is not None
    assert tag["width"] == "480"
    assert tag["src"] == name
    assert configured.images.keys() == default.images.keys()
    assert configured.images[name].size == image.size == (1200, 800)
    assert configured.images[name].tobytes() == image.tobytes()

    default_dir, configured_dir = tmp_path / "default", tmp_path / "configured"
    default_dir.mkdir()
    configured_dir.mkdir()
    save_output(default, str(default_dir), "document")
    save_output(configured, str(configured_dir), "document")
    assert (default_dir / name).read_bytes() == (configured_dir / name).read_bytes()


def test_zero_preserves_markdown_links():
    document = image_document()
    assert (
        MarkdownRenderer({"markdown_image_width": 0})(document).markdown
        == MarkdownRenderer()(document).markdown
    )


def test_disabled_extraction():
    result = MarkdownRenderer({"markdown_image_width": 480, "extract_images": False})(
        image_document()
    )
    assert not result.images
    assert "<img" not in result.markdown


@pytest.mark.parametrize("width", [-1, 1.5, "480", True])
def test_invalid_display_width(width):
    with pytest.raises(ValueError, match="markdown_image_width"):
        MarkdownRenderer({"markdown_image_width": width}).md_cls


def test_inline_semantics_and_attribute_escaping():
    md = MarkdownRenderer({"markdown_image_width": 480}).md_cls
    result = md.convert('<h2><img src="picture.png" alt="Diagram"></h2>')
    assert result.strip() == "## Diagram"
    result = md.convert(
        '<p><img src="plot.png" alt="a &amp; b &quot;c&quot;" title="caption"></p>'
    )
    tag = BeautifulSoup(result, "html.parser").img
    assert tag["alt"] == 'a & b "c"'
    assert tag["title"] == "caption"
    assert tag["width"] == "480"
