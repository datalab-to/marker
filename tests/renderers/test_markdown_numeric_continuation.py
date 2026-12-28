import pytest

from marker.renderers.markdown import MarkdownRenderer
from marker.schema.blocks import Text, InlineMath
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("block_type", [Text, InlineMath])
@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (
            "The alloy was heated to 100-",
            "200 °C.",
            "The alloy was heated to 100-200 °C.",
        ),
        ("Stress was 20—", "30 MPa.", "Stress was 20—30 MPa."),
        ("Strain was 0.1–", "0.3.", "Strain was 0.1–0.3."),
        ("Temperatures were -20-", "-5 °C.", "Temperatures were -20--5 °C."),
        ("A 3-", "dimensional model.", "A 3-dimensional model."),
        ("The rate was 1e-", "5 s⁻¹.", "The rate was 1e-5 s⁻¹."),
        ("The value was 2.5E-", "3.", "The value was 2.5E-3."),
        ("The value was 1e−", "5.", "The value was 1e−5."),
        ("The poly-", "crystalline sample.", "The polycrystalline sample."),
        ("The trans¬", "formation occurred.", "The transformation occurred."),
        ("Temperature increased to 300", "K.", "Temperature increased to 300 K."),
    ],
)
def test_cross_page_numeric_continuation(block_type, first, second, expected):
    bbox = PolygonBox.from_bbox([0, 0, 600, 800])
    pages = [
        PageGroup(page_id=i, polygon=bbox, children=[], structure=[]) for i in range(2)
    ]
    for i, text in enumerate((first, second)):
        block = pages[i].add_block(block_type, bbox)
        block.html = text
        block.has_continuation = i == 0
        pages[i].add_structure(block)
    document = Document(filepath="synthetic.pdf", pages=pages)

    assert MarkdownRenderer()(document).markdown == expected
