from unittest.mock import Mock

import pytest
from PIL import Image
from surya.recognition.schema import BlockOCRResult, PageOCRResult

from marker.builders.ocr import OcrBuilder
from marker.renderers.markdown import MarkdownRenderer
from marker.schema.blocks import Text
from marker.schema.document import Document
from marker.schema.groups import PageGroup
from marker.schema.polygon import PolygonBox


@pytest.mark.cpu
@pytest.mark.parametrize("path", ["page", "indra", "block"])
def test_rendered_metadata_counts_failed_ocr_blocks_per_page(path):
    bounds = [0, 0, 100, 100]
    polygon = PolygonBox.from_bbox(bounds)
    pages = [
        PageGroup(page_id=index, polygon=polygon, children=[], structure=[])
        for index in range(3)
    ]
    document = Document(filepath="test.pdf", pages=pages)
    failed = BlockOCRResult(
        label="Text", polygon=polygon.polygon, reading_order=0, error=True
    )
    skipped = failed.model_copy(update={"error": False, "skipped": True})
    success = failed.model_copy(update={"error": False, "html": "<p>Kept text</p>"})
    results = [
        PageOCRResult(image_bbox=bounds, blocks=blocks)
        for blocks in ([failed, failed], [failed, success, skipped], [skipped])
    ]

    predictor = Mock()
    builder = OcrBuilder(
        predictor,
        config={"mode": "fast" if path == "indra" else "balanced"},
        indra_model=predictor,
    )
    if path == "indra":
        predictor.convert_pdf_pages.return_value = results, ["ocr"] * len(pages)
        builder.convert_pdf_with_indra(document, Mock(filepath=document.filepath))
    elif path == "page":
        images = [Image.new("RGB", (100, 100)) for page in pages]
        builder.replace_page_structure(document, pages, images, results)
    else:
        for page, result in zip(pages, results):
            page.structure = [
                page.add_block(Text, polygon).id for block in result.blocks
            ]
        builder.apply_block_html(document, results, [page.structure for page in pages])

    rendered = MarkdownRenderer()(document)
    assert "Kept text" in rendered.markdown
    stats = rendered.metadata["page_stats"]
    assert [page["block_metadata"]["ocr_error_count"] for page in stats] == [2, 1, 0]
