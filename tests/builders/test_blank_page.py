from pathlib import Path
from unittest.mock import MagicMock

import pypdfium2 as pdfium
import pytest
from PIL import Image
from surya.layout.schema import LayoutResult
from surya.recognition import PageOCRResult

from marker.builders.document import DocumentBuilder
from marker.builders.layout import LayoutBuilder
from marker.builders.line import LineBuilder
from marker.builders.ocr import OcrBuilder
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
from marker.processors.sectionheader import SectionHeaderProcessor
from marker.schema.document import Document
from marker.schema.groups.page import PageGroup
from marker.schema.polygon import PolygonBox

DATA_DIR = Path(__file__).parent.parent / "data" / "olmocr_bench" / "pdfs"


def test_blank_page(
    config, doc_provider, layout_model, fast_layout_model, ocr_error_model
):
    layout_builder = LayoutBuilder(layout_model, fast_layout_model, config)
    line_builder = LineBuilder(ocr_error_model)
    builder = DocumentBuilder(config)
    document = builder.build_document(doc_provider)

    layout_results = [
        LayoutResult(
            bboxes=[],
            image_bbox=p.polygon.bbox,
        )
        for p in document.pages
    ]
    provider_lines = {p.page_id: [] for p in document.pages}

    layout_builder.add_blocks_to_pages(document.pages, layout_results)
    line_builder.merge_blocks(document, provider_lines)

    assert all([isinstance(p.children, list) for p in document.pages])
    assert all([isinstance(p.structure, list) for p in document.pages])


@pytest.mark.cpu
def test_ocr_builder_blank_page_initializes_empty_children():
    bbox = [0, 0, 612, 792]
    page = PageGroup(page_id=0, polygon=PolygonBox.from_bbox(bbox))
    document = Document(filepath="blank.pdf", pages=[page])

    fake_indra = MagicMock()
    fake_indra.convert_pdf_pages.return_value = (
        [PageOCRResult(blocks=[], image_bbox=bbox)],
        ["text"],
    )
    fake_provider = MagicMock()
    fake_provider.filepath = "blank.pdf"
    fake_provider.force_ocr = False

    ocr_builder = OcrBuilder(
        recognition_model=fake_indra,
        indra_model=fake_indra,
        config={"mode": "fast"},
    )
    ocr_builder.convert_pdf_with_indra(document, fake_provider)

    assert page.structure == []
    assert page.children == []

    # Same invariant for full-page VLM structure replacement on a blank page
    vlm_page = PageGroup(page_id=0, polygon=PolygonBox.from_bbox(bbox))
    vlm_doc = Document(filepath="blank.pdf", pages=[vlm_page])
    ocr_builder.replace_page_structure(
        vlm_doc,
        [vlm_page],
        [Image.new("RGB", (612, 792), "white")],
        [PageOCRResult(blocks=[], image_bbox=bbox)],
    )

    assert vlm_page.structure == []
    assert vlm_page.children == []


@pytest.mark.cpu
def test_section_header_processor_skips_page_with_none_children():
    page = PageGroup(page_id=0, polygon=PolygonBox.from_bbox([0, 0, 612, 792]))
    document = Document(filepath="blank.pdf", pages=[page])

    SectionHeaderProcessor()(document)


@pytest.mark.cpu
def test_fast_mode_pdf_with_blank_page(tmp_path):
    pdf_path = tmp_path / "two_pages_one_blank.pdf"
    pdf = pdfium.PdfDocument(str(DATA_DIR / "headers_footers_page1.pdf"))
    pdf.new_page(612, 792)
    pdf.save(str(pdf_path))
    pdf.close()

    converter = PdfConverter(
        artifact_dict=create_model_dict(),
        config={
            "mode": "fast",
            "disable_image_extraction": True,
            "disable_tqdm": True,
            "pdftext_workers": 1,
        },
    )
    markdown, _, _ = text_from_rendered(converter(str(pdf_path)))
    assert len(markdown.strip()) > 100

    blank_only_path = tmp_path / "single_blank.pdf"
    blank_pdf = pdfium.PdfDocument.new()
    blank_pdf.new_page(612, 792)
    blank_pdf.save(str(blank_only_path))
    blank_pdf.close()

    blank_markdown, _, _ = text_from_rendered(converter(str(blank_only_path)))
    assert blank_markdown.strip() == ""
