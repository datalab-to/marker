import tempfile
from pathlib import Path
import pytest
from PIL import Image, ImageDraw

pytestmark = pytest.mark.cpu

from marker.builders.ocr import OcrBuilder
from marker.converters.pdf import PdfConverter
import marker.models  # noqa: F401 - ensures Surya cache dir redirect in read-only HOME
from marker.models import create_model_dict
from marker.ocr.indra import IndraRecognitionPredictor, select_recognition_model
from marker.output import text_from_rendered
from marker.processors.equation import EquationProcessor
from marker.processors.table import TableProcessor
from surya.layout.schema import LayoutBox, LayoutResult

DATA_DIR = Path(__file__).parent.parent / "data" / "olmocr_bench" / "pdfs"


def _make_text_image(text: str = "Indra OCR High Performance Engine", size=(800, 200)) -> Image.Image:
    img = Image.new("RGB", size, color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 60), text, fill="black", font_size=32)
    return img


def test_select_recognition_model():
    surya_sentinel = object()
    indra_sentinel = object()

    # Default (balanced mode) uses surya recognition_model for both full_page=True and False
    assert select_recognition_model(surya_sentinel, indra_sentinel, mode="balanced") is surya_sentinel
    assert select_recognition_model(surya_sentinel, indra_sentinel, mode="balanced", full_page=False) is surya_sentinel

    # Fast and indra modes select indra_model
    assert select_recognition_model(surya_sentinel, indra_sentinel, mode="fast") is indra_sentinel
    assert select_recognition_model(surya_sentinel, indra_sentinel, mode="indra") is indra_sentinel

    # Explicit ocr_backend overrides mode
    assert (
        select_recognition_model(
            surya_sentinel, indra_sentinel, mode="balanced", ocr_backend="indra"
        )
        is indra_sentinel
    )
    assert (
        select_recognition_model(
            surya_sentinel, indra_sentinel, mode="fast", ocr_backend="surya"
        )
        is surya_sentinel
    )


def test_indra_predictor_full_page():
    predictor = IndraRecognitionPredictor()
    img = _make_text_image("Marker with Indra OCR full page test")
    results = predictor(images=[img], full_page=True)
    assert len(results) == 1
    assert len(results[0].blocks) >= 1
    combined_html = " ".join(b.html for b in results[0].blocks)
    assert "Indra" in combined_html or "Marker" in combined_html


def test_indra_predictor_block_modes():
    predictor = IndraRecognitionPredictor()
    img = _make_text_image("Section 1: Introduction to Indra", size=(800, 300))

    layout = LayoutResult(
        image_bbox=[0, 0, 800, 300],
        bboxes=[
            LayoutBox(
                polygon=[[20, 40], [780, 40], [780, 140], [20, 140]],
                label="SectionHeader",
                raw_label="SectionHeader",
                position=0,
            ),
        ],
    )
    results = predictor(images=[img], layout_results=[layout], full_page=False)
    assert len(results) == 1
    assert len(results[0].blocks) == 1
    block = results[0].blocks[0]
    assert block.label == "SectionHeader"
    assert block.html.startswith("<h")


def test_builder_and_processors_prefer_indra_in_fast_mode():
    surya_sentinel = object()
    indra_predictor = IndraRecognitionPredictor()

    ocr_builder = OcrBuilder(
        surya_sentinel, config={"mode": "fast"}, indra_model=indra_predictor
    )
    assert ocr_builder.get_recognition_model() is indra_predictor

    table_proc = TableProcessor(
        surya_sentinel, config={"mode": "indra"}, indra_model=indra_predictor
    )
    assert table_proc.get_recognition_model() is indra_predictor

    eq_proc = EquationProcessor(
        surya_sentinel, config={"ocr_backend": "indra"}, indra_model=indra_predictor
    )
    assert eq_proc.get_recognition_model() is indra_predictor


def test_pdf_converter_indra_mode_digital_and_forced_ocr():
    pdf_path = DATA_DIR / "headers_footers_page1.pdf"
    artifact_dict = create_model_dict()

    # 1. Mode 1: no_ocr mode (pure text layer + lightweight Indra layout, zero OCR)
    converter_no_ocr = PdfConverter(
        artifact_dict=artifact_dict,
        config={
            "mode": "no_ocr",
            "disable_image_extraction": True,
            "disable_tqdm": True,
            "pdftext_workers": 1,
        },
    )
    assert converter_no_ocr.config["disable_ocr"] is True
    md_no_ocr, _, _ = text_from_rendered(converter_no_ocr(str(pdf_path)))
    assert len(md_no_ocr.strip()) > 100

    # 2. Mode 2: indra / fast mode (line-level Indra ONNX OCR)
    converter = PdfConverter(
        artifact_dict=artifact_dict,
        config={
            "mode": "indra",
            "disable_image_extraction": True,
            "disable_tqdm": True,
            "pdftext_workers": 1,
        },
    )
    md, _, _ = text_from_rendered(converter(str(pdf_path)))
    assert len(md.strip()) > 100

    # 3. Full-page Indra OCR on image input
    img = _make_text_image("Standalone image converted via Indra OCR")
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        img.save(tf.name)
        tf.flush()
        md_img, _, _ = text_from_rendered(converter(tf.name))
        assert "Indra" in md_img or "Standalone" in md_img


def _one_page_pdf(path, content, form=None, rotate=0):
    """A 600 x 800 pt page drawing ``content``, with /Im (an 8 x 8 red image),
    /F1 (Helvetica) and, when ``form`` = (bbox, body) is given, /Fm."""
    image = b"\xff\x00\x00" * 64

    def stream(head, body):
        return head + b" /Length %d >>\nstream\n" % len(body) + body + b"\nendstream"

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Rotate %d"
        b" /Contents 4 0 R /Resources << /Font << /F1 6 0 R >>"
        b" /XObject << /Im 5 0 R /Fm 7 0 R >> >> >>" % rotate,
        stream(b"<<", content.encode()),
        stream(
            b"<< /Type /XObject /Subtype /Image /Width 8 /Height 8"
            b" /ColorSpace /DeviceRGB /BitsPerComponent 8",
            image,
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        stream(
            b"<< /Type /XObject /Subtype /Form /BBox [%s]"
            b" /Resources << /XObject << /Im 5 0 R >> >>" % form[0].encode(),
            form[1].encode(),
        )
        if form
        else b"null",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    path.write_bytes(bytes(out))


FIGURE = "q 200 0 0 100 50 600 cm /Im Do Q"  # 50,600 to 250,700
# A page of body text, from the top of the page down to y = 90.
PAGE_TEXT = (
    "BT /F1 11 Tf 13 TL 30 753 Td "
    + " ".join(["(Body text fills the page, line after line, as on any page.) '"] * 50)
    + " ET"
)
COS45 = SIN45 = 0.7071068

# Expected boxes are pixels of the page rendered at twice its size in points.
EMBEDDED_PICTURE_CASES = {
    "figure": (FIGURE, None, [[100, 200, 500, 400]]),
    "icon": ("q 10 0 0 10 500 50 cm /Im Do Q", None, []),
    "background under text": (
        "q 600 0 0 760 0 0 cm /Im Do Q " + PAGE_TEXT,
        None,
        [],
    ),
    "figure on a background": (
        "q 600 0 0 760 0 0 cm /Im Do Q " + PAGE_TEXT + " " + FIGURE,
        None,
        [[100, 200, 500, 400]],
    ),
    "figure on a background in two tiles": (
        "q 600 0 0 380 0 0 cm /Im Do Q q 600 0 0 380 0 380 cm /Im Do Q "
        + PAGE_TEXT
        + " "
        + FIGURE,
        None,
        [[100, 200, 500, 400]],
    ),
    "figure on background strips with the same sides": (
        "q 550 0 0 380 25 0 cm /Im Do Q q 550 0 0 380 25 380 cm /Im Do Q "
        + PAGE_TEXT
        + " q 550 0 0 140 25 600 cm /Im Do Q",
        None,
        [[50, 120, 1150, 400]],
    ),
    "slide: full-bleed background with a title and a picture": (
        "q 600 0 0 800 0 0 cm /Im Do Q BT /F1 28 Tf 60 720 Td (Quarterly review) Tj"
        " /F1 14 Tf 0 -40 Td (Revenue grew in every region.) Tj ET " + FIGURE,
        None,
        [[100, 200, 500, 400]],
    ),
    "large chart with its labels inside": (
        "q 550 0 0 600 25 150 cm /Im Do Q BT /F1 10 Tf 40 160 Td"
        " (0) Tj 0 100 Td (10) Tj 0 100 Td (20) Tj 0 100 Td (30) Tj"
        " 100 -300 Td (Q1  Q2  Q3  Q4  revenue by quarter) Tj ET"
        " BT /F1 12 Tf 60 60 Td (Figure 1. A caption.) Tj ET",
        None,
        [[50, 100, 1150, 1300]],
    ),
    "a figure among 200 icons": (
        " ".join(
            f"q 8 0 0 8 {20 + 25 * (i % 20)} {40 + 25 * (i // 20)} cm /Im Do Q"
            for i in range(200)
        )
        + " "
        + FIGURE,
        None,
        [[100, 200, 500, 400]],
    ),
    "large figure, text outside it": (
        "q 550 0 0 600 25 150 cm /Im Do Q"
        " BT /F1 12 Tf 60 60 Td (Figure 1. A caption.) Tj ET",
        None,
        [[50, 100, 1150, 1300]],
    ),
    "background in two tiles": (
        "q 600 0 0 380 0 0 cm /Im Do Q q 600 0 0 380 0 380 cm /Im Do Q " + PAGE_TEXT,
        None,
        [],
    ),
    "figure in two tiles": (
        "q 100 0 0 100 50 600 cm /Im Do Q q 100 0 0 100 150 600 cm /Im Do Q",
        None,
        [[100, 200, 500, 400]],
    ),
    "clipped": (
        "q 50 600 100 50 re W n 200 0 0 100 50 600 cm /Im Do Q",
        None,
        [[100, 300, 300, 400]],
    ),
    "clipped away": (
        "q 400 100 50 50 re W n 200 0 0 100 50 600 cm /Im Do Q",
        None,
        [],
    ),
    "inside a form's bbox": (
        "q /Fm Do Q",
        ("50 600 150 650", FIGURE),
        [[100, 300, 300, 400]],
    ),
    "turned inside a form turned back": (
        f"q {COS45} {-SIN45} {SIN45} {COS45} 100 500 cm /Fm Do Q",
        (
            "-1000 -1000 1000 1000",
            f"q {200 * COS45} {200 * SIN45} {-50 * SIN45} {50 * COS45} 0 0 cm /Im Do Q",
        ),
        [[200, 500, 600, 600]],
    ),
}


@pytest.mark.parametrize("case", list(EMBEDDED_PICTURE_CASES))
def test_embedded_picture_boxes(tmp_path, case):
    import pypdfium2 as pdfium

    from marker.ocr.indra import _embedded_picture_boxes

    content, form, expected = EMBEDDED_PICTURE_CASES[case]
    path = tmp_path / "page.pdf"
    _one_page_pdf(path, content, form)
    doc = pdfium.PdfDocument(path)
    try:
        boxes = _embedded_picture_boxes(doc[0], 1200, 1600)
    finally:
        doc.close()

    assert len(boxes) == len(expected)
    for box, want in zip(boxes, expected):
        assert box == pytest.approx(want, abs=2)


def test_embedded_picture_boxes_on_a_turned_page(tmp_path):
    import pypdfium2 as pdfium

    from marker.ocr.indra import _embedded_picture_boxes

    path = tmp_path / "page.pdf"
    _one_page_pdf(path, FIGURE, rotate=90)
    doc = pdfium.PdfDocument(path)
    try:
        boxes = _embedded_picture_boxes(doc[0], 1600, 1200)
    finally:
        doc.close()

    # Turned 90 degrees clockwise, the figure's top edge is on the right.
    assert boxes == [pytest.approx([1200, 100, 1400, 500], abs=2)]


def test_insert_pictures_follows_columns():
    from surya.recognition.schema import BlockOCRResult, PageOCRResult

    from marker.ocr.indra import _bbox_to_polygon, _insert_pictures

    def block(label, box):
        return BlockOCRResult(
            polygon=_bbox_to_polygon(box), label=label, reading_order=0, html=label
        )

    page = PageOCRResult(
        blocks=[
            block("left 1", [50, 100, 280, 300]),
            block("left 2", [50, 320, 280, 500]),
            block("right 1", [320, 100, 550, 400]),
            block("right 2", [320, 420, 550, 700]),
            block("full-width heading", [50, 710, 550, 735]),
            block("PageFooter", [50, 770, 550, 790]),
        ],
        image_bbox=[0, 0, 600, 800],
    )
    _insert_pictures(
        page,
        [
            ("Picture", [50, 520, 280, 700]),  # foot of the left column
            ("Figure", [320, 30, 550, 90]),  # top of the right column
        ],
        0,
        600,
        800,
    )

    order = [b.html or b.label for b in page.blocks]
    assert order == [
        "left 1",
        "left 2",
        "Picture",
        "Figure",
        "right 1",
        "right 2",
        "full-width heading",
        "PageFooter",
    ]
    assert [b.reading_order for b in page.blocks] == list(range(8))


def test_add_pictures_merges_layout_boxes_over_one_image(monkeypatch):
    from surya.recognition.schema import PageOCRResult

    import marker.ocr.indra as indra

    # One raster image; the layout model boxed its left and right panels.
    monkeypatch.setattr(
        indra, "_embedded_picture_boxes", lambda *args: [[100, 200, 500, 380]]
    )
    page = PageOCRResult(blocks=[], image_bbox=[0, 0, 600, 800])
    halves = [
        ("Figure", [100 / 600, 200 / 800, 290 / 600, 380 / 800]),
        ("Figure", [310 / 600, 200 / 800, 500 / 600, 380 / 800]),
    ]
    indra._add_pictures(page, None, 0, 600, 800, 0, halves)

    assert [b.label for b in page.blocks] == ["Figure"]
    assert list(page.blocks[0].bbox) == pytest.approx([100, 200, 500, 380])


def _figure_page_pdf(tmp_path, rotation=0):
    # One page with a text layer and a blue raster figure between two paragraphs.
    import base64
    import io

    import pypdfium2 as pdfium
    import weasyprint

    buf = io.BytesIO()
    Image.new("RGB", (480, 300), "steelblue").save(buf, "PNG")
    src = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    para = "This paragraph gives the page a text layer, so fast mode skips OCR. " * 3
    pdf_path = tmp_path / "figure.pdf"
    weasyprint.HTML(
        string=f"<p>First {para}</p><img src='{src}' style='width: 10cm'>"
        f"<p>Last {para}</p>"
    ).write_pdf(pdf_path)
    if rotation:
        doc = pdfium.PdfDocument(pdf_path)
        doc[0].set_rotation(rotation)
        doc.save(tmp_path / "turned.pdf")
        doc.close()
        pdf_path = tmp_path / "turned.pdf"
    return pdf_path


def _convert_fast(pdf_path):
    converter = PdfConverter(
        artifact_dict=create_model_dict(),
        config={"mode": "fast", "disable_tqdm": True, "pdftext_workers": 1},
    )
    return converter(str(pdf_path))


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_fast_mode_keeps_embedded_pictures(tmp_path, rotation):
    rendered = _convert_fast(_figure_page_pdf(tmp_path, rotation))

    assert len(rendered.images) == 1
    md = rendered.markdown
    assert md.index("First") < md.index("![](") < md.index("Last")
    picture = next(iter(rendered.images.values())).convert("RGB").resize((20, 20))
    blue = [p for p in picture.getdata() if p[2] > 150 and p[0] < 110]
    assert len(blue) > 0.9 * 400  # the crop is the figure, not the text around it


def test_fast_mode_keeps_text_when_images_cannot_be_read(tmp_path, monkeypatch):
    import marker.ocr.indra as indra

    def fail(*args, **kwargs):
        raise RuntimeError("unreadable image")

    monkeypatch.setattr(indra, "_embedded_picture_boxes", fail)
    rendered = _convert_fast(_figure_page_pdf(tmp_path))

    assert rendered.images == {}
    assert "First" in rendered.markdown and "Last" in rendered.markdown


def test_balanced_rebuild_keeps_layout_pictures(tmp_path):
    import pypdfium2 as pdfium

    from marker.builders.document import DocumentBuilder
    from marker.builders.ocr import OcrBuilder
    from marker.ocr.indra import IndraRecognitionPredictor, _embedded_picture_boxes
    from marker.providers.pdf import PdfProvider
    from marker.schema import BlockTypes
    from marker.schema.polygon import PolygonBox
    from marker.schema.registry import get_block_class

    class SuryaStandIn:
        """Balanced mode's VLM; the rebuild of clean text-layer pages never calls it."""

    config = {"mode": "balanced", "pdftext_workers": 1, "disable_tqdm": True}
    provider = PdfProvider(str(_figure_page_pdf(tmp_path)), config)
    document = DocumentBuilder(config).build_document(provider)
    page = document.pages[0]
    page.text_extraction_method = "pdftext"  # as LineBuilder marks a clean page
    # Blocks as the layout model leaves them: a Figure over the top half of the
    # raster image, and a Diagram where the page has no image.
    doc = pdfium.PdfDocument(provider.filepath)
    width, height = doc[0].get_size()
    (box,) = _embedded_picture_boxes(doc[0], width, height)
    doc.close()
    top_half = [box[0], box[1], box[2], (box[1] + box[3]) / 2]
    for block_type, bbox in (
        (BlockTypes.Figure, top_half),
        (BlockTypes.Diagram, [60, height - 60, 300, height - 20]),
    ):
        block = page.add_block(get_block_class(block_type), PolygonBox.from_bbox(bbox))
        page.add_structure(block)

    builder = OcrBuilder(
        SuryaStandIn(), config, indra_model=IndraRecognitionPredictor()
    )
    builder.convert_pdf_with_indra(document, provider)

    kinds = [b.block_type for b in page.structure_blocks(document)]
    pictures = [
        k
        for k in kinds
        if k in (BlockTypes.Picture, BlockTypes.Figure, BlockTypes.Diagram)
    ]
    assert pictures == [BlockTypes.Figure, BlockTypes.Diagram]
    assert kinds[-1] == BlockTypes.Diagram
    # The figure is widened to the whole raster image, not cropped to the half.
    (figure,) = [
        b for b in page.structure_blocks(document) if b.block_type == BlockTypes.Figure
    ]
    assert figure.polygon.bbox == pytest.approx(box, abs=2)
