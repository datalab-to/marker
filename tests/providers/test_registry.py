import pytest

from marker.providers.document import DocumentProvider
from marker.providers.epub import EpubProvider
from marker.providers.html import HTMLProvider
from marker.providers.image import ImageProvider
from marker.providers.pdf import PdfProvider
from marker.providers.powerpoint import PowerPointProvider
from marker.providers.registry import provider_from_ext, provider_from_filepath
from marker.providers.spreadsheet import SpreadSheetProvider

# CPU-only: tests extension normalization and .htm fallback without models.
pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("filepath", "expected"),
    [
        ("/tmp/page.html", HTMLProvider),
        ("/tmp/PAGE.HTML", HTMLProvider),
        ("/tmp/page.htm", HTMLProvider),
        ("/tmp/PAGE.HTM", HTMLProvider),
        ("/tmp/report.DOCX", DocumentProvider),
        ("/tmp/sheet.XLSX", SpreadSheetProvider),
        ("/tmp/deck.PPTX", PowerPointProvider),
        ("/tmp/book.EPUB", EpubProvider),
        ("/tmp/doc.PDF", PdfProvider),
        ("/tmp/photo.PNG", ImageProvider),
        ("/tmp/photo.JPG", ImageProvider),
        ("/tmp/extensionless", PdfProvider),
        ("/tmp/.hidden", PdfProvider),
    ],
)
def test_provider_from_ext_normalizes_case_and_handles_htm(filepath, expected):
    assert provider_from_ext(filepath) is expected


def test_provider_from_filepath_falls_back_to_html_for_non_utf8_htm(tmp_path):
    htm_path = tmp_path / "legacy.HTM"
    htm_path.write_bytes(b"\xff\xfe<html><body>hi</body></html>")

    assert provider_from_filepath(str(htm_path)) is HTMLProvider
