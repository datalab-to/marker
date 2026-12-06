import sys
import types
from io import BytesIO
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from ebooklib import epub
from PIL import Image

from marker.providers.epub import EpubProvider

# CPU-only: tests EPUB spine ordering and relative image resolution without WeasyPrint/models.
pytestmark = pytest.mark.cpu


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def _write_test_epub(epub_path: Path, *, include_spine: bool = True) -> None:
    book = epub.EpubBook()
    book.set_identifier("id-test-epub")
    book.set_title("Test Book")
    book.set_language("en")

    # Add items in manifest order (ch2 before ch1, plus extra non-spine note)
    ch2 = epub.EpubHtml(
        uid="ch2",
        title="Chapter 2",
        file_name="OEBPS/ch2.xhtml",
        content=(
            '<html><body><h1>Second Chapter</h1>'
            '<img src="Images/fig2.png"/>'
            '<svg><image href="Images/fig%201.png?v=2#frag"/></svg>'
            "</body></html>"
        ),
    )
    ch1 = epub.EpubHtml(
        uid="ch1",
        title="Chapter 1",
        file_name="OEBPS/Text/ch1.xhtml",
        content=(
            '<html><body><h1>First Chapter</h1>'
            '<img src="../Images/fig%201.png"/>'
            '<svg><image xlink:href="../Images/fig2.png"/></svg>'
            "</body></html>"
        ),
    )
    orphan = epub.EpubHtml(
        uid="orphan",
        title="Orphan Note",
        file_name="OEBPS/orphan.xhtml",
        content="<html><body><p>Orphan Document</p></body></html>",
    )

    img1 = epub.EpubImage(
        uid="img1",
        file_name="OEBPS/Images/fig 1.png",
        media_type="image/png",
        content=_png_bytes((255, 0, 0)),
    )
    img2 = epub.EpubImage(
        uid="img2",
        file_name="OEBPS/Images/fig2.png",
        media_type="image/png",
        content=_png_bytes((0, 255, 0)),
    )

    for item in (ch2, ch1, orphan, img1, img2):
        book.add_item(item)
    book.add_item(epub.EpubNcx())

    if include_spine:
        book.spine = [ch1, ch2]
    else:
        book.spine = []

    epub.write_epub(str(epub_path), book)


def test_extract_epub_html_follows_spine_and_resolves_relative_images(tmp_path):
    epub_path = tmp_path / "ordered.epub"
    _write_test_epub(epub_path, include_spine=True)

    html_output = EpubProvider._extract_epub_html(str(epub_path))

    first_pos = html_output.find("First Chapter")
    second_pos = html_output.find("Second Chapter")
    assert 0 <= first_pos < second_pos
    assert "Orphan Document" not in html_output

    soup = BeautifulSoup(html_output, "html.parser")
    imgs = soup.find_all("img")
    assert len(imgs) == 2
    assert all(img["src"].startswith("data:image/png;base64,") for img in imgs)

    svg_images = soup.find_all("image")
    assert len(svg_images) == 2
    assert svg_images[0]["xlink:href"].startswith("data:image/png;base64,")
    assert svg_images[1]["href"].startswith("data:image/png;base64,")


def test_extract_epub_html_falls_back_when_spine_is_empty(tmp_path):
    epub_path = tmp_path / "empty_spine.epub"
    _write_test_epub(epub_path, include_spine=False)

    html_output = EpubProvider._extract_epub_html(str(epub_path))

    assert "First Chapter" in html_output
    assert "Second Chapter" in html_output
    assert "Orphan Document" in html_output


def test_convert_epub_to_pdf_passes_extracted_html_to_weasyprint(
    tmp_path, monkeypatch
):
    epub_path = tmp_path / "render.epub"
    _write_test_epub(epub_path, include_spine=True)

    captured: dict[str, object] = {}

    class DummyHTML:
        def __init__(self, string, base_url=None, url_fetcher=None):
            captured["string"] = string
            captured["base_url"] = base_url

        def write_pdf(self, target, stylesheets=None):
            captured["target"] = target

    class DummyCSS:
        def __init__(self, string):
            pass

    fake_weasyprint = types.ModuleType("weasyprint")
    fake_weasyprint.HTML = DummyHTML
    fake_weasyprint.CSS = DummyCSS
    monkeypatch.setitem(sys.modules, "weasyprint", fake_weasyprint)

    provider = object.__new__(EpubProvider)
    provider.temp_pdf_path = str(tmp_path / "out.pdf")
    provider.get_font_css = lambda: DummyCSS("")

    EpubProvider.convert_epub_to_pdf(provider, str(epub_path))

    html_sent = str(captured["string"])
    assert 0 <= html_sent.find("First Chapter") < html_sent.find("Second Chapter")
    assert "Orphan Document" not in html_sent
    assert "data:image/png;base64," in html_sent
    assert captured["target"] == provider.temp_pdf_path
