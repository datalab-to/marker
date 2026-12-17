import base64
import codecs
import os
import posixpath
import tempfile
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

from marker.providers.pdf import PdfProvider
from marker.providers.utils import safe_weasyprint_url_fetcher, validate_zip_archive

css = """
@page {
    size: A4;
    margin: 2cm;
}

img {
    max-width: 100%;
    max-height: 25cm;
    object-fit: contain;
    margin: 12pt auto;
}

div, p {
    max-width: 100%;
    word-break: break-word;
    font-size: 10pt;
}

table {
    width: 100%;
    border-collapse: collapse;
    break-inside: auto;
    font-size: 10pt;
}

tr {
    break-inside: avoid;
    page-break-inside: avoid;
}

td {
    border: 0.75pt solid #000;
    padding: 6pt;
}
"""


class EpubProvider(PdfProvider):
    def __init__(self, filepath: str, config=None):
        temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        self.temp_pdf_path = temp_pdf.name
        temp_pdf.close()

        # Convert Epub to PDF
        try:
            validate_zip_archive(filepath)
            self.convert_epub_to_pdf(filepath)
            super().__init__(self.temp_pdf_path, config)
        except Exception as e:
            self._cleanup_temp_pdf()
            raise RuntimeError(f"Failed to convert {filepath} to PDF: {e}") from e

    def _cleanup_temp_pdf(self):
        if getattr(self, "temp_pdf_path", None) and os.path.exists(self.temp_pdf_path):
            try:
                os.remove(self.temp_pdf_path)
            except OSError:
                pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._cleanup_temp_pdf()

    def __del__(self):
        self._cleanup_temp_pdf()

    @staticmethod
    def _resolve_image_src(
        src: str, chapter_path: str, img_tags: dict[str, str]
    ) -> str | None:
        if not src:
            return None
        parsed = urlsplit(src)
        if parsed.scheme or parsed.netloc:
            return None
        path = unquote(parsed.path)
        if not path:
            return None
        if path.startswith("/"):
            candidate = posixpath.normpath(path.lstrip("/"))
        else:
            chapter_dir = posixpath.dirname(chapter_path.lstrip("/"))
            candidate = posixpath.normpath(
                posixpath.join(chapter_dir, path)
            ).lstrip("/")
        if candidate in img_tags:
            return img_tags[candidate]
        fallback = path.replace("../", "").lstrip("/")
        return img_tags.get(fallback)

    @classmethod
    def _extract_epub_html(cls, filepath: str) -> str:
        from ebooklib import epub
        import ebooklib

        ebook = epub.read_epub(filepath)

        img_tags: dict[str, str] = {}
        for item in ebook.get_items():
            if item.get_type() == ebooklib.ITEM_IMAGE:
                img_data = base64.b64encode(item.get_content()).decode("utf-8")
                norm_name = posixpath.normpath(item.file_name.lstrip("/"))
                img_tags[norm_name] = f"data:{item.media_type};base64,{img_data}"

        documents = []
        seen_ids: set[str] = set()
        for entry in ebook.spine:
            item_id = entry[0] if isinstance(entry, tuple) else entry
            if not isinstance(item_id, str) or item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            item = ebook.get_item_with_id(item_id)
            if item is not None and item.get_type() == ebooklib.ITEM_DOCUMENT:
                documents.append(item)

        if not documents:
            documents = [
                item
                for item in ebook.get_items()
                if item.get_type() == ebooklib.ITEM_DOCUMENT
            ]

        chapter_parts: list[str] = []
        for item in documents:
            raw = item.get_content()
            encoding = (
                "utf-16"
                if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
                else "utf-8-sig"
            )
            chapter_html = raw.decode(encoding, errors="replace")
            soup = BeautifulSoup(chapter_html, "html.parser")
            chapter_path = item.file_name or ""

            for img in soup.find_all("img"):
                resolved = cls._resolve_image_src(img.get("src"), chapter_path, img_tags)
                if resolved is not None:
                    img["src"] = resolved

            for image in soup.find_all("image"):
                for attr in ("xlink:href", "href"):
                    resolved = cls._resolve_image_src(
                        image.get(attr), chapter_path, img_tags
                    )
                    if resolved is not None:
                        image[attr] = resolved

            chapter_parts.append(str(soup))

        return "".join(chapter_parts)

    def convert_epub_to_pdf(self, filepath):
        from weasyprint import CSS, HTML

        html_content = self._extract_epub_html(filepath)
        full_style = "".join([css])

        # we convert the epub to HTML
        HTML(
            string=html_content,
            base_url=filepath,
            url_fetcher=safe_weasyprint_url_fetcher,
        ).write_pdf(
            self.temp_pdf_path,
            stylesheets=[CSS(string=full_style), self.get_font_css()],
        )
