import pytest
from bs4 import BeautifulSoup

from marker.processors.table_recon import (
    reconstruct_table_html,
    table_lines_from_pdftext,
)


@pytest.mark.cpu
@pytest.mark.parametrize("keep_chars", [False, True])
def test_reconstruct_table_preserves_span_links(keep_chars):
    url = 'https://example.com/docs?a=1&b="quoted"'
    rows = [
        (("Resource", None), ("Status", None)),
        (("Read <docs>", url), ("Live & ready", None)),
        (("Read <docs>", "javascript:alert(1)"), ("Offline", None)),
    ]
    lines = []
    for index, row in enumerate(rows):
        y0 = index * 14
        spans = []
        for x0, (text, href) in zip((0, 100), row):
            span = {
                "text": text,
                "bbox": [x0, y0, x0 + 5 * len(text), y0 + 10],
                "url": href,
            }
            if keep_chars:
                span["chars"] = [
                    {"char": char, "bbox": [x, y0, x + 5, y0 + 10]}
                    for x, char in zip(range(x0, x0 + 5 * len(text), 5), text)
                ]
            spans.append(span)
        lines.append({"bbox": [0, y0, 180, y0 + 10], "spans": spans})

    result = reconstruct_table_html(
        table_lines_from_pdftext({"blocks": [{"lines": lines}]}, [0, 0, 180, 50])
    )
    assert result is not None
    html, _ = result
    cells = BeautifulSoup(html, "html.parser").select("td")
    assert [cell.get_text() for cell in cells] == [
        "Read <docs>",
        "Live & ready",
        "Read <docs>",
        "Offline",
    ]
    links = cells[0].find_all("a")
    assert [(link.attrs, link.get_text()) for link in links] == [
        ({"href": url}, "Read <docs>"),
    ]
    assert "b=&quot;quoted&quot;" in html
    assert "Read &lt;docs&gt;" in html
    assert all(cell.find("a") is None for cell in cells[1:])


@pytest.mark.cpu
def test_reconstruct_table_with_no_text():
    assert reconstruct_table_html(table_lines_from_pdftext({}, [0, 0, 180, 50])) is None
