from marker.output import unwrap_outer_tag


def test_unwrap_outer_tag_ignores_formatting_whitespace():
    html = "\n<p>x <i>y</i></p>  "
    assert unwrap_outer_tag(html).strip() == "x <i>y</i>"


def test_unwrap_outer_tag_keeps_sibling_content():
    for html in ("prefix<p>x</p>", "<p>x</p>tail", "<p>a</p><p>b</p>"):
        assert unwrap_outer_tag(html) == html
