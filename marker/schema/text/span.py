import html
import re
from typing import List, Literal, Optional

from marker.schema import BlockTypes
from marker.schema.blocks import Block
from marker.util import unwrap_math


def cleanup_text(full_text):
    full_text = re.sub(r"(\n\s){3,}", "\n\n", full_text)
    full_text = full_text.replace("\xa0", " ")  # Replace non-breaking spaces
    return full_text


_SAFE_URL_RE = re.compile(r"^(?:https?://|mailto:|#|/)", re.IGNORECASE)
_LEADING_SUPERSCRIPT_RE = re.compile(r"^[0-9\W]+")


def escape_with_superscript(text: str) -> str:
    """HTML-escape span text and wrap its leading digits/symbols (a footnote
    marker) in <sup>, or the whole text if it has no such prefix.

    The prefix is found on the raw text, before escaping. Matching it on the
    escaped text would end the prefix inside an entity, e.g. '1 "A"' would
    become '<sup>1 &</sup>quot;A&quot;'."""
    match = _LEADING_SUPERSCRIPT_RE.match(text)
    if match is None:
        return f"<sup>{html.escape(text)}</sup>"
    prefix, rest = match.group(0), text[match.end() :]
    return f"<sup>{html.escape(prefix)}</sup>{html.escape(rest)}"


def sanitize_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    stripped = url.strip()
    if not _SAFE_URL_RE.match(stripped):
        return None
    return html.escape(stripped, quote=True)


class Span(Block):
    block_type: BlockTypes = BlockTypes.Span
    block_description: str = "A span of text inside a line."

    text: str
    font: str
    font_weight: float
    font_size: float
    minimum_position: int
    maximum_position: int
    formats: List[
        Literal[
            "plain",
            "math",
            "chemical",
            "bold",
            "italic",
            "highlight",
            "subscript",
            "superscript",
            "small",
            "code",
            "underline",
        ]
    ]
    has_superscript: bool = False
    has_subscript: bool = False
    url: Optional[str] = None
    html: Optional[str] = None

    @property
    def bold(self):
        return "bold" in self.formats

    @property
    def italic(self):
        return "italic" in self.formats

    @property
    def math(self):
        return "math" in self.formats

    @property
    def highlight(self):
        return "highlight" in self.formats

    @property
    def superscript(self):
        return "superscript" in self.formats

    @property
    def subscript(self):
        return "subscript" in self.formats

    @property
    def small(self):
        return "small" in self.formats

    @property
    def code(self):
        return "code" in self.formats

    @property
    def underline(self):
        return "underline" in self.formats

    def assemble_html(self, document, child_blocks, parent_structure, block_config):
        if self.ignore_for_output:
            return ""

        if self.html:
            return self.html

        text = self.text

        # Remove trailing newlines
        replaced_newline = False
        while len(text) > 0 and text[-1] in ["\n", "\r"]:
            text = text[:-1]
            replaced_newline = True

        # Remove leading newlines
        while len(text) > 0 and text[0] in ["\n", "\r"]:
            text = text[1:]

        if replaced_newline and not text.endswith("-"):
            text += " "

        text = text.replace(
            "-\n", ""
        )  # Remove hyphenated line breaks from the middle of the span
        text = cleanup_text(text)
        if self.has_superscript:
            text = escape_with_superscript(text)
        else:
            text = html.escape(text)

        safe_url = sanitize_url(self.url)
        if safe_url:
            text = f"<a href='{safe_url}'>{text}</a>"

        if self.math:
            block_envs = ["split", "align", "gather", "multline"]
            if any(f"\\begin{{{env}}}" in text for env in block_envs):
                display_mode = "block"
            else:
                display_mode = "inline"
            text = f"<math display='{display_mode}'>{text}</math>"
        else:
            if self.code:
                text = f"<code>{text}</code>"
            if self.small:
                text = f"<small>{text}</small>"
            if self.underline:
                text = f"<u>{text}</u>"
            if self.subscript:
                text = f"<sub>{text}</sub>"
            elif self.superscript and not self.has_superscript:
                text = f"<sup>{text}</sup>"
            if self.highlight:
                text = f"<mark>{text}</mark>"
            if self.italic:
                text = f"<i>{text}</i>"
            if self.bold:
                text = f"<b>{text}</b>"

        text = unwrap_math(text)
        return text
