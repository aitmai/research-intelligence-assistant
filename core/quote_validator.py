"""Check a Signal Monitor quotation against the excerpts sent to synthesis."""
from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser
from typing import Iterable, Literal

QuoteStatus = Literal["verified", "absent", "invalid", "unmatched"]


class _FilingText(HTMLParser):
    """Preserve inline numbers while keeping neighboring blocks and cells apart."""

    _separators = {"br", "div", "hr", "li", "p", "section", "table", "td", "th", "tr"}
    _ignored = {"script", "style", "ix:hidden", "ix:header"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping: str | None = None

    def handle_starttag(self, tag, attrs):
        if self.skipping is None and tag in self._ignored:
            self.skipping = tag
        if tag in self._separators:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag == self.skipping:
            self.skipping = None
        if tag in self._separators:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.skipping is None:
            self.parts.append(data)


def _evidence_text(chunk: str) -> str:
    # Inserting a space for every tag would make <span>6</span>2.4% match 2.4%.
    if "<" in chunk:
        parser = _FilingText()
        parser.feed(chunk)
        parser.close()
        text = "".join(parser.parts)
    else:
        text = unescape(chunk)
    return " ".join(text.split())


def _quote_pattern(quote: str) -> re.Pattern[str]:
    # A quote must start and end outside a word, even if it starts with
    # punctuation (e.g. ".4%" is a substring of "62.4%").
    left, right = r"(?<!\w)", r"(?!\w)"
    if quote[0].isdigit() or quote[0] in "$£€.":
        # Reject a dropped sign or currency symbol, including HTML spacing.
        prefix = r"[+\-\u2212$£€]"
        left += rf"(?<!{prefix})(?<!{prefix} )"
    if quote[0].isdigit():
        left += r"(?<!\.)(?<!\d,)"
    if quote[-1].isdigit():
        # Do not truncate a decimal, grouped amount, or percentage.
        right += r"(?![.,]\d| ?%)"
    return re.compile(left + re.escape(quote) + right)


def quote_status(quote: object, chunks: Iterable[str]) -> QuoteStatus:
    """Require one contiguous, case-sensitive excerpt of fewer than 20 words."""
    if not isinstance(quote, str):
        return "invalid"
    words = quote.split()
    if not words:
        return "absent"
    if len(words) >= 20 or not any(char.isalnum() for char in quote):
        return "invalid"

    pattern = _quote_pattern(" ".join(words))
    if any(pattern.search(_evidence_text(chunk)) for chunk in chunks):
        return "verified"
    return "unmatched"
