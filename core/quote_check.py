"""
Checks that a quote returned by the model really appears in the excerpts it
was shown.

The quote and each excerpt are turned into the same kind of token list, and
the quote's tokens must appear as one unbroken run inside a single excerpt.
Tokenising drops what does not change meaning (case, spacing, punctuation,
quote style, a closing full stop, a leading or trailing ellipsis) and keeps
what does: a sign or currency marker stays attached to its number, so
"$4.2" / "4.2" and "-3.1%" / "3.1%" are different tokens and never match.
"""
from __future__ import annotations
import html
import re
import unicodedata
from typing import Iterable, List, Optional

FOUND = "found"
NOT_FOUND = "not_found"
TOO_SHORT = "too_short"

MIN_QUOTE_TOKENS = 4

_CURRENCY = "$€£¥₹"
_CHAR_MAP = str.maketrans({
    "\u2212": "-", "\u2012": "-", "\u2013": "-", "\u2014": " ",
    "\u2018": "'", "\u2019": "'", "\u02bc": "'",
})
_CURRENCY_CODE = re.compile(r"(?<!\w)(?:rs\.?|inr|usd|us\$|eur|gbp)\s*(?=[-+]?\d)")
_CODE_SYMBOL = {"rs": "₹", "inr": "₹", "usd": "$", "us$": "$", "eur": "€", "gbp": "£"}
_SYMBOL_GAP = re.compile(rf"([{_CURRENCY}])\s+(?=[-+]?\d)")
_PERCENT_GAP = re.compile(r"(\d)\s+%")
_BRACKETED_AMOUNT = re.compile(rf"\(\s*([{_CURRENCY}]?\d[\d.,]*%?)\s*\)")
_TOKEN = re.compile(rf"[-+]?[{_CURRENCY}]?[-+]?\d+(?:[.,]\d+)*%?|\w+(?:'\w+)*")

_CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
_CONFIDENCE_CAP = {NOT_FOUND: "low", TOO_SHORT: "medium"}


def quote_tokens(text: str) -> List[str]:
    text = unicodedata.normalize("NFKC", html.unescape(text)).translate(_CHAR_MAP).lower()
    text = _CURRENCY_CODE.sub(lambda m: _CODE_SYMBOL[m.group(0).strip().rstrip(".")], text)
    text = _SYMBOL_GAP.sub(r"\1", text)
    text = _PERCENT_GAP.sub(r"\1%", text)
    text = _BRACKETED_AMOUNT.sub(r" -\1 ", text)
    return _TOKEN.findall(text)


def _has_run(haystack: List[str], needle: List[str]) -> bool:
    size = len(needle)
    return any(haystack[i:i + size] == needle for i in range(len(haystack) - size + 1))


def check_quote(quote: object, excerpts: Iterable[str]) -> Optional[str]:
    """Returns None when there is no quote, otherwise FOUND, NOT_FOUND or TOO_SHORT."""
    if quote is None or (isinstance(quote, str) and not quote.strip()):
        return None
    if not isinstance(quote, str):
        return NOT_FOUND
    wanted = quote_tokens(quote)
    if not wanted:
        return TOO_SHORT
    if not any(_has_run(quote_tokens(e or ""), wanted) for e in excerpts):
        return NOT_FOUND
    return FOUND if len(wanted) >= MIN_QUOTE_TOKENS else TOO_SHORT


def vet_quote(result: dict, field: str, excerpts: List[str]) -> dict:
    """
    Keeps result[field] only if the quote was found, and records the verdict
    in result["quote_verdict"]. A quote that is not in the excerpts drops
    confidence to "low"; one too short to prove anything caps it at "medium".
    """
    verdict = check_quote(result.get(field), excerpts)
    result["quote_verdict"] = verdict
    result[field] = result[field].strip() if verdict == FOUND else None

    cap = _CONFIDENCE_CAP.get(verdict)
    current = _CONFIDENCE_RANK.get(result.get("confidence"), len(_CONFIDENCE_RANK))
    if cap and current > _CONFIDENCE_RANK[cap]:
        result["confidence"] = cap
    return result
