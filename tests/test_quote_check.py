import pytest

from core.quote_check import (
    FOUND, MIN_QUOTE_TOKENS, NOT_FOUND, TOO_SHORT, check_quote, quote_tokens, vet_quote,
)

EXCERPTS = [
    "Net revenue fell to $3.8 billion. Operating margin moved -1.9% as freight costs rose, "
    "while unit volumes grew 13.7% across all regions.",
    "In India, segment sales reached \u20b91,250 crore and the board called the company\u2019s "
    "outlook \u201ccautiously optimistic\u201d for the year ahead.",
    "Free cash flow was ($120) million in the quarter, reflecting working-capital timing.",
]


@pytest.mark.parametrize("quote", [
    "Net revenue fell to $3.8 billion",
    "NET  revenue fell\nto   $3.8 billion",
    "Net revenue fell to $3.8 billion.",
    "...Net revenue fell to $3.8 billion...",
    "\u2026unit volumes grew 13.7% across all regions\u2026",
    "the board called the company's outlook \"cautiously optimistic\"",
    "\u201cthe board called the company\u2019s outlook\u201d",
    "segment sales reached \u20b9 1,250 crore",
    "segment sales reached Rs. 1,250 crore",
    "Free cash flow was ($120) million in the quarter",
    "Operating margin moved \u22121.9% as freight costs rose",
])
def test_cosmetic_differences_still_count_as_found(quote):
    assert check_quote(quote, EXCERPTS) == FOUND


@pytest.mark.parametrize("quote", [
    "Net revenue fell to $4.8 billion",
    "Net revenue rose to $3.8 billion",
    "Operating margin moved 1.9% as freight costs rose",
    "margin moved +1.9% as freight costs rose",
    "unit volumes grew 3.7% across all regions",
    "Net revenue fell to 3.8 billion",
    "segment sales reached 1,250 crore",
    "segment sales reached $1,250 crore",
    "Free cash flow was $120 million in the quarter",
    "Net revenue fell ... as freight costs rose",
    "for the year ahead. Free cash flow was",
])
def test_changed_words_numbers_or_signs_are_rejected(quote):
    assert check_quote(quote, EXCERPTS) == NOT_FOUND


def test_sign_must_match_in_both_directions():
    assert check_quote("churn ended 0.8% below target", ["churn ended -0.8% below target"]) == NOT_FOUND
    assert check_quote("churn ended -0.8% below target", ["churn ended 0.8% below target"]) == NOT_FOUND


def test_tokens_keep_sign_and_currency_with_the_number():
    assert quote_tokens("dropped -0.8% to $9.1bn") == ["dropped", "-0.8%", "to", "$9.1", "bn"]
    assert quote_tokens("(7.5%)") == ["-7.5%"]


@pytest.mark.parametrize("quote", ["freight costs", "...", "\u2014", "13.7%"])
def test_tiny_quotes_are_not_evidence_even_when_present(quote):
    assert check_quote(quote, EXCERPTS) == TOO_SHORT


def test_tiny_quote_that_is_absent_is_rejected_not_excused():
    assert check_quote("margin of 71.0%", EXCERPTS) == NOT_FOUND


def test_length_floor_counts_tokens_not_characters():
    quote = "unit volumes grew 13.7%"
    assert len(quote_tokens(quote)) == MIN_QUOTE_TOKENS
    assert check_quote(quote, EXCERPTS) == FOUND


@pytest.mark.parametrize("quote", [None, "", "   \n"])
def test_no_quote_gets_no_verdict(quote):
    assert check_quote(quote, EXCERPTS) is None


@pytest.mark.parametrize("quote", [123, 3.8, ["Net revenue fell to $3.8 billion"], {"text": "x"}])
def test_wrong_type_quote_is_rejected(quote):
    assert check_quote(quote, EXCERPTS) == NOT_FOUND


def test_nothing_is_found_without_excerpts():
    assert check_quote("Net revenue fell to $3.8 billion", []) == NOT_FOUND
    assert check_quote("Net revenue fell to $3.8 billion", [None, ""]) == NOT_FOUND


def test_vet_trims_and_keeps_a_found_quote():
    result = vet_quote({"key_quote": "  Net revenue fell to $3.8 billion ", "confidence": "high"}, "key_quote", EXCERPTS)
    assert result == {"key_quote": "Net revenue fell to $3.8 billion", "quote_verdict": FOUND, "confidence": "high"}


@pytest.mark.parametrize("before", ["high", "medium", "low", None, "very high"])
def test_vet_removes_a_rejected_quote_and_forces_low_confidence(before):
    result = vet_quote({"key_quote": "Net revenue fell to $4.8 billion", "confidence": before}, "key_quote", EXCERPTS)
    assert result["key_quote"] is None
    assert result["quote_verdict"] == NOT_FOUND
    assert result["confidence"] == "low"


@pytest.mark.parametrize("before, after", [("high", "medium"), ("medium", "medium"), ("low", "low")])
def test_vet_tiny_quote_limits_confidence_to_medium(before, after):
    result = vet_quote({"key_quote": "freight costs", "confidence": before}, "key_quote", EXCERPTS)
    assert result["key_quote"] is None
    assert result["quote_verdict"] == TOO_SHORT
    assert result["confidence"] == after


@pytest.mark.parametrize("payload", [{"key_quote": None}, {"key_quote": ""}, {}])
def test_vet_without_a_quote_changes_nothing_but_the_field(payload):
    result = vet_quote({**payload, "confidence": "high"}, "key_quote", EXCERPTS)
    assert result == {"key_quote": None, "quote_verdict": None, "confidence": "high"}
