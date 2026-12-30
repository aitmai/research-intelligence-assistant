"""Offline regression tests for Signal Monitor. Run with unittest or pytest."""
import unittest
from pathlib import Path
from unittest.mock import Mock

from core.quote_validator import quote_status
from core.retriever import run_extraction


FILING = (Path(__file__).resolve().parents[1] / "sample_data" / "demo_filing.txt").read_text(
    encoding="utf-8"
)
MARGIN = "Gross margin for the quarter was 62.4%"


class QuoteMatchingTests(unittest.TestCase):
    def test_sample_filing(self):
        self.assertEqual(quote_status(MARGIN, [FILING]), "verified")
        self.assertEqual(quote_status(MARGIN.replace("62.4", "72.4"), [FILING]), "unmatched")

    def test_match_in_later_chunk_with_different_whitespace(self):
        chunks = ["Unrelated text.", "We are\nrevising our   guidance."]
        self.assertEqual(quote_status("We  are revising our guidance", chunks), "verified")

    def test_filing_html_and_entities(self):
        chunks = ["<p>Gross margin for the quarter was&nbsp;<span>62.4%</span>.</p>"]
        self.assertEqual(quote_status(MARGIN, chunks), "verified")

    def test_inline_markup_cannot_turn_part_of_a_number_into_a_quote(self):
        for markup, fragment in [
            ("<span>6</span><span>2.4%</span>", "2.4%"),
            ("<span>62.</span><b>4%</b>", "4%"),
            ("<ix:nonFraction>62.4</ix:nonFraction>%", "62.4"),
        ]:
            with self.subTest(markup=markup):
                chunks = [f"<p>Gross margin for the quarter was {markup}.</p>"]
                self.assertEqual(quote_status(fragment, chunks), "unmatched")
                self.assertEqual(quote_status(MARGIN, chunks), "verified")

    def test_html_keeps_the_sign_but_separates_table_cells(self):
        self.assertEqual(quote_status("-12.5%", ["<span>-</span>12.5%"]), "verified")
        self.assertEqual(quote_status("12.5%", ["<span>-</span>12.5%"]), "unmatched")
        cells = ["<tr><td>6</td><td>2.4%</td></tr>"]
        self.assertEqual(quote_status("62.4%", cells), "unmatched")
        self.assertEqual(quote_status("2.4%", cells), "verified")

    def test_no_match_in_html_attributes_or_script(self):
        chunks = ['<p title="hidden text">Revenue</p><script>secret value</script>'
                  '<ix:header><ix:hidden>hidden figure</ix:hidden></ix:header>']
        for quote in ("hidden text", "secret value", "hidden figure"):
            self.assertEqual(quote_status(quote, chunks), "unmatched")

    def test_exact_text_required(self):
        for quote in ("margin rose", "Margin fell", "argin fell", "margin fel", "margin f.ll"):
            with self.subTest(quote=quote):
                self.assertEqual(quote_status(quote, ["margin fell"]), "unmatched")

    def test_no_stitching_or_missing_evidence(self):
        self.assertEqual(quote_status("margin fell", ["margin", "fell"]), "unmatched")
        self.assertEqual(quote_status("margin fell", []), "unmatched")

    def test_numeric_fragments(self):
        for source, quote in [
            ("62.4%", "2.4%"), ("62.4%", "4%"), ("62.4%", ".4%"),
            ("62.4%", "62"), ("62.4%", "62."), ("62.4%", "62.4"),
            ("1,500", "500"), ("1,500", "1"), ("-12.5%", "12.5%"),
            ("\u221212.5%", "12.5%"), ("- 12.5%", "12.5%"), ("$15", "15"),
            ("-$15", "$15"), ("margin was 62.4%", "margin was 62"),
        ]:
            with self.subTest(source=source, quote=quote):
                self.assertEqual(quote_status(quote, [source]), "unmatched")

    def test_complete_numbers_and_punctuation(self):
        for quote in ("62.4%", "-12.5%", "$1,500", "1,200.40", "R&D (net)"):
            with self.subTest(quote=quote):
                self.assertEqual(quote_status(quote, [f"Reported {quote}."]), "verified")

    def test_quote_length_limit(self):
        words = FILING.split()
        self.assertEqual(quote_status(" ".join(words[:19]), [FILING]), "verified")
        self.assertEqual(quote_status(" ".join(words[:20]), [FILING]), "invalid")

    def test_empty_is_distinct_from_malformed(self):
        for quote in ("", " \t\n"):
            self.assertEqual(quote_status(quote, []), "absent")
        for quote in (None, 42, [], {}, "..."):
            self.assertEqual(quote_status(quote, []), "invalid")


class ExtractionTests(unittest.TestCase):
    def extract(self, response, mode="monitor"):
        index, extractor = Mock(), Mock()
        index.query.return_value = [(MARGIN, {}, 0.1), ("Revenue doubled.", {}, 0.8)]
        extractor.filter_relevant_chunks.return_value = ([MARGIN], 2)
        extractor.synthesize.return_value = response
        result = run_extraction(index, extractor, mode, "guidance", document_ids=[1])
        extractor.synthesize.assert_called_once_with(mode, [MARGIN])
        return result

    def test_verified_preserves_confidence_and_run_counts(self):
        result = self.extract({"key_quote": MARGIN, "confidence": "medium"})
        self.assertEqual(result["key_quote"], MARGIN)
        self.assertEqual(result["confidence"], "medium")
        self.assertEqual(result["_meta"], {
            "chunks_considered": 2, "chunks_used": 1, "quote_status": "verified",
        })

    def test_filtered_out_chunk_is_not_evidence(self):
        result = self.extract({"key_quote": "Revenue doubled.", "confidence": "high"})
        self.assertEqual(result["key_quote"], "")
        self.assertEqual(result["confidence"], "low")
        self.assertEqual(result["_meta"]["quote_status"], "unmatched")

    def test_missing_or_invalid_quote_downgrades_confidence(self):
        for fields in ({}, {"key_quote": None}, {"key_quote": [MARGIN]}):
            result = self.extract({**fields, "confidence": "high", "margin_trend": "declining"})
            self.assertEqual(result["key_quote"], "")
            self.assertEqual(result["confidence"], "low")
            self.assertEqual(result["margin_trend"], "declining")
            self.assertEqual(result["_meta"]["quote_status"], "invalid")

    def test_model_can_explicitly_omit_a_quote(self):
        result = self.extract({"key_quote": "  ", "confidence": "medium"})
        self.assertEqual(result["key_quote"], "")
        self.assertEqual(result["confidence"], "medium")
        self.assertEqual(result["_meta"]["quote_status"], "absent")

    def test_error_cannot_bypass_quote_check(self):
        result = self.extract({"error": "Unavailable", "key_quote": "Invented"})
        self.assertNotIn("key_quote", result)
        self.assertEqual(result["error"], "Unavailable")

    def test_briefs_and_extraction_errors_skip_validation(self):
        for mode, fields in (("brief", {"market_size": "Unknown", "confidence": "medium"}),
                             ("monitor", {"error": "Unavailable", "confidence": "low"})):
            result = self.extract(fields.copy(), mode)
            self.assertNotIn("quote_status", result.pop("_meta"))
            self.assertEqual(result, fields)
