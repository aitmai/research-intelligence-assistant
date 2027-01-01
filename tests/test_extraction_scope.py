import pytest

from core.retriever import NoEvidenceError, run_extraction


class StubIndex:
    def __init__(self, hits=()):
        self.hits = list(hits)
        self.filters = []

    def query(self, query_text, top_k=None, where=None):
        self.filters.append(where)
        return [(text, {}, 0.1) for text in self.hits]


class StubExtractor:
    def __init__(self, answer=None, keep=None):
        self.answer = answer or {"confidence": "high"}
        self.keep = keep
        self.seen_by_model = None

    def filter_relevant_chunks(self, question, chunks):
        kept = [c for c in chunks if self.keep is None or self.keep in c]
        return kept, len(chunks)

    def synthesize(self, mode, context_chunks, **prompt_vars):
        self.seen_by_model = list(context_chunks)
        return dict(self.answer)


def test_empty_scope_raises_before_any_search_or_model_call():
    index, extractor = StubIndex(hits=["unrelated text from some other upload"]), StubExtractor()
    with pytest.raises(NoEvidenceError, match="nothing was searched"):
        run_extraction(index, extractor, mode="brief", query="anything", document_ids=[])
    assert index.filters == []
    assert extractor.seen_by_model is None


def test_no_scope_still_searches_the_whole_collection():
    index = StubIndex(hits=["some text"])
    run_extraction(index, StubExtractor(), mode="brief", query="q", document_ids=None)
    assert index.filters == [None]


def test_scope_is_passed_to_the_vector_query():
    index = StubIndex(hits=["some text"])
    run_extraction(index, StubExtractor(), mode="brief", query="q", document_ids=[3, 5])
    assert index.filters == [{"document_id": {"$in": [3, 5]}}]


@pytest.mark.parametrize("hits", [[], ["", "   \n"]])
def test_scoped_search_with_no_text_raises_before_the_model(hits):
    extractor = StubExtractor()
    with pytest.raises(NoEvidenceError):
        run_extraction(StubIndex(hits=hits), extractor, mode="monitor", query="q", document_ids=[7])
    assert extractor.seen_by_model is None


def test_quote_in_a_chunk_dropped_by_tier1_does_not_count():
    hits = [
        "Guidance for the year was cut to a range of 4% to 6%.",
        "Headcount rose by 300 engineers to support the new platform.",
    ]
    extractor = StubExtractor(
        answer={"key_quote": "Headcount rose by 300 engineers", "confidence": "high"},
        keep="Guidance",
    )
    result = run_extraction(StubIndex(hits=hits), extractor, mode="monitor", query="q", document_ids=[1])
    assert extractor.seen_by_model == [hits[0]]
    assert result["quote_verdict"] == "not_found"
    assert result["key_quote"] is None
    assert result["confidence"] == "low"


def test_monitor_quote_found_in_excerpt_is_kept():
    extractor = StubExtractor(answer={"key_quote": "cut to a range of 4% to 6%", "confidence": "high"})
    result = run_extraction(
        StubIndex(hits=["Guidance for the year was cut to a range of 4% to 6%."]),
        extractor, mode="monitor", query="q", document_ids=[1],
    )
    assert result["quote_verdict"] == "found"
    assert result["key_quote"] == "cut to a range of 4% to 6%"
    assert result["_meta"] == {"chunks_considered": 1, "chunks_used": 1}


def test_brief_results_are_not_quote_checked():
    result = run_extraction(StubIndex(hits=["text"]), StubExtractor(), mode="brief", query="q", document_ids=[1])
    assert "quote_verdict" not in result
