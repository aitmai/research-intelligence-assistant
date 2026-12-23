from unittest.mock import Mock

import pytest

from core.retriever import run_extraction


@pytest.fixture
def pipeline():
    index = Mock()
    index.query.return_value = [
        ("Selected document evidence", {"document_id": 7}, 0.1),
    ]
    extractor = Mock()
    extractor.filter_relevant_chunks.return_value = (["Selected document evidence"], 1)
    extractor.synthesize.return_value = {"confidence": "high"}
    return index, extractor


@pytest.mark.parametrize("mode", ["brief", "monitor"])
def test_empty_document_scope_never_queries_shared_index(pipeline, mode):
    index, extractor = pipeline

    result = run_extraction(index, extractor, mode, "query", document_ids=[])

    index.query.assert_not_called()
    extractor.filter_relevant_chunks.assert_not_called()
    extractor.synthesize.assert_not_called()
    assert result["confidence"] == "low"
    assert "error" in result
    assert result["_meta"] == {"chunks_considered": 0, "chunks_used": 0}


@pytest.mark.parametrize("document_ids", [[999], None])
def test_no_retrieved_chunks_skips_model_calls(pipeline, document_ids):
    index, extractor = pipeline
    index.query.return_value = []

    result = run_extraction(index, extractor, "brief", "query", document_ids=document_ids)

    where = {"document_id": {"$in": document_ids}} if document_ids is not None else None
    index.query.assert_called_once_with("query", top_k=None, where=where)
    extractor.filter_relevant_chunks.assert_not_called()
    extractor.synthesize.assert_not_called()
    assert result["confidence"] == "low"
    assert "error" in result
    assert result["_meta"] == {"chunks_considered": 0, "chunks_used": 0}


@pytest.mark.parametrize("document_ids", [[7], [7, 8], None])
def test_valid_scope_preserves_extraction_pipeline(pipeline, document_ids):
    index, extractor = pipeline

    result = run_extraction(
        index, extractor, "brief", "query", document_ids=document_ids,
        top_k=3, topic="Test topic",
    )

    where = {"document_id": {"$in": document_ids}} if document_ids is not None else None
    index.query.assert_called_once_with("query", top_k=3, where=where)
    extractor.filter_relevant_chunks.assert_called_once_with(
        "query", ["Selected document evidence"]
    )
    extractor.synthesize.assert_called_once_with(
        "brief", ["Selected document evidence"], topic="Test topic"
    )
    assert result == {
        "confidence": "high",
        "_meta": {"chunks_considered": 1, "chunks_used": 1},
    }
