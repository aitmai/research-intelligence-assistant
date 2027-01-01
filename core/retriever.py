"""
Mode-aware retrieval + extraction orchestration.

This is the one function both product modes call:
    run_extraction(mode, query, document_ids, **prompt_vars)

Same retrieval layer (VectorIndex), same two-tier Claude pipeline
(ClaudeExtractor) — the only thing that changes between "opportunity brief"
and "signal monitor" is the query text, the metadata filter, and the
prompt_vars passed through to the synthesis prompt.

document_ids=None searches the whole collection. A list limits the search
to those documents, and an empty list means there is nothing to search: it
is never widened to the whole collection. When nothing is retrieved, no
model is called and NoEvidenceError is raised for the route to report.
"""
from __future__ import annotations
from typing import List, Optional

from core.indexer import VectorIndex
from core.claude_client import ClaudeExtractor
from core.prompts import MODES
from core.quote_check import vet_quote


class NoEvidenceError(Exception):
    """Nothing was retrieved to base an answer on, so the model was not called."""


def run_extraction(
    index: VectorIndex,
    extractor: ClaudeExtractor,
    mode: str,
    query: str,
    document_ids: Optional[List[int]] = None,
    top_k: Optional[int] = None,
    **prompt_vars,
) -> dict:
    """
    1. Retrieve top_k chunks relevant to `query`, optionally scoped to
       specific document_ids.
    2. Tier 1 (Haiku): filter to genuinely relevant chunks.
    3. Tier 2 (Sonnet): synthesize into the mode's structured JSON schema.
    4. If the mode names a quote_field, keep that quote only if it appears
       in the excerpts the model was given (see core/quote_check.py).

    Raises NoEvidenceError, before any model call, if the scope is empty or
    retrieval finds no chunks.

    Returns a dict with the schema fields plus '_meta' run stats
    (chunks_considered / chunks_used) for the run_history audit log.
    """
    if document_ids is None:
        where = None
    elif document_ids:
        where = {"document_id": {"$in": list(document_ids)}}
    else:
        raise NoEvidenceError("No documents were in scope, so nothing was searched.")

    hits = index.query(query, top_k=top_k, where=where)
    candidate_chunks = [text for text, _meta, _dist in hits if (text or "").strip()]
    if not candidate_chunks:
        raise NoEvidenceError("The selected documents have no searchable text.")

    relevant_chunks, considered = extractor.filter_relevant_chunks(query, candidate_chunks)
    result = extractor.synthesize(mode, relevant_chunks, **prompt_vars)

    quote_field = MODES[mode].get("quote_field")
    if quote_field:
        vet_quote(result, quote_field, relevant_chunks)

    result["_meta"] = {
        "chunks_considered": considered,
        "chunks_used": len(relevant_chunks),
    }
    return result
