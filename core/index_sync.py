"""
Keeps the vector store in step with the SQL database.

Documents and chunks live in SQL; their vectors live in Chroma. The two are
separate stores with separate lifetimes: on an ephemeral disk (Render's free
tier, a wiped ./chroma_store, a new container) Chroma can come back empty
while Postgres still holds every Document row. The content-hash dedupe in
app.ingest_document trusts SQL alone, so without this check a known document
is reported as "already indexed" and retrieval for it silently returns
nothing.

SQL is the source of truth: chunk text is persisted in the `chunks` table, so
missing vectors are rebuilt from it without needing the original upload.
"""
from __future__ import annotations

import logging
from typing import Optional

from core.indexer import VectorIndex
from models import Chunk, Document

logger = logging.getLogger(__name__)


def ensure_document_indexed(db, index: VectorIndex, doc: Document, text: Optional[str]) -> int:
    """
    Make sure every chunk of `doc` has its vector in `index`.

    Returns the number of chunks re-embedded (0 when the index was already
    complete, which is the common case and costs one metadata lookup).

    If the document has no chunk rows at all, it is chunked from `text` and
    the rows are written too. Commits only when it changed something.
    """
    chunks = sorted(doc.chunks, key=lambda c: c.chunk_index)
    if not chunks:
        if not text:
            logger.warning("Document %s has no chunks and no text to rebuild from", doc.id)
            return 0
        texts = index.chunk_text(text)
        vector_ids = index.add_chunks(doc.id, texts)
        for i, (chunk_text, vid) in enumerate(zip(texts, vector_ids)):
            db.add(Chunk(document_id=doc.id, chunk_index=i, text=chunk_text, vector_id=vid))
        db.commit()
        logger.warning("Document %s had no chunk rows; chunked and indexed %d", doc.id, len(texts))
        return len(texts)

    present = set(index.vector_ids_for_document(doc.id))
    missing = sum(1 for c in chunks if c.vector_id not in present)
    if missing == 0:
        return 0

    # Re-embed the whole document, not only the missing chunks: add_chunks
    # assigns ids by position, and re-writing a handful of small vectors is
    # cheaper than reasoning about a half-indexed document.
    vector_ids = index.add_chunks(doc.id, [c.text for c in chunks])
    changed = False
    for chunk, vid in zip(chunks, vector_ids):
        if chunk.vector_id != vid:
            chunk.vector_id = vid
            changed = True
    if changed:
        db.commit()
    logger.warning(
        "Vector store was missing %d of %d vectors for document %s; re-indexed from SQL",
        missing, len(chunks), doc.id,
    )
    return len(chunks)
