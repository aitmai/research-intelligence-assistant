"""
Brings the Chroma collection back in line with the chunks table.

Each row in the chunks table stores the chunk text and its vector_id, so the
table alone is enough to rebuild the collection. The collection and the
table can drift apart in two ways:

  - the Chroma directory is lost while the database is kept (Postgres
    survives a deploy, the local disk does not), so chunk rows point at
    vectors that no longer exist and scoped retrieval finds nothing;
  - the database is reset while the Chroma directory is kept, so the
    collection still holds vectors for rows that are gone. Document ids
    restart at 1 in a fresh database, so those leftovers would be returned
    for a new, unrelated document that reuses the id.

reconcile_index() re-embeds the first kind from the stored chunk text and
deletes the second kind. When the two already agree it embeds nothing.
"""
from __future__ import annotations
import logging
from typing import Iterator, List, NamedTuple

from sqlalchemy import select

from core.indexer import VectorIndex
from models import Chunk

logger = logging.getLogger(__name__)

BATCH_SIZE = 256


class ReconcileResult(NamedTuple):
    restored: int
    removed: int


def _batches(ids: List[str]) -> Iterator[List[str]]:
    for start in range(0, len(ids), BATCH_SIZE):
        yield ids[start:start + BATCH_SIZE]


def reconcile_index(db, index: VectorIndex) -> ReconcileResult:
    expected = set(db.scalars(select(Chunk.vector_id)))
    stored = index.stored_ids()
    missing = sorted(expected - stored)
    orphaned = sorted(stored - expected)

    for batch in _batches(missing):
        rows = db.scalars(
            select(Chunk).where(Chunk.vector_id.in_(batch)).order_by(Chunk.id)
        ).all()
        by_id = {row.vector_id: row for row in rows}
        index.write_vectors(
            list(by_id),
            [row.text for row in by_id.values()],
            [{"document_id": row.document_id, "chunk_index": row.chunk_index} for row in by_id.values()],
        )

    for batch in _batches(orphaned):
        index.delete_vectors(batch)

    if missing or orphaned:
        logger.info("Vector index reconciled: %d restored, %d removed", len(missing), len(orphaned))
    return ReconcileResult(restored=len(missing), removed=len(orphaned))
