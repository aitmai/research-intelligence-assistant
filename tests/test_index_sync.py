"""
Regression tests for SQL <-> Chroma drift.

The SQL database (documents/chunks) and the Chroma vector store are two
separate stores. The README's free-tier deployment (managed Postgres +
ephemeral disk) keeps the SQL rows across a restart but wipes Chroma. Before
this fix, re-uploading a known document hit the content-hash cache, skipped
indexing, and retrieval silently returned zero chunks, so Claude wrote the
brief with no evidence at all.
"""
import io
import shutil
import tempfile

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config import Config
from core.index_sync import ensure_document_indexed
from core.indexer import VectorIndex, hash_text
from models import Base, Chunk, Document
from tests.conftest import FakeExtractor


DOC_TEXT = (
    "Embedded insurance for gig platforms is growing quickly. "
    "Competitors include Lemonade and Slice. Key risk: regulatory change."
)


class RecordingExtractor(FakeExtractor):
    """FakeExtractor that remembers what evidence reached the synthesis step."""

    def __init__(self):
        self.contexts = []

    def synthesize(self, mode, context_chunks, **prompt_vars):
        self.contexts.append(list(context_chunks))
        return super().synthesize(mode, context_chunks, **prompt_vars)


@pytest.fixture()
def fresh_chroma_path():
    path = tempfile.mkdtemp(prefix="chroma_wiped_")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture()
def db(temp_db_url):
    engine = create_engine(temp_db_url)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture()
def index(temp_chroma_path, monkeypatch):
    monkeypatch.setattr(Config, "CHROMA_PATH", temp_chroma_path)
    return VectorIndex(collection_name="test_sync")


def _store_document(db, index, text=DOC_TEXT):
    """Ingest `text` the way app.ingest_document does: SQL rows + vectors."""
    doc = Document(source_type="upload", title="t.txt", content_hash=hash_text(text))
    db.add(doc)
    db.flush()
    chunks = index.chunk_text(text)
    for i, vid in enumerate(index.add_chunks(doc.id, chunks)):
        db.add(Chunk(document_id=doc.id, chunk_index=i, text=chunks[i], vector_id=vid))
    db.commit()
    return doc


# ------------------------------------------------------------ end to end ---

def test_brief_after_vector_store_wipe_still_gets_evidence(
    client, fresh_chroma_path, monkeypatch
):
    """The reported failure: same document, SQL kept, Chroma wiped."""
    import app as app_module

    recorder = RecordingExtractor()
    monkeypatch.setattr(app_module, "get_extractor", lambda: recorder)

    def post():
        return client.post(
            "/brief",
            data={"topic": "Embedded insurance", "documents": (io.BytesIO(DOC_TEXT.encode()), "r.txt")},
            content_type="multipart/form-data",
        )

    assert post().status_code == 200
    assert recorder.contexts[-1], "first run should retrieve the document"

    # Simulate a restart on an ephemeral disk: brand-new, empty Chroma store,
    # same SQL database.
    monkeypatch.setattr(Config, "CHROMA_PATH", fresh_chroma_path)
    wiped_index = VectorIndex(collection_name="test_routes")
    assert wiped_index.collection.count() == 0
    monkeypatch.setattr(app_module, "get_index", lambda: wiped_index)

    assert post().status_code == 200
    evidence = recorder.contexts[-1]
    assert evidence, "retrieval returned nothing: vectors were never rebuilt"
    assert any("Lemonade" in chunk for chunk in evidence)


# ------------------------------------------------------- ensure_document_indexed ---

def test_intact_document_is_left_alone(db, index, monkeypatch):
    doc = _store_document(db, index)
    calls = []
    monkeypatch.setattr(index, "add_chunks", lambda *a, **k: calls.append(a))

    assert ensure_document_indexed(db, index, doc, DOC_TEXT) == 0
    assert calls == [], "no re-embedding when every vector is present"


def test_wiped_store_is_rebuilt_from_sql_chunks(db, index, fresh_chroma_path, monkeypatch):
    doc = _store_document(db, index)
    expected_ids = sorted(c.vector_id for c in doc.chunks)

    monkeypatch.setattr(Config, "CHROMA_PATH", fresh_chroma_path)
    wiped = VectorIndex(collection_name="test_sync")

    # Pass text=None to prove the rebuild uses the persisted chunk text, not
    # the caller's copy of the document.
    assert ensure_document_indexed(db, wiped, doc, None) == len(expected_ids)
    assert sorted(wiped.vector_ids_for_document(doc.id)) == expected_ids
    hits = wiped.query("Lemonade competitors", top_k=3, where={"document_id": doc.id})
    assert hits and "Lemonade" in hits[0][0]


def test_partially_missing_vectors_are_restored(db, index):
    long_text = "Revenue guidance was lowered this quarter. " * 400
    doc = _store_document(db, index, long_text)
    ids = sorted(c.vector_id for c in doc.chunks)
    assert len(ids) > 1
    index.collection.delete(ids=[ids[0]])

    assert ensure_document_indexed(db, index, doc, long_text) == len(ids)
    assert sorted(index.vector_ids_for_document(doc.id)) == ids
    assert ensure_document_indexed(db, index, doc, long_text) == 0  # now stable


def test_document_without_chunk_rows_is_chunked_from_text(db, index):
    """A Document row whose chunks were never written (e.g. a crash between
    flush and commit on another path) is repaired from the caller's text."""
    doc = Document(source_type="upload", title="t.txt", content_hash=hash_text(DOC_TEXT))
    db.add(doc)
    db.commit()

    restored = ensure_document_indexed(db, index, doc, DOC_TEXT)
    assert restored >= 1
    db.refresh(doc)
    assert len(doc.chunks) == restored
    assert sorted(index.vector_ids_for_document(doc.id)) == sorted(c.vector_id for c in doc.chunks)


def test_add_chunks_overwrites_stale_vectors_with_same_id(index):
    """Chroma's add() silently keeps the old vector when an id already exists,
    which would make a rebuild a no-op. add_chunks must replace it."""
    index.add_chunks(1, ["stale text about cafeterias"])
    index.add_chunks(1, ["fresh text about revenue guidance"])
    got = index.collection.get(ids=["doc1-chunk0"])
    assert got["documents"] == ["fresh text about revenue guidance"]
