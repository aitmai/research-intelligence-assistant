import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import core.reconcile as reconcile_module
from config import Config
from app import ingest_document
from core.indexer import VectorIndex
from core.reconcile import reconcile_index
from models import Chunk, ensure_schema

COLLECTION = "reconcile_tests"
LONG_TEXT = "Backlog grew in the defence segment while civil aviation orders slowed. " * 250
SHORT_TEXT = "A brand new memo about warehouse automation pilots in Pune."


def make_session(url):
    engine = create_engine(url)
    ensure_schema(engine)
    return engine, sessionmaker(bind=engine)()


@pytest.fixture()
def db(temp_db_url):
    engine, session = make_session(temp_db_url)
    yield session
    session.close()
    engine.dispose()


def open_index(path, monkeypatch):
    monkeypatch.setattr(Config, "CHROMA_PATH", str(path))
    return VectorIndex(collection_name=COLLECTION)


def store(db, index, text):
    doc, _cached = ingest_document(db, index, "upload", "memo.txt", text)
    return doc


def sql_vector_ids(db):
    return set(db.scalars(select(Chunk.vector_id)))


def texts_for(index, document_id):
    return [text for text, _m, _d in index.query("segment orders", top_k=50, where={"document_id": document_id})]


def test_reconcile_refills_an_empty_store_from_chunk_rows(db, tmp_path, monkeypatch):
    first = open_index(tmp_path / "before", monkeypatch)
    doc_a = store(db, first, LONG_TEXT)
    doc_b = store(db, first, SHORT_TEXT)
    assert len(sql_vector_ids(db)) > 2

    rebuilt = open_index(tmp_path / "after", monkeypatch)
    assert rebuilt.stored_ids() == set()

    outcome = reconcile_index(db, rebuilt)

    assert outcome.restored == len(sql_vector_ids(db))
    assert outcome.removed == 0
    assert rebuilt.stored_ids() == sql_vector_ids(db)
    assert texts_for(rebuilt, doc_b.id) == [SHORT_TEXT]
    assert len(texts_for(rebuilt, doc_a.id)) == len(doc_a.chunks)


def test_reconcile_twice_is_a_no_op_with_no_duplicates(db, tmp_path, monkeypatch):
    index = open_index(tmp_path / "store", monkeypatch)
    store(db, index, LONG_TEXT)
    index.delete_vectors(sorted(index.stored_ids()))
    reconcile_index(db, index)
    count_after_first = index.collection.count()

    def fail(_texts):
        raise AssertionError("nothing should be re-embedded when SQL and Chroma agree")

    monkeypatch.setattr(index.embedder, "embed_documents", fail)
    reopened = VectorIndex(collection_name=COLLECTION)
    monkeypatch.setattr(reopened.embedder, "embed_documents", fail)

    assert reconcile_index(db, reopened) == (0, 0)
    assert reopened.collection.count() == count_after_first == len(sql_vector_ids(db))


def test_reconcile_embeds_just_the_one_missing_chunk(db, tmp_path, monkeypatch):
    index = open_index(tmp_path / "store", monkeypatch)
    store(db, index, LONG_TEXT)
    gone = sorted(index.stored_ids())[0]
    index.delete_vectors([gone])

    embedded = []
    real_embed = index.embedder.embed_documents
    monkeypatch.setattr(index.embedder, "embed_documents", lambda texts: embedded.extend(texts) or real_embed(texts))

    assert reconcile_index(db, index) == (1, 0)
    assert len(embedded) == 1
    assert index.stored_ids() == sql_vector_ids(db)


def test_reconcile_handles_more_chunks_than_one_batch(db, tmp_path, monkeypatch):
    monkeypatch.setattr(reconcile_module, "BATCH_SIZE", 2)
    index = open_index(tmp_path / "store", monkeypatch)
    store(db, index, LONG_TEXT)
    store(db, index, SHORT_TEXT)
    total = len(sql_vector_ids(db))
    assert total > 2
    index.delete_vectors(sorted(index.stored_ids()))

    assert reconcile_index(db, index).restored == total
    assert index.stored_ids() == sql_vector_ids(db)


def test_reconcile_deletes_vectors_of_a_wiped_database(tmp_path, monkeypatch):
    index = open_index(tmp_path / "kept", monkeypatch)
    old_engine, old_db = make_session(f"sqlite:///{tmp_path / 'old.db'}")
    old_id = store(old_db, index, LONG_TEXT).id
    old_db.close()
    old_engine.dispose()

    new_engine, new_db = make_session(f"sqlite:///{tmp_path / 'new.db'}")
    try:
        outcome = reconcile_index(new_db, index)
        assert outcome.removed > 0 and outcome.restored == 0
        assert index.stored_ids() == set()

        new_doc = store(new_db, index, SHORT_TEXT)
        assert new_doc.id == old_id
        assert texts_for(index, new_doc.id) == [SHORT_TEXT]
    finally:
        new_db.close()
        new_engine.dispose()


def test_reused_document_id_returns_only_the_new_text(tmp_path, monkeypatch):
    index = open_index(tmp_path / "store", monkeypatch)
    index.add_chunks(1, index.chunk_text(LONG_TEXT))
    assert len(texts_for(index, 1)) > 1

    index.add_chunks(1, [SHORT_TEXT])
    assert texts_for(index, 1) == [SHORT_TEXT]

    index.add_chunks(1, [])
    assert texts_for(index, 1) == []


def test_get_index_reconciles_on_first_open(db, tmp_path, monkeypatch):
    import app as app_module

    store(db, open_index(tmp_path / "before", monkeypatch), SHORT_TEXT)
    monkeypatch.setattr(Config, "CHROMA_PATH", str(tmp_path / "after"))
    monkeypatch.setattr(app_module, "SessionLocal", sessionmaker(bind=db.get_bind()))
    monkeypatch.setattr(app_module, "_index", None)

    index = app_module.get_index()
    assert "doc1-chunk0" in index.stored_ids()
    assert app_module.get_index() is index


def test_get_index_survives_a_reconcile_error(db, tmp_path, monkeypatch):
    import app as app_module

    def broken(_db, _index):
        raise RuntimeError("boom")

    monkeypatch.setattr(Config, "CHROMA_PATH", str(tmp_path / "store"))
    monkeypatch.setattr(app_module, "SessionLocal", sessionmaker(bind=db.get_bind()))
    monkeypatch.setattr(app_module, "reconcile_index", broken)
    monkeypatch.setattr(app_module, "_index", None)

    assert isinstance(app_module.get_index(), VectorIndex)
