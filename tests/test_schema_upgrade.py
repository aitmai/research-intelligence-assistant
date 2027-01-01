from datetime import datetime

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

import models
from models import Signal, ensure_schema

SIGNALS_BEFORE_VERDICT = """
CREATE TABLE signals (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL,
    company_ticker VARCHAR(16) NOT NULL,
    filing_date DATETIME,
    guidance_direction VARCHAR(16),
    margin_trend VARCHAR(16),
    sentiment_score FLOAT,
    key_quote TEXT,
    confidence VARCHAR(16),
    created_at DATETIME
)
"""


@pytest.fixture()
def engine(temp_db_url):
    eng = create_engine(temp_db_url)
    yield eng
    eng.dispose()


def signal_columns(engine):
    return {c["name"] for c in inspect(engine).get_columns("signals")}


def test_existing_signals_table_gains_quote_verdict_and_keeps_rows(engine):
    with engine.begin() as conn:
        conn.execute(text(SIGNALS_BEFORE_VERDICT))
        conn.execute(text(
            "INSERT INTO signals (document_id, company_ticker, key_quote, confidence) "
            "VALUES (1, 'OLD', 'an older quote', 'high')"
        ))

    ensure_schema(engine)
    ensure_schema(engine)

    assert "quote_verdict" in signal_columns(engine)
    with engine.connect() as conn:
        row = conn.execute(text("SELECT company_ticker, key_quote, quote_verdict FROM signals")).one()
    assert tuple(row) == ("OLD", "an older quote", None)

    session = sessionmaker(bind=engine)()
    session.add(Signal(document_id=1, company_ticker="NEW", filing_date=datetime(2026, 6, 30),
                       key_quote="a checked quote", quote_verdict="found"))
    session.commit()
    assert session.query(Signal).filter_by(company_ticker="NEW").one().quote_verdict == "found"
    session.close()


def test_fresh_database_gets_every_table_and_the_new_column(engine):
    ensure_schema(engine)
    assert set(models.Base.metadata.tables) <= set(inspect(engine).get_table_names())
    assert "quote_verdict" in signal_columns(engine)


def test_column_added_by_another_process_first_is_not_an_error(engine, monkeypatch):
    ensure_schema(engine)
    real_has_column = models._has_column
    calls = []

    def stale_then_real(eng, table, column):
        calls.append(column)
        return False if len(calls) == 1 else real_has_column(eng, table, column)

    monkeypatch.setattr(models, "_has_column", stale_then_real)
    ensure_schema(engine)
    assert len(calls) == 2


def test_alter_failure_is_raised_when_the_column_is_still_missing(engine, monkeypatch):
    with engine.begin() as conn:
        conn.execute(text(SIGNALS_BEFORE_VERDICT))
    monkeypatch.setattr(models, "ADDED_COLUMNS", [("signals", "quote_verdict", "NOT A TYPE (")])
    with pytest.raises(DBAPIError):
        ensure_schema(engine)
    assert "quote_verdict" not in signal_columns(engine)
