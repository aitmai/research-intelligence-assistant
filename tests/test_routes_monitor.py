from ingestion import edgar_fetch
from models import Signal


def test_monitor_get_renders_form(client):
    resp = client.get("/monitor")
    assert resp.status_code == 200
    assert b"Signal Monitor" in resp.data


def test_monitor_post_without_ticker_redirects_with_flash(client):
    resp = client.post("/monitor", data={}, follow_redirects=True)
    assert b"Please provide a ticker" in resp.data


def test_monitor_post_with_sample_data_creates_signal(client):
    resp = client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})
    assert resp.status_code == 200
    assert b"Signal Timeline: DEMO" in resp.data
    assert b"lowered" in resp.data  # from FakeExtractor
    assert b"margin pressure to persist through the next two quarters" in resp.data


def test_monitor_timeline_view_shows_past_signals(client):
    client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})
    resp = client.get("/monitor/DEMO")
    assert resp.status_code == 200
    assert b"Signal Timeline: DEMO" in resp.data


def test_monitor_timeline_empty_for_unknown_ticker(client):
    resp = client.get("/monitor/UNKNOWN")
    assert resp.status_code == 200
    assert b"No signals yet for UNKNOWN" in resp.data


def _signals():
    import app as app_module
    return app_module.SessionLocal().query(Signal).all()


def test_monitor_shows_a_quote_found_in_the_filing(client):
    resp = client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})
    assert b"Found in filing" in resp.data
    [signal] = _signals()
    assert signal.quote_verdict == "found"
    assert signal.confidence == "high"


def test_monitor_drops_an_invented_quote_and_warns(client):
    client.fake_extractor.monitor_quote = "We are raising our full-year revenue guidance"
    resp = client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})

    assert b"raising our full-year revenue guidance" not in resp.data
    assert b"was not found in the filing excerpts" in resp.data
    assert b"Model quote not found in the filing, removed" in resp.data
    [signal] = _signals()
    assert signal.key_quote is None
    assert signal.quote_verdict == "not_found"
    assert signal.confidence == "low"


def test_monitor_null_quote_is_saved_without_a_warning(client):
    client.fake_extractor.monitor_quote = None
    resp = client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})

    assert b"not found in the filing" not in resp.data
    [signal] = _signals()
    assert signal.key_quote is None
    assert signal.quote_verdict is None
    assert signal.confidence == "high"


def test_monitor_blank_filing_gets_no_signal_and_no_model_call(client, monkeypatch):
    monkeypatch.setattr(edgar_fetch, "list_recent_filings", lambda ticker, limit=3: [
        {"form": "10-Q", "filing_date": "2026-05-01"},
    ])
    monkeypatch.setattr(edgar_fetch, "fetch_filing_text", lambda filing: "  \n ")

    resp = client.post("/monitor", data={"ticker": "EMPTY"})

    assert b"No signal for EMPTY 10-Q 2026-05-01" in resp.data
    assert client.fake_extractor.model_calls == 0
    assert _signals() == []

