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
    assert b"Gross margin for the quarter was 62.4%" in resp.data
    assert b"badge-high" in resp.data


def test_monitor_drops_fabricated_quote_before_saving(client, monkeypatch):
    import app
    from models import Signal

    fabricated = "Gross margin for the quarter was 72.4%"
    monkeypatch.setattr(app.get_extractor(), "synthesize", lambda *args, **kwargs: {
        "key_quote": fabricated, "confidence": "high", "margin_trend": "declining",
    })
    response = client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})
    assert b"Could not verify the quote" in response.data
    with app.SessionLocal() as db:
        signal = db.query(Signal).one()
        assert signal.key_quote == ""
        assert signal.confidence == "low"
        assert signal.margin_trend == "declining"
    for page in (response, client.get("/monitor/DEMO")):
        assert page.status_code == 200
        assert fabricated.encode() not in page.data
        assert b"No verified quote" in page.data
        assert b"badge-low" in page.data


def test_monitor_timeline_view_shows_past_signals(client):
    client.post("/monitor", data={"ticker": "demo", "use_sample": "on"})
    resp = client.get("/monitor/DEMO")
    assert resp.status_code == 200
    assert b"Signal Timeline: DEMO" in resp.data


def test_monitor_timeline_empty_for_unknown_ticker(client):
    resp = client.get("/monitor/UNKNOWN")
    assert resp.status_code == 200
    assert b"No signals yet for UNKNOWN" in resp.data
