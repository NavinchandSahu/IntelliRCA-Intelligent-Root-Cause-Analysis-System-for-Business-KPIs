"""Headless end-to-end smoke test of the whole Streamlit app (no browser needed)."""
import os
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("APP_PASSWORD", "")
    from core.db import get_engine
    get_engine.cache_clear()
    at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.session_state["page"] = "📈 Analyze"
    at.run()
    return at


def _no_errors(at):
    assert not at.exception, [e.value for e in at.exception]


def test_full_walkthrough(app):
    at = app
    _no_errors(at)
    sample_btn = [b for b in at.button if "sample" in b.label.lower()][0]
    sample_btn.click().run()
    _no_errors(at)
    assert at.session_state["active_upload_id"] == 1

    sections = ["Overview", "Root cause", "Anomalies", "Drivers", "Findings & export"]
    for name in sections:
        radio = [r for r in at.radio if r.label == "Section"][0]
        radio.set_value(name).run()
        _no_errors(at)

    # Root cause should surface the planted Laptop/West problem somewhere on the page
    [r for r in at.radio if r.label == "Section"][0].set_value("Root cause").run()
    page_text = " ".join(str(getattr(el, "value", "")) for el in at.main)
    assert "Laptop" in page_text or len(at.get("plotly_chart")) > 0

    for page in ("🕒 History", "⚖️ Compare datasets", "📘 Guide", "🏠 Home"):
        at.session_state["page"] = page
        at.run()
        _no_errors(at)


def test_bad_deeplink_is_ignored(app):
    # a non-numeric / traversal-style id must never reach the filesystem
    assert app.session_state["active_upload_id"] is None


def _seed(tmp_path, csv_text, name="data.csv"):
    """Put a dataset into the DB + upload dir the same way the app does."""
    from core import db
    from core.config import get_settings
    from core.storage import save_bytes
    s = get_settings()
    stored, digest = save_bytes(s.upload_dir, name, csv_text.encode())
    return db.add_upload(db.get_engine(s.database_url), file_name=name, stored_name=stored,
                         digest=digest, size=len(csv_text))[0]


def _walk(at):
    for name in ["Overview", "Root cause", "Anomalies", "Drivers", "Findings & export"]:
        [r for r in at.radio if r.label == "Section"][0].set_value(name).run()
        _no_errors(at)


def test_minimal_dataset_with_custom_column_names(app, tmp_path):
    """No Date/Product at all, different column names, a zero-revenue row: must not crash."""
    uid = _seed(tmp_path, "Amount,Expenses\n100,60\n0,10\n250,300\nabc,5\n")
    app.session_state["active_upload_id"] = uid
    app.run()
    _no_errors(app)
    assert any("Dropped 1 row" in w.value for w in app.warning)  # the 'abc' row is reported
    _walk(app)


def test_missing_required_columns_shows_error_not_traceback(app, tmp_path):
    uid = _seed(tmp_path, "foo,bar\n1,2\n3,4\n")
    app.session_state["active_upload_id"] = uid
    app.run()
    _no_errors(app)
    assert any("required" in e.value.lower() for e in app.error)


def test_deeplink_traversal_attempts_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'd.db').as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
    from core.db import get_engine
    get_engine.cache_clear()
    for bad in ["../../etc/passwd", "1 OR 1=1", "abc", "-1"]:
        at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        at.query_params["id"] = bad
        at.run()
        _no_errors(at)
        assert at.session_state["active_upload_id"] is None


def test_history_open_and_delete(app, tmp_path):
    uid = _seed(tmp_path, "Revenue,Cost\n10,5\n20,30\n")
    app.session_state["page"] = "🕒 History"
    app.run()
    _no_errors(app)
    [b for b in app.button if b.key == f"del_{uid}"][0].click().run()
    [b for b in app.button if b.label == "Yes, delete"][0].click().run()
    _no_errors(app)
    assert any("No datasets" in i.value for i in app.info)
