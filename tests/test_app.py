"""UI smoke tests for app/streamlit_app.py using a synthetic index (no data or model download)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from linuxlens import data  # noqa: E402
from linuxlens.engine import SearchEngine  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
DEV_QUERY = "How to mount a USB drive"


@pytest.fixture
def app(monkeypatch, tmp_path, corpus, encoder):
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    engine = SearchEngine.build(tmp_path, corpus=corpus, query_texts=[], encoder=encoder,
                                log=lambda *_: None)
    monkeypatch.setattr(SearchEngine, "load", classmethod(lambda cls, *a, **kw: engine))
    monkeypatch.setattr(data, "load_queries", lambda: {"q1": DEV_QUERY})
    monkeypatch.setattr(data, "load_qrels", lambda split: {"q1": {"1"}} if split == "dev" else {})
    monkeypatch.delenv("LINUXLENS_API_URL", raising=False)
    return AppTest.from_file(APP, default_timeout=30)


def test_empty_query_shows_prompt(app):
    at = app.run()
    assert not at.exception
    assert any("Enter a question" in i.value for i in at.info)


def test_compare_mode_shows_three_columns(app):
    at = app.run()
    at.text_input[0].set_value("kill a hung process").run()
    assert not at.exception
    assert [s.value for s in at.subheader] == ["bm25", "dense", "hybrid"]
    assert not at.success  # not a dev query: no relevance markers


def test_single_mode(app):
    at = app.run()
    at.radio[0].set_value("bm25")
    at.text_input[0].set_value("kill a hung process").run()
    assert [s.value for s in at.subheader] == ["bm25"]


def test_dev_query_marks_judged_relevant(app):
    at = app.run()
    at.text_input[0].set_value(DEV_QUERY).run()
    assert at.success and "development query" in at.success[0].value
    assert any("\u2705" in m.value for m in at.markdown)


def test_missing_index_shows_error(app, monkeypatch):
    def boom(cls, *a, **kw):
        raise FileNotFoundError("no index")

    monkeypatch.setattr(SearchEngine, "load", classmethod(boom))
    at = app.run()
    at.text_input[0].set_value("anything").run()
    assert at.error and "No index found" in at.error[0].value
