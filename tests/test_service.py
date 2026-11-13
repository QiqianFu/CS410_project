"""Tests for the FastAPI search service using a synthetic index (no data or model download)."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from linuxlens.engine import SearchEngine  # noqa: E402
from linuxlens.service import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path, corpus, encoder):
    engine = SearchEngine.build(tmp_path, corpus=corpus, query_texts=[], encoder=encoder,
                                log=lambda *_: None)
    with TestClient(create_app(engine)) as c:  # `with` runs startup (warmup)
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["documents"] == 5
    assert body["modes"] == ["bm25", "dense", "hybrid"]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_each_mode(client, mode):
    r = client.get("/search", params={"q": "mount a USB drive", "mode": mode, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == mode and body["query"] == "mount a USB drive"
    assert 1 <= len(body["results"]) <= 3
    first = body["results"][0]
    assert set(first) == {"rank", "doc_id", "title", "snippet", "score", "url"}
    assert first["rank"] == 1
    assert body["latency_ms"] >= 0


def test_default_mode_is_hybrid(client):
    assert client.get("/search", params={"q": "kill process"}).json()["mode"] == "hybrid"


def test_bm25_finds_expected_doc(client):
    top = client.get("/search", params={"q": "fstab", "mode": "bm25", "k": 1}).json()["results"][0]
    assert top["doc_id"] == "2"


@pytest.mark.parametrize("params", [
    {"q": "x", "mode": "nope"},
    {"q": "x", "k": 0},
    {"q": "x", "k": 101},
    {"q": "   "},
    {},
])
def test_bad_requests_are_422(client, params):
    assert client.get("/search", params=params).status_code == 422
