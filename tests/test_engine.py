import pytest

from linuxlens.engine import SearchEngine


@pytest.fixture
def engine(tmp_path, corpus, encoder):
    return SearchEngine.build(tmp_path, encoder=encoder, corpus=corpus, log=lambda *_: None)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_search_returns_ranked_results(engine, mode):
    resp = engine.search("mount usb drive", mode=mode, k=3)
    assert resp.mode == mode and len(resp.results) == 3
    assert [r.rank for r in resp.results] == [1, 2, 3]
    assert resp.results[0].doc_id == "1"
    assert resp.results[0].url == "https://unix.stackexchange.com/questions/1"
    assert resp.latency_ms >= 0


def test_sanitized_document_not_matched_on_body(engine):
    # Doc 4's body (a duplicate notice) is not indexed, so "possible" matches nothing.
    assert all(engine.bm25.scores("possible") == 0)


def test_unknown_mode(engine):
    with pytest.raises(ValueError):
        engine.search("x", mode="magic")


def test_load_roundtrip_reuses_embeddings(tmp_path, corpus, encoder):
    built = SearchEngine.build(tmp_path, encoder=encoder, corpus=corpus, log=lambda *_: None)
    messages = []
    SearchEngine.build(tmp_path, encoder=encoder, corpus=corpus, log=messages.append)
    assert any("reusing" in m for m in messages)
    loaded = SearchEngine.load(tmp_path, encoder=encoder, corpus=corpus)
    a = built.search("kill process", "hybrid", 5)
    b = loaded.search("kill process", "hybrid", 5)
    assert [r.doc_id for r in a.results] == [r.doc_id for r in b.results]


def test_load_rejects_mismatched_corpus(tmp_path, corpus, encoder):
    SearchEngine.build(tmp_path, encoder=encoder, corpus=corpus, log=lambda *_: None)
    with pytest.raises(ValueError):
        SearchEngine.load(tmp_path, encoder=encoder, corpus=corpus[:-1])


def test_holdout_locked(engine):
    from linuxlens.evaluate import evaluate

    with pytest.raises(PermissionError):
        evaluate(engine, "holdout")
