import pytest

from linuxlens.config import FUSION_METHODS, HybridConfig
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


def test_duplicate_notice_not_indexed(engine):
    # Doc 4 quotes doc 1's title in a duplicate notice; only "Thanks." should remain indexed.
    doc4 = list(engine.doc_ids).index("4")
    assert engine.bm25.scores("possible duplicate")[doc4] == 0
    assert engine.bm25.scores("mount usb drive")[doc4] == 0
    assert engine.bm25.scores("thanks")[doc4] > 0


@pytest.mark.parametrize("method", FUSION_METHODS)
def test_hybrid_fusion_methods_roundtrip(tmp_path, corpus, encoder, method):
    cfg = HybridConfig(method=method, bm25_weight=0.5)
    built = SearchEngine.build(tmp_path, hybrid_cfg=cfg, encoder=encoder, corpus=corpus, log=lambda *_: None)
    loaded = SearchEngine.load(tmp_path, encoder=encoder, corpus=corpus)
    assert loaded.hybrid == cfg
    a, b = built.search("mount usb drive", "hybrid", 3), loaded.search("mount usb drive", "hybrid", 3)
    assert a.results[0].doc_id == "1"
    assert [r.doc_id for r in a.results] == [r.doc_id for r in b.results]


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


def test_snippet_hides_duplicate_notice(engine):
    resp = engine.search("old question", "bm25", 5)
    doc4 = next(r for r in resp.results if r.doc_id == "4")
    assert doc4.snippet == "Thanks."
