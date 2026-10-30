import math

import numpy as np
import pytest

from linuxlens.bm25 import BM25Index
from linuxlens.config import FUSION_METHODS, BM25Config, HybridConfig
from linuxlens.evaluate import paired_bootstrap, query_metrics
from linuxlens.ranking import fuse, linear_fusion, normalize, reciprocal_rank_fusion, top_k


def test_top_k_breaks_ties_by_doc_id():
    scores = np.array([1.0, 2.0, 2.0, 0.5])
    ids = np.array(["d", "c", "b", "a"])
    assert list(top_k(scores, ids, 2)) == [2, 1]
    # A tie straddling the cutoff must still resolve by id.
    assert list(top_k(np.array([1.0, 1.0, 1.0]), np.array(["c", "a", "b"]), 1)) == [1]


def test_rrf_scores_and_order():
    ids = np.array(["a", "b", "c"])
    order, scores = reciprocal_rank_fusion([np.array([0, 1]), np.array([1, 2])], ids, k=60)
    assert list(order) == [1, 0, 2]
    assert math.isclose(scores[0], 1 / 62 + 1 / 61)


def test_rrf_weights():
    ids = np.array(["a", "b"])
    order, _ = reciprocal_rank_fusion([np.array([0]), np.array([1])], ids, weights=[0.5, 1.0])
    assert list(order) == [1, 0]


def test_bm25_matches_formula():
    texts = ["mount usb", "usb usb drive", "kill process"]
    index = BM25Index.build(texts, BM25Config(k1=1.2, b=0.75))
    n, df, avg = 3, 2, 7 / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / avg))
    assert math.isclose(index.scores("usb")[1], expected, rel_tol=1e-6)
    assert index.scores("nothing here").sum() == 0


def test_bm25_title_weight_boosts_title_matches():
    texts = ["usb\nkill process", "process\nusb device"]
    titles = ["usb", "process"]
    plain = BM25Index.build(texts, BM25Config())
    boosted = BM25Index.build(texts, BM25Config(title_weight=3), titles=titles)
    assert plain.scores("usb")[0] == plain.scores("usb")[1]
    assert boosted.scores("usb")[0] > boosted.scores("usb")[1]


def test_bm25_save_load(tmp_path):
    index = BM25Index.build(["mount usb", "kill process"], BM25Config(stopwords=True))
    index.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    assert loaded.cfg.stopwords
    assert np.allclose(loaded.scores("usb"), index.scores("usb"))


def test_metrics_perfect_and_empty():
    perfect = query_metrics(["a", "b"], {"a", "b"})
    assert perfect["nDCG@10"] == 1.0 and perfect["MRR@10"] == 1.0 and perfect["Recall@10"] == 1.0
    miss = query_metrics(["x", "y"], {"a"})
    assert miss == {"nDCG@10": 0.0, "MRR@10": 0.0, "Recall@10": 0.0, "Recall@100": 0.0}


def test_metrics_second_position():
    m = query_metrics(["x", "a"], {"a"})
    assert math.isclose(m["MRR@10"], 0.5)
    assert math.isclose(m["nDCG@10"], 1 / math.log2(3))


def test_paired_bootstrap_constant_difference():
    out = paired_bootstrap([0.1, 0.2, 0.3], [0.2, 0.3, 0.4], samples=200)
    assert math.isclose(out["mean_diff"], 0.1) and math.isclose(out["ci95"][0], 0.1)


def test_normalize_minmax_zscore_and_constant():
    x = np.array([1.0, 3.0, 5.0])
    assert np.allclose(normalize(x, "minmax"), [0.0, 0.5, 1.0])
    z = normalize(x, "zscore")
    assert math.isclose(z.mean(), 0.0, abs_tol=1e-12) and math.isclose(z.std(), 1.0)
    assert not normalize(np.array([2.0, 2.0]), "minmax").any()
    assert not normalize(np.array([2.0, 2.0]), "zscore").any()


def test_linear_fusion_weights_and_ties():
    ids = np.array(["a", "b", "c"])
    cands = np.array([0, 1, 2])
    sparse, dense = np.array([3.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.8])
    order, _ = linear_fusion(cands, [sparse, dense], ids, weights=[1.0, 1.0])
    assert list(order) == [2, 0, 1]  # c: 0.5 + 0.8; a and b: 1.0 each, tie broken by id
    order, _ = linear_fusion(cands, [sparse, dense], ids, weights=[0.0, 1.0])
    assert list(order) == [1, 2, 0]


def test_fuse_rrf_matches_reciprocal_rank_fusion():
    ids = np.array(["a", "b", "c", "d"])
    sparse, dense = np.array([4.0, 3.0, 0.0, 1.0]), np.array([0.1, 0.9, 0.8, 0.2])
    cfg = HybridConfig(depth=3, rrf_k=10, bm25_weight=0.5)
    expected, _ = reciprocal_rank_fusion([top_k(sparse, ids, 3), top_k(dense, ids, 3)], ids,
                                         k=10, weights=[0.5, 1.0])
    assert list(fuse(sparse, dense, ids, cfg)[0]) == list(expected)


@pytest.mark.parametrize("method", FUSION_METHODS)
def test_fuse_zero_bm25_weight_reproduces_dense(method):
    rng = np.random.default_rng(0)
    ids = np.array([f"{i:03d}" for i in range(50)])
    sparse, dense = rng.random(50), rng.random(50)
    order, _ = fuse(sparse, dense, ids, HybridConfig(method=method, depth=10, bm25_weight=0.0))
    assert list(order[:10]) == list(top_k(dense, ids, 10))


def test_unknown_fusion_method():
    with pytest.raises(ValueError):
        HybridConfig(method="magic")
