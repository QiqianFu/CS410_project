"""Build, load and query a complete LinuxLens index (BM25 + dense + hybrid)."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import config, data
from .bm25 import BM25Index
from .config import BM25Config, DenseConfig, HybridConfig
from .dense import DenseIndex, Encoder, fingerprint
from .preprocess import display_body, normalize_title, search_text, snippet
from .ranking import reciprocal_rank_fusion, fuse, top_k


@dataclass
class SearchResult:
    rank: int
    doc_id: str
    title: str
    snippet: str
    score: float
    url: str


@dataclass
class SearchResponse:
    query: str
    mode: str
    results: list[SearchResult]
    latency_ms: float
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class SearchEngine:
    def __init__(self, doc_ids: np.ndarray, titles: list[str], bodies: list[str],
                 bm25: BM25Index, dense: DenseIndex, hybrid: HybridConfig | None = None,
                 query_texts: list[str] | None = None):
        self.doc_ids = doc_ids
        self.titles = titles
        self.bodies = bodies
        # Question titles a duplicate notice may quote; used only to clean displayed excerpts.
        self._known_titles = {normalize_title(t) for t in [*titles, *(query_texts or [])]}
        self.bm25 = bm25
        self.dense = dense
        self.hybrid = hybrid or HybridConfig()

    # ----- construction -------------------------------------------------
    @classmethod
    def build(cls, directory: Path = config.INDEX_DIR, bm25_cfg: BM25Config | None = None,
              dense_cfg: DenseConfig | None = None, hybrid_cfg: HybridConfig | None = None,
              encoder: Encoder | None = None, corpus: list[dict] | None = None,
              query_texts: list[str] | None = None, log=print) -> "SearchEngine":
        """Index the corpus and save everything under `directory`.

        Duplicate notices are stripped by matching the titles they quote against every
        known question title (corpus titles plus query texts). Dense embeddings are reused
        when the stored fingerprint matches the model configuration and indexed text;
        otherwise they are re-encoded.
        """
        if corpus is None:
            corpus = data.load_corpus()
            query_texts = list(data.load_queries().values()) if query_texts is None else query_texts
        known_titles = {normalize_title(d["title"]) for d in corpus}
        known_titles |= {normalize_title(t) for t in query_texts or []}
        bm25_cfg = bm25_cfg or BM25Config()
        dense_cfg = dense_cfg or DenseConfig()
        hybrid_cfg = hybrid_cfg or HybridConfig()
        texts, statuses = zip(*(search_text(d, known_titles) for d in corpus)) if corpus else ((), ())
        texts = list(texts)
        directory.mkdir(parents=True, exist_ok=True)
        stats: dict = {"n_documents": len(corpus), "duplicate_notices": dict(Counter(statuses))}

        start = time.perf_counter()
        bm25 = BM25Index.build(texts, bm25_cfg, titles=[d["title"] for d in corpus])
        stats["bm25_seconds"] = time.perf_counter() - start
        stats["bm25_vocab"] = len(bm25.vocab)
        bm25.save(directory)
        log(f"BM25 index: {len(bm25.vocab):,} terms in {stats['bm25_seconds']:.1f}s")

        key = fingerprint(dense_cfg, texts)
        if DenseIndex.stored_fingerprint(directory) == key:
            dense = DenseIndex.load(directory, encoder)
            stats["dense_seconds"] = 0.0
            log("Dense embeddings up to date; reusing stored vectors")
        else:
            log(f"Encoding {len(texts):,} documents with {dense_cfg.model}")
            dense, seconds = DenseIndex.build(texts, dense_cfg, encoder)
            dense.save(directory, key)
            stats["dense_seconds"] = seconds
            log(f"Dense index: {dense.embeddings.shape} in {seconds:.1f}s")

        ids = [d["_id"] for d in corpus]
        (directory / "doc_ids.json").write_text(json.dumps(ids))
        (directory / "hybrid_config.json").write_text(json.dumps(hybrid_cfg.to_dict(), indent=2))
        (directory / "build_stats.json").write_text(json.dumps(stats, indent=2))
        return cls(np.array(ids), [d["title"] for d in corpus], [d["text"] for d in corpus],
                   bm25, dense, hybrid_cfg, query_texts)

    @classmethod
    def load(cls, directory: Path = config.INDEX_DIR, encoder: Encoder | None = None,
             corpus: list[dict] | None = None) -> "SearchEngine":
        if not (directory / "doc_ids.json").exists():
            raise FileNotFoundError(f"No index in {directory}; run `linuxlens build-index` first.")
        query_texts = None
        if corpus is None:
            corpus = data.load_corpus()
            query_texts = list(data.load_queries().values())
        ids = json.loads((directory / "doc_ids.json").read_text())
        if ids != [d["_id"] for d in corpus]:
            raise ValueError("Index document order does not match the corpus; rebuild the index.")
        hybrid = HybridConfig(**json.loads((directory / "hybrid_config.json").read_text()))
        return cls(np.array(ids), [d["title"] for d in corpus], [d["text"] for d in corpus],
                   BM25Index.load(directory), DenseIndex.load(directory, encoder), hybrid, query_texts)

    # ----- querying -----------------------------------------------------
    def warmup(self) -> None:
        """Load the encoder and run one query so the first real search is not slow."""
        self.rank("warm up", "hybrid", 1)

    def rank(self, query: str, mode: str, k: int = 10) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Return (doc indices, scores, per-stage timings in ms) for the top k results."""
        timings: dict[str, float] = {}
        if mode == "bm25":
            return (*self._branch(self.bm25.scores, query, k, "bm25", timings), timings)
        if mode == "dense":
            return (*self._branch(self.dense.scores, query, k, "dense", timings), timings)
        if mode == "hybrid":
            # Branch timings cover scoring; "fusion" covers candidate selection and fusion.
            sparse = self._timed(self.bm25.scores, query, "bm25", timings)
            dense = self._timed(self.dense.scores, query, "dense", timings)
            start = time.perf_counter()
            order, scores = fuse(sparse, dense, self.doc_ids, self.hybrid)
            timings["fusion"] = (time.perf_counter() - start) * 1000
            return order[:k], scores[:k], timings
        raise ValueError(f"unknown mode {mode!r}; expected one of {config.MODES}")

    @staticmethod
    def _timed(scorer, query, name, timings):
        start = time.perf_counter()
        scores = scorer(query)
        timings[name] = (time.perf_counter() - start) * 1000
        return scores

    def _branch(self, scorer, query, k, name, timings):
        start = time.perf_counter()
        scores = scorer(query)
        order = top_k(scores, self.doc_ids, k)
        timings[name] = (time.perf_counter() - start) * 1000
        return order, scores[order]

    def search(self, query: str, mode: str = "hybrid", k: int = 10) -> SearchResponse:
        start = time.perf_counter()
        order, scores, timings = self.rank(query, mode, k)
        latency = (time.perf_counter() - start) * 1000
        results = [
            SearchResult(
                rank=r,
                doc_id=str(self.doc_ids[i]),
                title=self.titles[i],
                snippet=snippet(display_body(self.bodies[i], self._known_titles)),
                score=float(s),
                url=config.SOURCE_URL.format(doc_id=self.doc_ids[i]),
            )
            for r, (i, s) in enumerate(zip(order, scores), start=1)
        ]
        return SearchResponse(query, mode, results, latency, timings)
