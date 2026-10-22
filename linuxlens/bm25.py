"""Okapi BM25 over a precomputed sparse document-term weight matrix.

Each matrix cell stores the full BM25 term contribution for (document, term), so scoring
a query is a column sum over its distinct terms.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .config import BM25Config
from .preprocess import Tokenizer


class BM25Index:
    def __init__(self, cfg: BM25Config, vocab: dict[str, int], matrix: sparse.csc_matrix):
        self.cfg = cfg
        self.vocab = vocab
        self.matrix = matrix
        self.tokenize = Tokenizer(stopwords=cfg.stopwords, stem=cfg.stem)

    @property
    def n_docs(self) -> int:
        return self.matrix.shape[0]

    @classmethod
    def build(cls, texts: list[str], cfg: BM25Config | None = None) -> "BM25Index":
        cfg = cfg or BM25Config()
        tokenize = Tokenizer(stopwords=cfg.stopwords, stem=cfg.stem)
        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        avg_len = float(lengths.mean()) if len(lengths) else 0.0
        df: Counter = Counter()
        for c in counts:
            df.update(c.keys())
        vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(texts)
        idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}

        rows, cols, vals = [], [], []
        for i, c in enumerate(counts):
            norm = cfg.k1 * (1 - cfg.b + cfg.b * lengths[i] / avg_len) if avg_len else cfg.k1
            for term, tf in c.items():
                rows.append(i)
                cols.append(vocab[term])
                vals.append(idf[term] * tf * (cfg.k1 + 1) / (tf + norm))
        matrix = sparse.csc_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n, len(vocab))
        )
        return cls(cfg, vocab, matrix)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for the query (distinct query terms, each counted once)."""
        cols = [self.vocab[t] for t in sorted(set(self.tokenize(query))) if t in self.vocab]
        if not cols:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.matrix[:, cols].sum(axis=1)).ravel()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25_matrix.npz", self.matrix)
        (directory / "bm25_vocab.json").write_text(json.dumps(self.vocab))
        (directory / "bm25_config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2))

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        cfg = BM25Config(**json.loads((directory / "bm25_config.json").read_text()))
        vocab = json.loads((directory / "bm25_vocab.json").read_text())
        matrix = sparse.load_npz(directory / "bm25_matrix.npz").tocsc()
        return cls(cfg, vocab, matrix)
