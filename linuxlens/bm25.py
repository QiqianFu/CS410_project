"""Okapi BM25 over a precomputed sparse document-term weight matrix.

Each matrix cell stores the full BM25 term contribution for (document, term), so scoring
a query is a column sum over its distinct terms.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from .config import BM25Config
from .preprocess import Tokenizer


class TermCounts:
    """Raw term frequencies for a corpus; reweighting for new k1/b needs no re-tokenizing."""

    def __init__(self, tf: sparse.csr_matrix, vocab: dict[str, int]):
        self.tf = tf
        self.vocab = vocab

    @classmethod
    def from_texts(cls, texts: list[str], tokenize: Tokenizer,
                   titles: list[str] | None = None, title_weight: int = 1) -> "TermCounts":
        """Count terms per document. `title_weight` > 1 adds the title terms that many extra-1 times."""
        counts = []
        for i, text in enumerate(texts):
            c = Counter(tokenize(text))
            if titles is not None and title_weight > 1:
                for term in tokenize(titles[i]):
                    c[term] += title_weight - 1
            counts.append(c)
        df: Counter = Counter()
        for c in counts:
            df.update(c.keys())
        vocab = {term: j for j, term in enumerate(sorted(df))}
        indptr, indices, data = [0], [], []
        for c in counts:
            indices.extend(vocab[t] for t in c)
            data.extend(c.values())
            indptr.append(len(indices))
        tf = sparse.csr_matrix(
            (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int64), indptr),
            shape=(len(texts), len(vocab)),
        )
        return cls(tf, vocab)

    def weights(self, k1: float, b: float) -> sparse.csc_matrix:
        tf = self.tf
        n = tf.shape[0]
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        avg = lengths.mean() if n else 1.0
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        row_norm = k1 * (1 - b + b * lengths / (avg or 1.0))
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        freq = tf.data.astype(np.float64)
        vals = idf[tf.indices] * freq * (k1 + 1) / (freq + row_norm[rows])
        out = sparse.csr_matrix((vals.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)
        return out.tocsc()


class BM25Index:
    def __init__(self, cfg: BM25Config, vocab: dict[str, int], matrix: sparse.csc_matrix):
        self.cfg = cfg
        self.vocab = vocab
        self.matrix = matrix
        self.tokenize = Tokenizer(cfg.stopwords, cfg.stem, cfg.split_compounds)

    @property
    def n_docs(self) -> int:
        return self.matrix.shape[0]

    @classmethod
    def build(cls, texts: list[str], cfg: BM25Config | None = None,
              titles: list[str] | None = None) -> "BM25Index":
        cfg = cfg or BM25Config()
        tokenize = Tokenizer(cfg.stopwords, cfg.stem, cfg.split_compounds)
        counts = TermCounts.from_texts(texts, tokenize, titles, cfg.title_weight)
        return cls.from_counts(counts, cfg)

    @classmethod
    def from_counts(cls, counts: TermCounts, cfg: BM25Config) -> "BM25Index":
        return cls(cfg, counts.vocab, counts.weights(cfg.k1, cfg.b))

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
