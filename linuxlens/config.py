"""Paths and default settings shared by all LinuxLens modules."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(os.environ.get("LINUXLENS_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
INDEX_DIR = Path(os.environ.get("LINUXLENS_INDEX_DIR", ROOT / "indexes"))
MODEL_CACHE = ROOT / "models" / "cache"

# Pinned public sources (BEIR maintainers' Hugging Face revisions).
CORPUS_REVISION = "e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c"
QRELS_REVISION = "13595a9f221256a9a21e91c8b0fed3563382b6a7"

SOURCE_URL = "https://unix.stackexchange.com/questions/{doc_id}"

MODES = ("bm25", "dense", "hybrid")
FUSION_METHODS = ("rrf", "minmax", "zscore")


@dataclass
class BM25Config:
    """Defaults chosen on dev queries only (results/bm25_tuning.json).

    The October pilot used k1=1.2, b=0.75 with no stemming, splitting or title weighting.
    """
    k1: float = 2.0
    b: float = 1.0
    stopwords: bool = False
    stem: bool = True
    split_compounds: bool = True
    title_weight: int = 3  # title terms counted this many times in total

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DenseConfig:
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    max_tokens: int = 256
    batch_size: int = 128

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HybridConfig:
    """How the hybrid mode combines the BM25 and dense branches.

    `method` is "rrf" (reciprocal rank fusion, uses ranks only) or "minmax" / "zscore"
    (weighted sum of normalized raw scores). The two weights are used by every method;
    only their ratio changes the ranking. `rrf_k` is used by RRF only.

    Defaults chosen on dev queries only (results/fusion_tuning.json). No setting beat dense
    alone reliably; this is the best smoothed cell that still uses BM25. The proposal-stage
    setting was equal-weight RRF with rrf_k=60.
    """
    rrf_k: int = 1
    depth: int = 100  # candidates taken from each branch before fusion
    bm25_weight: float = 0.1
    dense_weight: float = 1.0
    method: str = "rrf"

    def __post_init__(self):
        if self.method not in FUSION_METHODS:
            raise ValueError(f"unknown fusion method {self.method!r}; expected one of {FUSION_METHODS}")

    def to_dict(self) -> dict:
        return asdict(self)
