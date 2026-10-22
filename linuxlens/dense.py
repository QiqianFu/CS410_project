"""Dense retrieval with a pinned Sentence Transformers encoder and exact inner-product search."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config
from .config import DenseConfig


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 vectors, one row per text."""


class SentenceEncoder:
    """Lazy wrapper so importing LinuxLens does not load torch."""

    def __init__(self, cfg: DenseConfig, device: str | None = None):
        self.cfg = cfg
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            os.environ.setdefault("HF_HOME", str(config.MODEL_CACHE))
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            from sentence_transformers import SentenceTransformer

            device = self.device or _default_device(torch)
            self._model = SentenceTransformer(
                self.cfg.model, revision=self.cfg.revision, device=device, trust_remote_code=False
            )
            self._model.max_seq_length = self.cfg.max_tokens
        return self._model

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        ).astype(np.float32)


def _default_device(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fingerprint(cfg: DenseConfig, texts: list[str]) -> str:
    """Identifies an embedding matrix; any change to model or indexed text invalidates it."""
    h = hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True).encode())
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()


class DenseIndex:
    def __init__(self, cfg: DenseConfig, embeddings: np.ndarray, encoder: Encoder | None = None):
        self.cfg = cfg
        self.embeddings = embeddings
        self.encoder = encoder or SentenceEncoder(cfg)

    @classmethod
    def build(cls, texts: list[str], cfg: DenseConfig | None = None,
              encoder: Encoder | None = None) -> tuple["DenseIndex", float]:
        """Encode the corpus. Returns the index and encoding time in seconds."""
        cfg = cfg or DenseConfig()
        encoder = encoder or SentenceEncoder(cfg)
        start = time.perf_counter()
        if isinstance(encoder, SentenceEncoder):
            emb = encoder.encode(texts, show_progress=True)
        else:
            emb = encoder.encode(texts)
        return cls(cfg, emb, encoder), time.perf_counter() - start

    def scores(self, query: str) -> np.ndarray:
        vec = self.encoder.encode([query])[0]
        return self.embeddings @ vec

    def save(self, directory: Path, key: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "dense_embeddings.npy", self.embeddings)
        (directory / "dense_config.json").write_text(json.dumps(
            {**self.cfg.to_dict(), "fingerprint": key, "shape": list(self.embeddings.shape)}, indent=2
        ))

    @staticmethod
    def stored_fingerprint(directory: Path) -> str | None:
        path = directory / "dense_config.json"
        if not path.exists():
            return None
        return json.loads(path.read_text()).get("fingerprint")

    @classmethod
    def load(cls, directory: Path, encoder: Encoder | None = None) -> "DenseIndex":
        meta = json.loads((directory / "dense_config.json").read_text())
        meta.pop("fingerprint", None)
        meta.pop("shape", None)
        cfg = DenseConfig(**meta)
        emb = np.load(directory / "dense_embeddings.npy")
        return cls(cfg, emb, encoder)
