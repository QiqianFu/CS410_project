"""Dense retrieval with a pinned encoder (Sentence Transformers or Ollama) and exact inner-product search."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config
from .config import DenseConfig

OLLAMA_PREFIX = "ollama:"  # DenseConfig.model "ollama:bge-m3" selects the Ollama backend
OLLAMA_URL = "http://127.0.0.1:11434"  # override with LINUXLENS_OLLAMA_URL
# Ollama is a local server: never send these requests through a system or environment proxy.
_urlopen = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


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


class OllamaEncoder:
    """Embeddings from a local Ollama server (`/api/embed`) for models named `ollama:<name>`.

    `DenseConfig.revision` holds the Ollama model digest. It is checked against the local
    model before encoding, so queries are never encoded with a different model than the index.
    `max_tokens` is sent as the context length (longer inputs are truncated) and `batch_size`
    is the number of texts per request.

    Corpus-sized inputs (more than one batch) are checkpointed: each finished batch is saved
    under `cache_dir`, keyed by model, digest, context length and batch text, so an
    interrupted run resumes where it stopped.
    """

    def __init__(self, cfg: DenseConfig, url: str | None = None, cache_dir: Path | None = None,
                 timeout: float = 300.0):
        self.cfg = cfg
        self.name = cfg.model.removeprefix(OLLAMA_PREFIX)
        self.url = (url or os.environ.get("LINUXLENS_OLLAMA_URL") or OLLAMA_URL).rstrip("/")
        self.cache_dir = cache_dir or config.MODEL_CACHE.parent / "ollama_batches"
        self.timeout = timeout
        self._digest_checked = False

    def _call(self, endpoint: str, payload: dict | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.url}/api/{endpoint}",
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with _urlopen(request, timeout=self.timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:  # the server answered, e.g. unknown model
            detail = exc.read().decode("utf-8", "replace")[:200]
            raise ValueError(f"Ollama returned HTTP {exc.code} for /api/{endpoint}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ConnectionError(f"Cannot reach Ollama at {self.url} ({exc}). Is Ollama running?") from exc

    def local_digest(self) -> str:
        """Digest of the locally pulled model, from `/api/tags`."""
        names = {self.name, self.name if ":" in self.name else f"{self.name}:latest"}
        for model in self._call("tags").get("models", []):
            if model.get("name") in names or model.get("model") in names:
                return model["digest"]
        raise ValueError(f"Ollama has no model {self.name!r}; run `ollama pull {self.name}` first.")

    def _check_digest(self) -> None:
        if self._digest_checked:
            return
        local = self.local_digest()
        if local != self.cfg.revision:
            raise ValueError(
                f"Ollama model {self.name!r} has digest {local[:12]}, but the index settings expect "
                f"{str(self.cfg.revision)[:12]}. Pull the matching model or rebuild the index."
            )
        self._digest_checked = True

    def _embed(self, batch: list[str]) -> np.ndarray:
        out = self._call("embed", {
            "model": self.name, "input": batch, "truncate": True,
            "options": {"num_ctx": self.cfg.max_tokens}, "keep_alive": "10m",
        })
        vectors = np.asarray(out.get("embeddings"), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(batch) or not np.isfinite(vectors).all():
            raise ValueError(f"Ollama returned malformed embeddings for a batch of {len(batch)} texts")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not norms.all():
            raise ValueError("Ollama returned a zero vector")
        return vectors / norms

    def _cache_path(self, batch: list[str]) -> Path:
        h = hashlib.sha256(json.dumps([self.name, self.cfg.revision, self.cfg.max_tokens]).encode())
        for text in batch:
            h.update(text.encode("utf-8"))
            h.update(b"\0")
        return self.cache_dir / f"{h.hexdigest()[:32]}.npy"

    def encode(self, texts: list[str]) -> np.ndarray:
        self._check_digest()
        size = self.cfg.batch_size
        checkpoint = len(texts) > size  # corpus encoding; single queries are never cached
        chunks = []
        for n, start in enumerate(range(0, len(texts), size)):
            batch = list(texts[start:start + size])
            path = self._cache_path(batch) if checkpoint else None
            if path is not None and path.exists():
                vectors = np.load(path)
            else:
                vectors = self._embed(batch)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".part.npy")
                    np.save(tmp, vectors)
                    tmp.replace(path)
            chunks.append(vectors)
            if checkpoint and n % 50 == 0:
                print(f"  encoded {min(start + size, len(texts)):,}/{len(texts):,} texts", flush=True)
        return np.concatenate(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)


def make_encoder(cfg: DenseConfig) -> Encoder:
    """Pick the backend from the model name, so a saved index always loads its own encoder."""
    return OllamaEncoder(cfg) if cfg.model.startswith(OLLAMA_PREFIX) else SentenceEncoder(cfg)


def default_revision(model: str) -> str:
    """Revision to pin when none is given: the recorded MiniLM commit, or the local Ollama digest."""
    if model == DenseConfig.model:
        return DenseConfig.revision
    if model.startswith(OLLAMA_PREFIX):
        return OllamaEncoder(DenseConfig(model=model)).local_digest()
    raise ValueError(f"--revision is required for {model}: pass the Hugging Face commit to pin.")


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
        self.encoder = encoder or make_encoder(cfg)

    @classmethod
    def build(cls, texts: list[str], cfg: DenseConfig | None = None,
              encoder: Encoder | None = None) -> tuple["DenseIndex", float]:
        """Encode the corpus. Returns the index and encoding time in seconds."""
        cfg = cfg or DenseConfig()
        encoder = encoder or make_encoder(cfg)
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
