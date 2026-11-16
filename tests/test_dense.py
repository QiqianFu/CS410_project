"""Encoder selection and the Ollama backend, tested against a fake HTTP server (no Ollama needed)."""
import io
import json
import urllib.error

import numpy as np
import pytest

from linuxlens import cli, dense
from linuxlens.config import DenseConfig
from linuxlens.dense import OllamaEncoder, SentenceEncoder, default_revision, fingerprint, make_encoder
from linuxlens.engine import SearchEngine

DIGEST = "abc123"


class FakeOllama:
    """Stands in for the HTTP call: answers /api/tags and /api/embed."""

    def __init__(self, encoder, digest=DIGEST):
        self.encoder, self.digest = encoder, digest
        self.embed_calls, self.fail_after = [], None

    def __call__(self, request, timeout=None):
        if request.full_url.endswith("/api/tags"):
            body = {"models": [{"name": "fake:latest", "digest": self.digest}]}
        else:
            payload = json.loads(request.data)
            assert payload["model"] == "fake" and payload["truncate"] is True
            if self.fail_after is not None and len(self.embed_calls) >= self.fail_after:
                raise urllib.error.URLError("connection dropped")
            self.embed_calls.append(payload["input"])
            # Unnormalized on purpose: the encoder must normalize.
            body = {"embeddings": (self.encoder.encode(payload["input"]) * 3).tolist()}
        return io.BytesIO(json.dumps(body).encode())


@pytest.fixture
def ollama(monkeypatch, encoder):
    fake = FakeOllama(encoder)
    monkeypatch.setattr(dense, "_urlopen", fake)
    return fake


def cfg(**kw):
    return DenseConfig(**{"model": "ollama:fake", "revision": DIGEST, "batch_size": 2, **kw})


def test_make_encoder_picks_backend():
    assert isinstance(make_encoder(DenseConfig()), SentenceEncoder)
    assert isinstance(make_encoder(cfg()), OllamaEncoder)


def test_ollama_encoder_batches_and_normalizes(ollama, tmp_path):
    texts = ["mount usb", "kill process", "edit fstab", "bash loop", "old question"]
    vectors = OllamaEncoder(cfg(), cache_dir=tmp_path).encode(texts)
    assert vectors.shape == (5, 64) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert [len(batch) for batch in ollama.embed_calls] == [2, 2, 1]


def test_ollama_encoder_resumes_from_checkpoints(ollama, tmp_path):
    texts = ["mount usb", "kill process", "edit fstab", "bash loop", "old question"]
    ollama.fail_after = 2
    with pytest.raises(ConnectionError):
        OllamaEncoder(cfg(), cache_dir=tmp_path).encode(texts)
    ollama.fail_after = None
    vectors = OllamaEncoder(cfg(), cache_dir=tmp_path).encode(texts)
    assert len(ollama.embed_calls) == 3  # two before the failure, only the last batch after it
    assert np.array_equal(vectors, OllamaEncoder(cfg(), cache_dir=tmp_path).encode(texts))
    assert len(ollama.embed_calls) == 3


def test_ollama_single_query_is_not_cached(ollama, tmp_path):
    OllamaEncoder(cfg(), cache_dir=tmp_path).encode(["mount usb"])
    assert not list(tmp_path.iterdir())


def test_ollama_digest_mismatch_is_rejected(ollama, tmp_path):
    with pytest.raises(ValueError, match="digest"):
        OllamaEncoder(cfg(revision="other"), cache_dir=tmp_path).encode(["mount usb"])


def test_ollama_missing_model(ollama):
    with pytest.raises(ValueError, match="ollama pull"):
        OllamaEncoder(DenseConfig(model="ollama:absent")).local_digest()


def test_ollama_unreachable(monkeypatch):
    def refuse(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(dense, "_urlopen", refuse)
    with pytest.raises(ConnectionError, match="Is Ollama running"):
        OllamaEncoder(cfg()).encode(["mount usb"])


def test_default_revision(ollama):
    assert default_revision(DenseConfig.model) == DenseConfig.revision
    assert default_revision("ollama:fake") == DIGEST
    with pytest.raises(ValueError, match="--revision is required"):
        default_revision("BAAI/bge-m3")


def test_cli_defaults_keep_the_minilm_fingerprint(ollama):
    parser = cli.build_parser()
    default = cli._dense_config(parser.parse_args(["build-index"]))
    assert default == DenseConfig()
    assert fingerprint(default, ["a", "b"]) == fingerprint(DenseConfig(), ["a", "b"])
    custom = cli._dense_config(parser.parse_args(
        ["build-index", "--model", "ollama:fake", "--max-tokens", "512", "--batch-size", "32"]))
    assert custom == DenseConfig(model="ollama:fake", revision=DIGEST, max_tokens=512, batch_size=32)


def test_ollama_index_loads_its_own_encoder(ollama, tmp_path, corpus, monkeypatch):
    monkeypatch.setattr(dense.config, "MODEL_CACHE", tmp_path / "models" / "cache")
    index = tmp_path / "index"
    built = SearchEngine.build(index, dense_cfg=cfg(), corpus=corpus, query_texts=[], log=lambda *_: None)
    assert isinstance(built.dense.encoder, OllamaEncoder)
    loaded = SearchEngine.load(index, corpus=corpus)  # no encoder passed: chosen from the saved config
    assert isinstance(loaded.dense.encoder, OllamaEncoder)
    a, b = built.search("mount usb drive", "dense", 3), loaded.search("mount usb drive", "dense", 3)
    assert a.results[0].doc_id == "1"
    assert [r.doc_id for r in a.results] == [r.doc_id for r in b.results]
