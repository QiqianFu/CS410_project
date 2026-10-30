"""Download, convert and load the CQADupStack Unix corpus, queries, qrels and project splits."""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

from . import config

RAW_FILES = [
    ("BeIR/cqadupstack", config.CORPUS_REVISION, "unix/corpus/corpus-00000-of-00001.parquet", "corpus.parquet"),
    ("BeIR/cqadupstack", config.CORPUS_REVISION, "unix/queries/queries-00000-of-00001.parquet", "queries.parquet"),
    ("BeIR/cqadupstack-qrels", config.QRELS_REVISION, "unix/test.tsv", "test.tsv"),
    ("BeIR/cqadupstack", config.CORPUS_REVISION, "README.md", "dataset_card.md"),
    ("BeIR/cqadupstack-qrels", config.QRELS_REVISION, "README.md", "qrels_card.md"),
]


def download_raw(force: bool = False) -> list[dict]:
    """Fetch the pinned raw files from Hugging Face and write data/manifest.json."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for repo, rev, name, out in RAW_FILES:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
        path = config.RAW_DIR / out
        if force or not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(path)
        manifest.append({
            "path": str(path.relative_to(config.ROOT)),
            "url": url,
            "revision": rev,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    (config.DATA_DIR / "manifest.json").write_text(json.dumps({
        "downloaded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "files": manifest,
    }, indent=2))
    return manifest


def convert_raw() -> None:
    """Convert the raw Parquet files to the JSONL files the rest of the package reads."""
    import pyarrow.parquet as pq

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("corpus", "queries"):
        rows = pq.read_table(config.RAW_DIR / f"{name}.parquet").to_pylist()
        with open(config.PROCESSED_DIR / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `linuxlens download` first.")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_corpus() -> list[dict]:
    """Return documents as dicts with `_id`, `title` and `text`, in a fixed order."""
    return _read_jsonl(config.PROCESSED_DIR / "corpus.jsonl")


def load_queries() -> dict[str, str]:
    """Return query id -> query text. BEIR stores the question title in `text`."""
    return {row["_id"]: row["text"] for row in _read_jsonl(config.PROCESSED_DIR / "queries.jsonl")}


def load_split_ids(split: str) -> list[str]:
    _check_split(split)
    return json.loads((config.SPLITS_DIR / f"{split}_ids.json").read_text())


def load_qrels(split: str) -> dict[str, set[str]]:
    """Return query id -> set of relevant document ids for a project split."""
    _check_split(split)
    qrels: dict[str, set[str]] = defaultdict(set)
    with open(config.SPLITS_DIR / f"{split}_qrels.tsv", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels[row["query-id"]].add(row["corpus-id"])
    return dict(qrels)


def _check_split(split: str) -> None:
    if split not in ("dev", "holdout"):
        raise ValueError(f"unknown split {split!r}; expected 'dev' or 'holdout'")
