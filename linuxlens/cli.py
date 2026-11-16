"""Command-line interface: `linuxlens {download,build-index,search,evaluate,serve}`."""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from . import config


def _cmd_download(args) -> None:
    from . import data

    for entry in data.download_raw(force=args.force):
        print(f"{entry['path']}: {entry['bytes']:,} bytes")
    data.convert_raw()
    print(f"Converted corpus and queries to {config.PROCESSED_DIR}")


def _dense_config(args):
    from .config import DenseConfig
    from .dense import default_revision

    return DenseConfig(model=args.model, revision=args.revision or default_revision(args.model),
                       max_tokens=args.max_tokens, batch_size=args.batch_size)


def _cmd_build(args) -> None:
    from .config import BM25Config, HybridConfig
    from .engine import SearchEngine

    SearchEngine.build(
        Path(args.index_dir),
        bm25_cfg=BM25Config(k1=args.k1, b=args.b, stopwords=args.stopwords, stem=args.stem,
                            split_compounds=args.split_compounds, title_weight=args.title_weight),
        dense_cfg=_dense_config(args),
        hybrid_cfg=HybridConfig(rrf_k=args.rrf_k, depth=args.depth, bm25_weight=args.bm25_weight,
                                dense_weight=args.dense_weight, method=args.fusion),
    )
    print(f"Index written to {args.index_dir}")


def _cmd_search(args) -> None:
    from .engine import SearchEngine

    engine = SearchEngine.load(Path(args.index_dir))
    engine.warmup()
    modes = config.MODES if args.mode == "all" else (args.mode,)
    responses = [engine.search(args.query, mode, args.k) for mode in modes]
    if args.json:
        print(json.dumps([r.to_dict() for r in responses], indent=2, ensure_ascii=False))
        return
    for resp in responses:
        print(f"\n== {resp.mode} ({resp.latency_ms:.1f} ms) ==")
        for r in resp.results:
            print(f"{r.rank:>2}. [{r.score:.4f}] {r.title}  ({r.url})")
            if args.snippets and r.snippet:
                print(textwrap.indent(textwrap.fill(r.snippet, 96), "      "))


def _cmd_evaluate(args) -> None:
    from .engine import SearchEngine
    from .evaluate import METRICS, evaluate

    engine = SearchEngine.load(Path(args.index_dir))
    modes = config.MODES if args.mode == "all" else (args.mode,)
    report = evaluate(engine, args.split, modes, allow_holdout=args.allow_holdout)
    header = f"{'mode':<8}" + "".join(f"{m:>12}" for m in METRICS) + f"{'p50 ms':>10}{'p95 ms':>10}"
    print(f"\n{report['split']} split, {report['n_queries']} queries\n{header}")
    for mode, m in report["metrics"].items():
        print(f"{mode:<8}" + "".join(f"{m[k]:>12.4f}" for k in METRICS)
              + f"{m['p50_ms']:>10.1f}{m['p95_ms']:>10.1f}")
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Full report written to {out}")


def _cmd_serve(args) -> None:
    import uvicorn

    from .engine import SearchEngine
    from .service import create_app

    engine = SearchEngine.load(Path(args.index_dir))  # fail fast with a clear error if no index
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    from .config import BM25Config, DenseConfig, HybridConfig

    parser = argparse.ArgumentParser(prog="linuxlens", description=__doc__)
    parser.add_argument("--index-dir", default=str(config.INDEX_DIR), help="index directory (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download the pinned BEIR Unix data and convert it to JSONL")
    p.add_argument("--force", action="store_true", help="re-download files that already exist")
    p.set_defaults(func=_cmd_download)

    bm, de, hy = BM25Config(), DenseConfig(), HybridConfig()
    p = sub.add_parser("build-index", help="build the BM25 and dense indexes")
    p.add_argument("--k1", type=float, default=bm.k1)
    p.add_argument("--b", type=float, default=bm.b)
    p.add_argument("--stopwords", action=argparse.BooleanOptionalAction, default=bm.stopwords)
    p.add_argument("--stem", action=argparse.BooleanOptionalAction, default=bm.stem)
    p.add_argument("--split-compounds", action=argparse.BooleanOptionalAction, default=bm.split_compounds)
    p.add_argument("--title-weight", type=int, default=bm.title_weight)
    p.add_argument("--model", default=de.model,
                   help="Sentence Transformers model, or ollama:<name> for a local Ollama model")
    p.add_argument("--revision", default=None,
                   help="Hugging Face commit or Ollama digest to pin (default: the recorded MiniLM "
                        "commit, or the local digest for ollama: models)")
    p.add_argument("--max-tokens", type=int, default=de.max_tokens)
    p.add_argument("--batch-size", type=int, default=de.batch_size, help="texts per encoding batch")
    p.add_argument("--rrf-k", type=int, default=hy.rrf_k)
    p.add_argument("--depth", type=int, default=hy.depth)
    p.add_argument("--bm25-weight", type=float, default=hy.bm25_weight)
    p.add_argument("--dense-weight", type=float, default=hy.dense_weight)
    p.add_argument("--fusion", choices=config.FUSION_METHODS, default=hy.method,
                   help="hybrid fusion method (default: %(default)s)")
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("search", help="run one query")
    p.add_argument("query")
    p.add_argument("--mode", choices=[*config.MODES, "all"], default="hybrid")
    p.add_argument("-k", type=int, default=10, help="number of results")
    p.add_argument("--snippets", action="store_true", help="print a body excerpt under each result")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON")
    p.set_defaults(func=_cmd_search)

    p = sub.add_parser("evaluate", help="score a query split against its relevance judgments")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--mode", choices=[*config.MODES, "all"], default="all")
    p.add_argument("--allow-holdout", action="store_true",
                   help="required for --split holdout; use only after settings are frozen")
    p.add_argument("--output", help="write metrics, per-query scores and rankings to this JSON file")
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("serve", help="run the HTTP search service (GET /search, GET /health)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, PermissionError, ValueError, ConnectionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
