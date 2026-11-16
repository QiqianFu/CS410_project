"""CLI checks that need no data, index or model."""
import json

from linuxlens import cli, evaluate
from linuxlens.config import HybridConfig
from linuxlens.engine import SearchEngine


def test_build_index_accepts_fusion_method():
    parser = cli.build_parser()
    assert parser.parse_args(["build-index"]).fusion == HybridConfig().method
    assert parser.parse_args(["build-index", "--fusion", "zscore"]).fusion == "zscore"


def test_evaluate_report_is_written_as_utf8(tmp_path, monkeypatch):
    # Windows defaults to a legacy code page; the report must be UTF-8 on every platform.
    report = {"split": "dev", "n_queries": 1, "metrics": {},
              "per_query": [{"query_id": "q1", "query": "prompt shows \u279c instead of $"}]}
    monkeypatch.setattr(SearchEngine, "load", classmethod(lambda cls, *a, **kw: object()))
    monkeypatch.setattr(evaluate, "evaluate", lambda *a, **kw: report)
    out = tmp_path / "report.json"
    assert cli.main(["evaluate", "--output", str(out)]) == 0
    assert json.loads(out.read_bytes().decode("utf-8")) == report
