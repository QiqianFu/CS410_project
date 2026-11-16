"""Compare two `linuxlens evaluate --output` reports on the same queries.

Prints each metric for both runs and the paired bootstrap difference (B minus A) with a 95%
interval. Use it to compare encoders, for example MiniLM and BGE-M3 on dev.

Usage: python scripts/compare_runs.py results/dev_fusion_tuned.json results/dev_bge_m3_st.json [--mode dense]
"""
import argparse
import json
from pathlib import Path

from linuxlens.evaluate import METRICS, paired_bootstrap


def load(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return report, {row["query_id"]: row for row in report["per_query"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", help="baseline report (A)")
    parser.add_argument("b", help="report to compare (B)")
    parser.add_argument("--mode", default="dense", help="retrieval mode to compare (default: dense)")
    args = parser.parse_args()

    (report_a, rows_a), (report_b, rows_b) = load(args.a), load(args.b)
    if report_a["split"] != report_b["split"] or set(rows_a) != set(rows_b):
        raise SystemExit("The two reports do not cover the same split and queries.")
    qids = sorted(rows_a)
    print(f"{report_a['split']} split, {len(qids)} queries, mode {args.mode}\nA = {args.a}\nB = {args.b}\n")
    print(f"{'metric':<12}{'A':>9}{'B':>9}{'B - A':>10}   95% interval")
    for metric in METRICS:
        a = [rows_a[q][args.mode][metric] for q in qids]
        b = [rows_b[q][args.mode][metric] for q in qids]
        diff = paired_bootstrap(a, b)
        lo, hi = diff["ci95"]
        print(f"{metric:<12}{sum(a) / len(a):>9.4f}{sum(b) / len(b):>9.4f}{diff['mean_diff']:>+10.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]")
    for name, report in (("A", report_a), ("B", report_b)):
        m = report["metrics"][args.mode]
        print(f"{name} latency: p50 {m['p50_ms']:.1f} ms, p95 {m['p95_ms']:.1f} ms")


if __name__ == "__main__":
    main()
