"""Compare retrieval modes within one `linuxlens evaluate --output` report.

For each pair of modes, prints each metric and the paired bootstrap difference (second minus
first) with a 95% interval, and optionally writes them to JSON. Companion to
`scripts/compare_runs.py`, which compares one mode across two reports.

Usage: python scripts/compare_modes.py results/holdout_final.json [--output results/holdout_bootstrap.json]
"""
import argparse
import json
from pathlib import Path

from linuxlens.evaluate import METRICS, paired_bootstrap

PAIRS = [("bm25", "dense"), ("dense", "hybrid"), ("bm25", "hybrid")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", help="evaluation report with bm25, dense and hybrid")
    parser.add_argument("--output", help="write the comparisons to this JSON file")
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    rows = report["per_query"]
    print(f"{report['split']} split, {len(rows)} queries\n")
    out = {"report": args.report, "split": report["split"], "n_queries": len(rows),
           "bootstrap_samples": 10000, "seed": 410, "comparisons": {}}
    for a, b in PAIRS:
        name = f"{b} - {a}"
        print(f"{name}\n{'metric':<12}{a:>9}{b:>9}{'diff':>10}   95% interval")
        out["comparisons"][name] = {}
        for metric in METRICS:
            xa = [r[a][metric] for r in rows]
            xb = [r[b][metric] for r in rows]
            diff = paired_bootstrap(xa, xb)
            lo, hi = diff["ci95"]
            out["comparisons"][name][metric] = {a: sum(xa) / len(xa), b: sum(xb) / len(xb), **diff}
            print(f"{metric:<12}{sum(xa) / len(xa):>9.4f}{sum(xb) / len(xb):>9.4f}"
                  f"{diff['mean_diff']:>+10.4f}   [{lo:+.4f}, {hi:+.4f}]")
        print()
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
