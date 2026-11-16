"""Failure analysis for one evaluated split: where BM25 and dense retrieval succeed or fail.

Reads a `linuxlens evaluate --output` report and computes the numbers behind
research/Failure_Analysis.md: outcome counts, word overlap between query and relevant post,
post length, command-style queries, title-only posts, fusion against dense, and summaries of the
two judgment files (failure reasons and the top-3 relevance check). Reports for the holdout
split are refused unless --allow-holdout is given.

Usage: python scripts/analyze_failures.py [--report results/dev_fusion_tuned.json]
           [--equal-report results/dev_bm25_tuned.json] [--other-report results/dev_bge_m3_st.json]
           [--output results/failure_analysis_dev.json]
"""
import argparse
import csv
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from linuxlens import config, data
from linuxlens.config import DenseConfig
from linuxlens.preprocess import TITLE_ONLY, Tokenizer, normalize_title, search_text

M = "nDCG@10"
REASONS = {"P": "same problem, different wording", "A": "different question, same answer",
           "G": "general vs. specific question", "V": "vague query title",
           "T": "relevant post indexed as title only"}
# Keyword rule for command-style queries: a command or tool name, or a path, flag, file
# extension or shell operator.
COMMANDS = set("""grep sed awk ssh scp sftp rsync bash zsh ksh sh sudo su chmod chown chroot cron crontab
vim vi emacs nano tar gzip gunzip bzip2 zip unzip apt apt-get aptitude yum dpkg rpm pacman systemd systemctl
tmux iptables curl wget fstab grub ls cp mv rm ps df du dd ln xargs umount ifconfig nohup sshd stdin stdout
stderr printf echo cat tee perl python gcc make cmake git svn diff patch tail head sort uniq wc cut tr ldd
strace gdb lsof netstat nmap ping dig mkdir rmdir chgrp passwd useradd usermod visudo sudoers modprobe lsmod
insmod dmesg mkfs fsck fdisk parted lvm mdadm rsyslog logrotate xorg x11 xterm gnome kde env export alias
source eval exec fork inode symlink regex""".split())
PATH_LIKE = re.compile(r"(^|[\s\"'`(])[~.]?/[\w.\-]+|\\\\|\$\w+"
                       r"|\w+\.(sh|conf|so|py|txt|log|gz|tar|c|h|pl|rc|d|cfg|ini|deb|rpm|iso|img)\b"
                       r"|(^|\s)--?[A-Za-z][\w-]*|[|<>&]{1,2}|\w+\(\)")


def load_report(path, allow_holdout):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report["split"] != "dev" and not allow_holdout:
        raise SystemExit(f"{path} is a {report['split']} report; pass --allow-holdout after the freeze.")
    return report, {row["query_id"]: row for row in report["per_query"]}


def token_lengths(texts, cfg):
    """Length of each text in encoder tokens, including the two special tokens."""
    os.environ.setdefault("HF_HOME", str(config.MODEL_CACHE))
    from tokenizers import Tokenizer as HFTokenizer

    cached = (config.MODEL_CACHE / "hub" / ("models--" + cfg.model.replace("/", "--"))
              / "snapshots" / cfg.revision / "tokenizer.json")
    tok = (HFTokenizer.from_file(str(cached)) if cached.exists()
           else HFTokenizer.from_pretrained(cfg.model, revision=cfg.revision))
    tok.no_truncation()
    tok.no_padding()
    return [len(e.ids) for e in tok.encode_batch(texts)]


def rank_of(run, doc):
    return run.index(doc) + 1 if doc in run else None


def best(ranks):
    ranks = [r for r in ranks if r]
    return min(ranks) if ranks else None


def in_top(rank, k=10):
    return rank is not None and rank <= k


def command_style(text):
    return bool(set(re.findall(r"[a-z0-9_\-]+", text.lower())) & COMMANDS) or bool(PATH_LIKE.search(text))


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", default="results/dev_fusion_tuned.json", help="tuned evaluation report")
    parser.add_argument("--equal-report", default="results/dev_bm25_tuned.json",
                        help="report whose hybrid mode is equal-weight RRF (skipped if missing)")
    parser.add_argument("--other-report", default="results/dev_bge_m3_st.json",
                        help="report of a second encoder, for the length comparison (skipped if missing)")
    parser.add_argument("--labels", default="research/failure_labels_dev.tsv")
    parser.add_argument("--grades", default="research/relevance_check_dev.tsv")
    parser.add_argument("--output", default="results/failure_analysis_dev.json")
    parser.add_argument("--allow-holdout", action="store_true")
    args = parser.parse_args()

    report, rows = load_report(args.report, args.allow_holdout)
    split, runs = report["split"], report["runs"]
    qrels = data.load_qrels(split)
    qids = sorted(rows)
    out = {"split": split, "n_queries": len(qids), "report": args.report}

    # Indexed text of every post, as the engine builds it.
    corpus = data.load_corpus()
    known = ({normalize_title(d["title"]) for d in corpus}
             | {normalize_title(t) for t in data.load_queries().values()})
    texts, status = zip(*(search_text(d, known) for d in corpus))
    pos = {d["_id"]: i for i, d in enumerate(corpus)}
    lengths = token_lengths(list(texts), DenseConfig())
    limit = DenseConfig().max_tokens
    out["corpus_share_over_limit"] = sum(n > limit for n in lengths) / len(lengths)

    other = None
    if args.other_report and Path(args.other_report).exists():
        other = load_report(args.other_report, args.allow_holdout)[0]["runs"]["dense"]

    words = Tokenizer(stopwords=True, stem=True, split_compounds=True)  # content words only
    pairs = []
    for q in qids:
        q_words = set(words(rows[q]["query"]))
        for d in qrels[q]:
            i = pos[d]
            pairs.append({
                "q": q, "overlap": len(q_words & set(words(texts[i]))) / len(q_words) if q_words else 0.0,
                "length": lengths[i], "title_only": status[i] == TITLE_ONLY,
                "bm25": rank_of(runs["bm25"][q], d), "dense": rank_of(runs["dense"][q], d),
                "other": rank_of(other[q], d) if other else None,
            })
    first = {q: {m: best(p[m] for p in pairs if p["q"] == q) for m in ("bm25", "dense")} for q in qids}

    def hits(ps, mode):
        return sum(in_top(p[mode]) for p in ps)

    b10 = {q for q in qids if in_top(first[q]["bm25"])}
    d10 = {q for q in qids if in_top(first[q]["dense"])}
    neither = [q for q in qids if q not in b10 and q not in d10]
    out["outcomes"] = {
        "both": len(b10 & d10), "dense_only": len(d10 - b10), "bm25_only": len(b10 - d10),
        "neither": len(neither),
        "neither_none_in_top_100": sum(first[q]["bm25"] is None and first[q]["dense"] is None
                                       for q in neither),
    }
    out["best_of_two_nDCG@10"] = sum(max(rows[q]["bm25"][M], rows[q]["dense"][M]) for q in qids) / len(qids)
    out["dense_nDCG@10"] = sum(rows[q]["dense"][M] for q in qids) / len(qids)

    out["overlap"] = {}
    for name, lo, hi in (("below 1/3", 0, 0.34), ("1/3 to 2/3", 0.34, 0.67), ("2/3 or more", 0.67, 1.01)):
        ps = [p for p in pairs if lo <= p["overlap"] < hi]
        out["overlap"][name] = {"pairs": len(ps), "bm25_top10": hits(ps, "bm25"), "dense_top10": hits(ps, "dense")}

    long_, short = [p for p in pairs if p["length"] > limit], [p for p in pairs if p["length"] <= limit]
    out["length"] = {"pairs": len(pairs), "over_limit": len(long_), "dense_top10_over_limit": hits(long_, "dense"),
                     "dense_top10_within_limit": hits(short, "dense"), "within_limit": len(short),
                     "other_top10_over_limit": hits(long_, "other") if other else None}
    title_only = [p for p in pairs if p["title_only"]]
    out["title_only"] = {"pairs": len(title_only), "bm25_top10": hits(title_only, "bm25"),
                         "dense_top10": hits(title_only, "dense")}

    out["command_style"] = {}
    for name, group in (("command-style", [q for q in qids if command_style(rows[q]["query"])]),
                        ("other", [q for q in qids if not command_style(rows[q]["query"])])):
        out["command_style"][name] = {
            "queries": len(group),
            "bm25_better": sum(rows[q]["bm25"][M] > rows[q]["dense"][M] for q in group),
            "dense_better": sum(rows[q]["dense"][M] > rows[q]["bm25"][M] for q in group)}

    def fusion_vs_dense(per_query, bm25_runs, relevant):
        up = [q for q in qids if per_query[q]["hybrid"][M] > per_query[q]["dense"][M]]
        down = [q for q in qids if per_query[q]["hybrid"][M] < per_query[q]["dense"][M]]

        def bm25_hit(q):
            return in_top(best(rank_of(bm25_runs[q], d) for d in relevant[q]))
        return {"up": len(up), "down": len(down), "up_with_bm25_top10": sum(bm25_hit(q) for q in up),
                "down_without_bm25_top10": sum(not bm25_hit(q) for q in down)}

    out["tuned_fusion_vs_dense"] = fusion_vs_dense(rows, runs["bm25"], qrels)
    if args.equal_report and Path(args.equal_report).exists():
        equal, equal_rows = load_report(args.equal_report, args.allow_holdout)
        out["equal_rrf_vs_dense"] = fusion_vs_dense(equal_rows, equal["runs"]["bm25"], qrels)

    if Path(args.labels).exists():
        labels = read_tsv(args.labels)
        assert {r["query-id"] for r in labels} == set(neither), "labels must cover the queries with no top-10 hit"
        table = Counter((r["reason"], r["best-rank"]) for r in labels)
        out["reasons"] = {name: {"none in top 100": table[(k, "none-in-top-100")], "rank 11-100": table[(k, "11-100")]}
                          for k, name in REASONS.items()}
        out["reason_agreement"] = sum(r["pass1"] == r["pass2"] for r in labels)

    if Path(args.grades).exists():
        grades = read_tsv(args.grades)
        sample = list(dict.fromkeys(r["query-id"] for r in grades))
        assert sample == random.Random(410).sample(qids, len(sample)), "relevance sample is not the seed-410 sample"
        for r in grades:
            ranked = runs["dense"][r["query-id"]]
            assert ranked[int(r["rank"]) - 1] == r["corpus-id"], "grades do not match the dense run"
            r["both"] = min(int(r["pass1"]), int(r["pass2"]))  # counted only where both passes agree
            r["labeled"] = r["corpus-id"] in qrels[r["query-id"]]

        def column(test):
            by_query = [[test(r) for r in grades if r["query-id"] == q] for q in sample]
            return {"results": sum(map(sum, by_query)), "queries_with_one_in_top3": sum(map(any, by_query)),
                    "first_result": sum(t[0] for t in by_query)}

        out["relevance_check"] = {
            "queries": len(sample), "results": len(grades),
            "grade_agreement": sum(r["pass1"] == r["pass2"] for r in grades),
            "by labels": column(lambda r: r["labeled"]),
            "same question": column(lambda r: r["both"] == 2),
            "same or closely related": column(lambda r: r["both"] >= 1),
            "labeled_by_grade": dict(Counter(r["both"] for r in grades if r["labeled"])),
            "unlabeled_by_grade": dict(Counter(r["both"] for r in grades if not r["labeled"])),
            "all_queries_with_labeled_in_top3": sum(any(d in qrels[q] for d in runs["dense"][q][:3])
                                                    for q in qids),
        }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
