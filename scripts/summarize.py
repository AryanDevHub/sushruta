#!/usr/bin/env python
"""Render the README results table from artifacts/metrics_eval_*.json + labels."""
import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag.config import ARTIFACTS


def fmt(x, pct=False):
    if x is None or x == "":
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=None, help="defaults to newest metrics_eval_*.json")
    args = ap.parse_args()
    path = args.metrics or sorted(glob.glob(str(ARTIFACTS / "metrics_eval_*.json")))[-1]
    m = json.load(open(path))
    k = m["k"]

    print(f"Run tag: `{m['run_tag']}`  ·  k={k}  ·  seed={m['seed']}  ·  "
          f"generator: `{m.get('generator')}`\n")
    print(f"| Arm | recall@{k} | MRR@{k} | n (retrieval) | decision acc | n | "
          f"citation spans resolved | abstention on unanswerable |")
    print("|---|---|---|---|---|---|---|---|")
    for arm, v in m["arms"].items():
        r, d = v["retrieval"], v.get("decision") or {}
        c, a = v.get("citation_resolution") or {}, v.get("abstention") or {}
        print(f"| {arm} | {fmt(r.get('recall_at_k'), True)} | {fmt(r.get('mrr'))} | "
              f"{r.get('n', 0)} | {fmt(d.get('accuracy'), True)} | {d.get('n', 0)} | "
              f"{fmt(c.get('resolved_rate'), True)} (n={c.get('n', 0)}) | "
              f"{fmt(a.get('abstain_rate'), True)} (n={a.get('n', 0)}) |")

    lab = ARTIFACTS / "citation_labels.jsonl"
    if lab.exists():
        rows = [json.loads(x) for x in open(lab) if x.strip()]
        c = Counter(r["verdict"] for r in rows)
        n = len(rows)
        print(f"\nManual citation support, n={n} labelled sentences "
              f"over {len({r['qid'] for r in rows})} questions: " +
              ", ".join(f"{v} {c[v]} ({100 * c[v] / n:.0f}%)" for v in sorted(c)))
    else:
        print("\nManual citation labels: not yet collected "
              "(scripts/label_citations.py writes artifacts/citation_labels.jsonl).")


if __name__ == "__main__":
    main()
