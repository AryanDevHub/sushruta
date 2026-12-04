#!/usr/bin/env python
"""Compute % Agreement and Cohen's Kappa between LLM judge and human_label in CSV."""

import argparse
import csv
import json
from pathlib import Path
from typing import Optional


def cohens_kappa(y_true: list[str], y_pred: list[str]) -> float:
    """Compute Cohen's Kappa for two aligned lists of categorical labels."""
    if len(y_true) != len(y_pred) or not y_true:
        return 0.0
    n = len(y_true)
    labels = sorted(set(y_true) | set(y_pred))
    p_o = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    p_e = sum(
        (sum(1 for a in y_true if a == lbl) / n)
        * (sum(1 for b in y_pred if b == lbl) / n)
        for lbl in labels
    )
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def compute_agreement(rows: list[dict]) -> dict:
    """Compute % agreement and Cohen's Kappa on rows where human_label is populated."""
    labeled = [
        r
        for r in rows
        if str(r.get("human_label", "")).strip() != ""
        and str(r.get("judge_label", "")).strip() != ""
    ]
    if not labeled:
        return {
            "n_total": len(rows),
            "n_labeled": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
        }
    y_human = [str(r["human_label"]).strip().lower() for r in labeled]
    y_judge = [str(r["judge_label"]).strip().lower() for r in labeled]
    agree = sum(1 for a, b in zip(y_human, y_judge) if a == b) / len(labeled)
    kappa = cohens_kappa(y_human, y_judge)
    return {
        "n_total": len(rows),
        "n_labeled": len(labeled),
        "percent_agreement": round(agree * 100.0, 2),
        "cohens_kappa": round(kappa, 4),
    }


def load_and_evaluate_csv(csv_path: Path, out_json: Optional[Path] = None) -> dict:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    res = compute_agreement(rows)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/human_review_sample.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = load_and_evaluate_csv(Path(args.csv), Path(args.out) if args.out else None)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
