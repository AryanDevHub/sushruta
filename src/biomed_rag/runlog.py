"""
runlog.py — run tags, file logging, and an append-only experiments.csv.

Pattern ported from Care/NNUNet/runlog.py (setup_logger / save_metrics /
log_experiment) with a RAG FIELDS header instead of the LiFS/LiSeg one, and no
dependency on that project's `common` module.

  - setup_logger(run_tag) -> logger writing artifacts/logs/{run_tag}.log + stdout
  - save_metrics(run_tag, obj) -> versioned artifacts/metrics_{run_tag}.json
  - log_experiment(row) -> append one row to artifacts/experiments.csv
"""
import csv
import json
import logging
import os
import re
import sys
from datetime import datetime

from .config import ARTIFACTS

EXPERIMENTS_CSV = ARTIFACTS / "experiments.csv"
LOG_DIR = ARTIFACTS / "logs"

# Stable superset header: retrieval-only runs fill recall/mrr, answer runs fill
# citation_ok / abstain_rate. Keep stable so appends always align.
FIELDS = [
    "timestamp", "run_tag", "arm", "n_questions",
    "recall_at_k", "mrr", "k",
    "citation_ok", "citation_n", "abstain_rate", "abstain_n",
    "encoder", "generator", "config",
]


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resolve_keyword(kw_arg):
    """Per-run keyword appended to a run_tag. Prompt only when stdin is a TTY."""
    kw = (kw_arg or "").strip()
    if not kw and sys.stdin.isatty():
        kw = input("Run keyword (brief, required): ").strip()
    kw = re.sub(r"[^A-Za-z0-9]+", "-", kw).strip("-").lower()
    if not kw:
        sys.exit("ERROR: a run keyword is required (pass --kw KEYWORD).")
    return kw


def make_run_tag(prefix, kw=None):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    kw = re.sub(r"[^A-Za-z0-9]+", "-", (kw or "")).strip("-").lower()
    return f"{prefix}_{stamp}" + (f"_{kw}" if kw else "")


def setup_logger(run_tag):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(run_tag)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s")
    fh = logging.FileHandler(LOG_DIR / f"{run_tag}.log")
    sh = logging.StreamHandler()
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def save_metrics(run_tag, obj):
    """Versioned metrics file — never overwrites a previous run."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS / f"metrics_{run_tag}.json"
    with open(out, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    return out


def log_experiment(row):
    """Append one run record to experiments.csv (missing columns -> blank)."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    row = {**{k: "" for k in FIELDS}, **row}
    row["timestamp"] = row.get("timestamp") or timestamp()
    new = not EXPERIMENTS_CSV.exists()
    with open(EXPERIMENTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
