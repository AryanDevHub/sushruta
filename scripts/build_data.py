#!/usr/bin/env python
"""Block 1 — download PubMedQA, freeze splits, write corpus.jsonl + questions.jsonl."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag import data
from biomed_rag.config import load_config, seed_everything, ensure_dirs
from biomed_rag.runlog import make_run_tag, save_metrics, setup_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--kw", default="data")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    ensure_dirs()
    run_tag = make_run_tag("data", args.kw)
    log = setup_logger(run_tag)

    labeled, unlabeled = data.load_pubmedqa(cfg, log)
    questions = data.build_splits(cfg, labeled, log)
    corpus = data.build_corpus(cfg, questions, unlabeled, log)

    data.write_jsonl(data.QUESTIONS_PATH, questions)
    data.write_jsonl(data.CORPUS_PATH, corpus)
    log.info(f"wrote {data.QUESTIONS_PATH} and {data.CORPUS_PATH}")

    save_metrics(run_tag, {
        "run_tag": run_tag, "stage": "data", "seed": cfg["seed"],
        "n_labeled": len(labeled), "n_unlabeled_available": len(unlabeled),
        "n_questions_scored": sum(1 for q in questions if q["split"] == "scored"),
        "n_questions_unanswerable": sum(1 for q in questions if q["split"] == "unanswerable"),
        "n_corpus_docs": len(corpus),
        "n_gold_docs": sum(1 for d in corpus if d["source"] == "labeled"),
        "n_distractor_docs": sum(1 for d in corpus if d["source"] == "unlabeled"),
        "config": cfg,
    })


if __name__ == "__main__":
    main()
