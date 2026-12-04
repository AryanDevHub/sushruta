#!/usr/bin/env python
"""
Blocks 4-6 — run arms end to end and write metrics.

Retrieval numbers (recall@k, MRR) never require the generator, so --arms with
--no-generate scores retrieval over the full scored split cheaply; answers are
generated on a --limit subset when a model is loaded.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biomed_rag import data, metrics
from biomed_rag.config import ARTIFACTS, INDEX, load_config, seed_everything, ensure_dirs
from biomed_rag.generate import get_generator
from biomed_rag.pipeline import answer_question, retrieve
from biomed_rag.retrieval import get_retriever
from biomed_rag.runlog import log_experiment, make_run_tag, save_metrics, setup_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--arms", default="none,bm25,dense")
    ap.add_argument("--limit", type=int, default=20, help="questions per arm for generation")
    ap.add_argument("--retrieval-limit", type=int, default=0, help="0 = all scored questions")
    ap.add_argument("--backend", default=None, help="overrides generation.backend (SEAM 4)")
    ap.add_argument("--no-generate", action="store_true", help="retrieval metrics only")
    ap.add_argument("--kw", required=False, default="eval")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    ensure_dirs()
    run_tag = make_run_tag("eval", args.kw)
    log = setup_logger(run_tag)

    questions = data.read_jsonl(data.QUESTIONS_PATH)
    chunks = data.read_jsonl(INDEX / "chunks.jsonl")
    scored = [q for q in questions if q["split"] == "scored"]
    unans = [q for q in questions if q["split"] == "unanswerable"]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    k = cfg["retrieval"]["k"]
    log.info(f"arms={arms} scored={len(scored)} unanswerable={len(unans)} k={k}")

    generator = None
    if not args.no_generate:
        generator = get_generator(cfg, args.backend, log)

    out = {"run_tag": run_tag, "k": k, "seed": cfg["seed"], "arms": {},
           "config": cfg, "generator": getattr(generator, "name", None)}
    answers_path = ARTIFACTS / f"answers_{run_tag}.jsonl"
    fa = open(answers_path, "w")

    for arm in arms:
        retriever = get_retriever(arm, chunks, cfg, log)
        arm_out = {}

        # --- retrieval, full scored split (Block 5) ---
        if arm != "none":
            rl = args.retrieval_limit or len(scored)
            rows = []
            for i, q in enumerate(scored[:rl]):
                rows.append({"gold_doc_id": q["gold_doc_id"],
                             "retrieved": retrieve(retriever, q["question"], k)})
                if (i + 1) % 100 == 0:
                    log.info(f"[{arm}] retrieval {i + 1}/{rl}")
            arm_out["retrieval"] = metrics.retrieval_metrics(rows, k)
            log.info(f"[{arm}] retrieval {arm_out['retrieval']}")
        else:
            arm_out["retrieval"] = {"n": 0, "k": k, "recall_at_k": 0.0, "mrr": 0.0,
                                    "note": "no-retrieval arm: gold is never retrieved by construction"}

        # --- answers (Blocks 4 and 6) ---
        if generator is not None:
            ans = []
            for i, q in enumerate(scored[:args.limit]):
                rec = answer_question(q["question"], arm, retriever, generator, cfg)
                rec.update({"qid": q["qid"], "split": "scored",
                            "gold_doc_id": q["gold_doc_id"],
                            "final_decision": q["final_decision"]})
                rec.pop("raw", None)
                ans.append(rec)
                fa.write(json.dumps(rec) + "\n")
                log.info(f"[{arm}] answer {i + 1}/{args.limit} qid={q['qid']} "
                         f"abstained={rec['abstained']} decision={rec.get('decision')}")
            arm_out["decision"] = metrics.decision_accuracy(ans)
            arm_out["citation_resolution"] = metrics.citation_resolution_rate(ans)

            # abstention on the held-out unanswerable slice (SEAM 1 pays off here)
            un = []
            for i, q in enumerate(unans):
                rec = answer_question(q["question"], arm, retriever, generator, cfg)
                rec.update({"qid": q["qid"], "split": "unanswerable",
                            "gold_doc_id": q["gold_doc_id"], "final_decision": ""})
                rec.pop("raw", None)
                un.append(rec)
                fa.write(json.dumps(rec) + "\n")
            arm_out["abstention"] = metrics.abstention_rate(un)
            log.info(f"[{arm}] decision={arm_out['decision']} "
                     f"citation_resolution={arm_out['citation_resolution']} "
                     f"abstention={arm_out['abstention']}")

        out["arms"][arm] = arm_out
        log_experiment({
            "run_tag": run_tag, "arm": arm,
            "n_questions": arm_out["retrieval"].get("n") or args.limit,
            "recall_at_k": arm_out["retrieval"].get("recall_at_k"),
            "mrr": arm_out["retrieval"].get("mrr"), "k": k,
            "citation_ok": (arm_out.get("citation_resolution") or {}).get("resolved_rate", ""),
            "citation_n": (arm_out.get("citation_resolution") or {}).get("n", ""),
            "abstain_rate": (arm_out.get("abstention") or {}).get("abstain_rate", ""),
            "abstain_n": (arm_out.get("abstention") or {}).get("n", ""),
            "encoder": cfg["retrieval"]["encoder"],
            "generator": getattr(generator, "name", ""),
            "config": cfg["_path"],
        })

    fa.close()
    out["answers_path"] = str(answers_path)
    p = save_metrics(run_tag, out)
    log.info(f"wrote {p}")
    print(json.dumps({a: v for a, v in out["arms"].items()}, indent=2, default=str))


if __name__ == "__main__":
    main()
