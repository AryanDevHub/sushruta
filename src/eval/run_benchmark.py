#!/usr/bin/env python
"""Phase 3 — multi-model Groq evaluation benchmark & human review sample export."""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import GroqStructuredCaller, HybridRetriever, SelfCorrectingRAG
from agent.graph import _format_passages
from biomed_rag import data
from biomed_rag.config import DATA, ROOT, load_config
from biomed_rag.retrieval import BM25Index, DenseIndex
from eval.metrics_eval import (
    JUDGE_PROMPT,
    JudgeOutput,
    compute_abstention_accuracy,
    compute_generation_metrics,
    compute_retrieval_metrics,
    compute_systems_metrics,
)

DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def _judge_prediction(
    judge_caller: GroqStructuredCaller, qa_item: dict, result_dict: dict
) -> dict:
    if not qa_item.get("answerable", True):
        abstained = bool(result_dict.get("abstained"))
        return JudgeOutput(
            faithfulness=1.0 if abstained else 0.0,
            answer_relevance=1.0 if abstained else 0.0,
            citation_correctness=1.0 if abstained else 0.0,
            hallucinated=not abstained,
            judge_label="pass" if abstained else "fail",
            rationale="Unanswerable question: abstained as expected."
            if abstained
            else "Failed to abstain on unanswerable question.",
        ).model_dump()

    passages = _format_passages(result_dict.get("retrieved", []), max_context_tokens=1800)
    prompt = JUDGE_PROMPT.format(
        question=qa_item["question"],
        expected_answer=qa_item.get("expected_answer", ""),
        model_answer=result_dict.get("answer_text", ""),
        abstained=result_dict.get("abstained", False),
        citations=json.dumps(result_dict.get("citations", [])),
        passages=passages or "(none)",
    )
    parsed, _ = judge_caller.invoke_structured(prompt, JudgeOutput, node="judge")
    if parsed is None:
        return JudgeOutput(
            faithfulness=0.0,
            answer_relevance=0.0,
            citation_correctness=0.0,
            hallucinated=True,
            judge_label="fail",
            rationale="Judge output parsing failed.",
        ).model_dump()
    return parsed.model_dump()


def export_human_review_sample(
    predictions: list[dict], out_csv: Path, sample_size: int = 25, seed: int = 20260911
) -> Path:
    """Export 25 random judged rows to CSV with an empty human_label column."""
    rng = random.Random(seed)
    pool = [p for p in predictions if p.get("judge")]
    sample = rng.sample(pool, min(sample_size, len(pool))) if pool else []
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "qid",
        "model",
        "answerable",
        "question",
        "expected_answer",
        "answer_text",
        "abstained",
        "judge_label",
        "faithfulness",
        "answer_relevance",
        "citation_correctness",
        "hallucinated",
        "judge_rationale",
        "human_label",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample:
            j = row["judge"]
            writer.writerow({
                "qid": row["qid"],
                "model": row["model"],
                "answerable": row["answerable"],
                "question": row["question"],
                "expected_answer": row.get("expected_answer", ""),
                "answer_text": row.get("answer_text", ""),
                "abstained": row.get("abstained", False),
                "judge_label": j.get("judge_label", ""),
                "faithfulness": j.get("faithfulness", ""),
                "answer_relevance": j.get("answer_relevance", ""),
                "citation_correctness": j.get("citation_correctness", ""),
                "hallucinated": j.get("hallucinated", ""),
                "judge_rationale": j.get("rationale", ""),
                "human_label": "",
            })
    return out_csv


def run_benchmark(
    gold_qa: list[dict],
    retriever: HybridRetriever,
    models: list[str],
    judge_model: str = "openai/gpt-oss-120b",
    verifier_model: str = "openai/gpt-oss-120b",
    k: int = 5,
    max_retries: int = 2,
    results_dir: Path = ROOT / "results",
    human_sample_size: int = 25,
    seed: int = 20260911,
    api_key: Optional[str] = None,
    call_delay_seconds: float = 2.5,
) -> tuple[list[dict], list[dict]]:
    """Run all models on gold_qa, judge outputs, and write CSV/JSON artifacts."""
    results_dir.mkdir(parents=True, exist_ok=True)
    judge_caller = GroqStructuredCaller(model=judge_model, temperature=0.0, api_key=api_key)
    verifier_caller = GroqStructuredCaller(model=verifier_model, temperature=0.0, api_key=api_key)

    comparison_rows: list[dict] = []
    all_predictions: list[dict] = []
    metrics_summary: dict = {
        "k": k,
        "judge_model": judge_model,
        "verifier_model": verifier_model,
        "models": {},
    }

    for model_name in models:
        caller = GroqStructuredCaller(model=model_name, temperature=0.0, api_key=api_key)
        rag = SelfCorrectingRAG(
            retriever=retriever,
            generator_llm=caller,
            verifier_llm=verifier_caller,
            rewriter_llm=caller,
            k=k,
            max_retries=max_retries,
        )
        model_preds: list[dict] = []
        for item in gold_qa:
            res = rag.run(item["question"])
            if call_delay_seconds > 0:
                time.sleep(call_delay_seconds)
            res_dict = res.model_dump()
            judge_dict = _judge_prediction(judge_caller, item, res_dict)
            if call_delay_seconds > 0:
                time.sleep(call_delay_seconds)
            pred_row = {
                "qid": item["qid"],
                "model": model_name,
                "answerable": item.get("answerable", True),
                "ground_truth_chunk_ids": item.get("ground_truth_chunk_ids", []),
                "expected_answer": item.get("expected_answer", ""),
                **res_dict,
                "judge": judge_dict,
            }
            model_preds.append(pred_row)
            all_predictions.append(pred_row)

        ret_m = compute_retrieval_metrics(model_preds, k=k)
        gen_m = compute_generation_metrics(model_preds)
        abs_m = compute_abstention_accuracy(model_preds)
        sys_m = compute_systems_metrics(model_preds)

        comp = {
            "model": model_name,
            "n_questions": len(model_preds),
            "recall_at_k": ret_m["recall_at_k"],
            "precision_at_k": ret_m["precision_at_k"],
            "mrr": ret_m["mrr"],
            "faithfulness": gen_m["faithfulness"],
            "answer_relevance": gen_m["answer_relevance"],
            "citation_correctness": gen_m["citation_correctness"],
            "hallucination_rate": gen_m["hallucination_rate"],
            "citation_resolved_rate": gen_m["citation_resolved_rate"],
            "abstention_accuracy": abs_m["abstention_accuracy"],
            "unanswerable_abstain_rate": abs_m["unanswerable_abstain_rate"],
            "false_abstention_rate": abs_m["false_abstention_rate"],
            "p50_latency_ms": sys_m["p50_latency_ms"],
            "p95_latency_ms": sys_m["p95_latency_ms"],
            "avg_tokens_per_query": sys_m["avg_tokens_per_query"],
            "cost_per_query_usd": sys_m["cost_per_query_usd"],
            "total_cost_usd": sys_m["total_cost_usd"],
        }
        comparison_rows.append(comp)
        metrics_summary["models"][model_name] = {
            "retrieval": ret_m,
            "generation": gen_m,
            "abstention": abs_m,
            "systems": sys_m,
        }

    comp_path = results_dir / "model_comparison.csv"
    if comparison_rows:
        with open(comp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
            writer.writeheader()
            writer.writerows(comparison_rows)

    preds_path = results_dir / "detailed_predictions.json"
    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2)

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    export_human_review_sample(
        all_predictions,
        results_dir / "human_review_sample.csv",
        sample_size=human_sample_size,
        seed=seed,
    )
    return comparison_rows, all_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--chunks", default=str(DATA / "oncology_chunks.jsonl"))
    ap.add_argument("--gold", default=str(DATA / "oncology_gold_qa.json"))
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--limit", type=int, default=0, help="0 = all gold questions")
    ap.add_argument("--bm25-only", action="store_true")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg.get("eval", {})
    agent_cfg = cfg.get("agent", {})
    chunks = data.read_jsonl(Path(args.chunks))
    with open(args.gold, encoding="utf-8") as f:
        gold_qa = json.load(f)
    if args.limit > 0:
        gold_qa = gold_qa[: args.limit]

    bm25 = BM25Index().build(chunks)
    dense = None
    if not args.bm25_only:
        model, used = DenseIndex.load_encoder(
            cfg["retrieval"]["encoder"], fallback=cfg["retrieval"].get("encoder_fallback")
        )
        dense = DenseIndex(used, model=model).build(chunks)

    retriever = HybridRetriever(
        bm25=bm25,
        dense=dense,
        rrf_k=agent_cfg.get("rrf_k", 60),
        bm25_weight=agent_cfg.get("bm25_weight", 0.5),
        dense_weight=agent_cfg.get("dense_weight", 0.5),
    )
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    comparison, _ = run_benchmark(
        gold_qa=gold_qa,
        retriever=retriever,
        models=models,
        judge_model=eval_cfg.get("judge_model", "openai/gpt-oss-120b"),
        verifier_model=eval_cfg.get("verifier_model", "openai/gpt-oss-120b"),
        k=agent_cfg.get("k", cfg["retrieval"]["k"]),
        max_retries=agent_cfg.get("max_retries", 2),
        results_dir=Path(args.results_dir),
        human_sample_size=eval_cfg.get("human_sample_size", 25),
        seed=cfg["seed"],
        call_delay_seconds=eval_cfg.get("call_delay_seconds", 2.5),
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
