"""Retrieval, LLM-as-a-Judge generation, abstention, and systems telemetry metrics."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from biomed_rag.metrics import abstention_rate, citation_resolution_rate


class JudgeOutput(BaseModel):
    """Structured LLM-as-a-Judge output for oncology RAG evaluation."""

    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    citation_correctness: float = Field(..., ge=0.0, le=1.0)
    hallucinated: bool = False
    judge_label: Literal["pass", "fail"] = "fail"
    rationale: str = ""


JUDGE_PROMPT = """You are an impartial oncology RAG evaluation judge.
Evaluate the model's answer against the question, expected answer, and retrieved passages.

Question: {question}
Expected Answer: {expected_answer}
Model Answer: {model_answer}
Model Abstained: {abstained}
Citations: {citations}
Retrieved Passages:
{passages}

Score strictly in [0.0, 1.0]:
- faithfulness: Are all claims in the model answer strictly supported by the retrieved passages? (If abstained on an answerable question, faithfulness=1.0 if no fabricated claims, or evaluate based on claims made.)
- answer_relevance: Does the model answer directly and accurately address the question compared to the expected answer? (0.0 if falsely abstained on an answerable question.)
- citation_correctness: Do the cited chunk_ids and quotes accurately support each statement? (0.0 if no citations when answering.)
- hallucinated: true if ANY claim is unsupported or contradicts the retrieved passages.
- judge_label: "pass" if faithfulness >= 0.8 and answer_relevance >= 0.7 and not hallucinated; otherwise "fail".

Respond with valid JSON only matching:
{{"faithfulness": 0.0, "answer_relevance": 0.0, "citation_correctness": 0.0, "hallucinated": false, "judge_label": "pass|fail", "rationale": "..."}}
"""


def _is_relevant_chunk(chunk: dict, gold_chunk_ids: set[str], gold_doc_id: str) -> bool:
    if gold_chunk_ids:
        return chunk.get("chunk_id") in gold_chunk_ids
    if gold_doc_id:
        return chunk.get("doc_id") == gold_doc_id
    return False


def compute_retrieval_metrics(rows: list[dict], k: int = 5) -> dict:
    """Compute Recall@K, Precision@K, and MRR over answerable rows."""
    answerable = [
        r for r in rows if r.get("ground_truth_chunk_ids") or r.get("gold_doc_id")
    ]
    n = len(answerable)
    if n == 0:
        return {"n": 0, "k": k, "recall_at_k": None, "precision_at_k": None, "mrr": None}

    recalls, precisions, rrs = [], [], []
    for r in answerable:
        gold_cids = set(r.get("ground_truth_chunk_ids") or [])
        gold_did = r.get("gold_doc_id") or ""
        topk = (r.get("retrieved") or [])[:k]
        hits = [1 if _is_relevant_chunk(c, gold_cids, gold_did) else 0 for c in topk]
        denom = len(gold_cids) if gold_cids else 1
        recalls.append(min(1.0, sum(hits) / denom) if not gold_cids else len({c["chunk_id"] for c, h in zip(topk, hits) if h}) / denom)
        precisions.append(sum(hits) / max(1, len(topk)) if topk else 0.0)
        first_rank = next((i for i, h in enumerate(hits, start=1) if h), None)
        rrs.append(1.0 / first_rank if first_rank else 0.0)

    return {
        "n": n,
        "k": k,
        "recall_at_k": round(float(np.mean(recalls)), 4),
        "precision_at_k": round(float(np.mean(precisions)), 4),
        "mrr": round(float(np.mean(rrs)), 4),
    }


def compute_abstention_accuracy(rows: list[dict]) -> dict:
    """Compute overall abstention accuracy across answerable and unanswerable slices."""
    if not rows:
        return {
            "n": 0,
            "abstention_accuracy": None,
            "unanswerable_abstain_rate": None,
            "false_abstention_rate": None,
        }
    ans = [r for r in rows if r.get("answerable", True)]
    unans = [r for r in rows if not r.get("answerable", True)]

    correct = sum(
        1 for r in rows if bool(r.get("abstained")) == (not bool(r.get("answerable", True)))
    )
    unans_res = abstention_rate(unans)
    false_abs = (
        sum(1 for r in ans if r.get("abstained")) / len(ans) if ans else None
    )
    return {
        "n": len(rows),
        "abstention_accuracy": round(correct / len(rows), 4),
        "unanswerable_abstain_rate": (
            round(unans_res["abstain_rate"], 4)
            if unans_res["abstain_rate"] is not None
            else None
        ),
        "false_abstention_rate": round(false_abs, 4) if false_abs is not None else None,
    }


def compute_generation_metrics(rows: list[dict]) -> dict:
    """Aggregate LLM-as-a-Judge scores and citation resolution rate."""
    judged = [r for r in rows if r.get("judge") is not None]
    cit_res = citation_resolution_rate(rows)
    if not judged:
        return {
            "n_judged": 0,
            "faithfulness": None,
            "answer_relevance": None,
            "citation_correctness": None,
            "hallucination_rate": None,
            "citation_resolved_rate": cit_res["resolved_rate"],
        }
    faith = [r["judge"]["faithfulness"] for r in judged]
    rel = [r["judge"]["answer_relevance"] for r in judged]
    cit = [r["judge"]["citation_correctness"] for r in judged]
    hall = [1.0 if r["judge"].get("hallucinated") else 0.0 for r in judged]
    return {
        "n_judged": len(judged),
        "faithfulness": round(float(np.mean(faith)), 4),
        "answer_relevance": round(float(np.mean(rel)), 4),
        "citation_correctness": round(float(np.mean(cit)), 4),
        "hallucination_rate": round(float(np.mean(hall)), 4),
        "citation_resolved_rate": (
            round(cit_res["resolved_rate"], 4)
            if cit_res["resolved_rate"] is not None
            else None
        ),
    }


def compute_systems_metrics(rows: list[dict]) -> dict:
    """Compute p50/p95 latency, average tokens/query, and cost/query."""
    if not rows:
        return {
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "avg_tokens_per_query": None,
            "cost_per_query_usd": None,
            "total_cost_usd": 0.0,
        }
    latencies = [float(r.get("latency_ms", 0.0)) for r in rows]
    tokens = [int(r.get("total_tokens", 0)) for r in rows]
    costs = [float(r.get("cost_usd", 0.0)) for r in rows]
    return {
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_tokens_per_query": round(float(np.mean(tokens)), 1),
        "cost_per_query_usd": round(float(np.mean(costs)), 6),
        "total_cost_usd": round(float(np.sum(costs)), 6),
    }
