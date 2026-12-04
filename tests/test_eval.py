"""Phase 3 tests: evaluation metrics, human agreement (Cohen's Kappa), and telemetry."""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.graph import _format_passages
from agent.groq_client import _is_rate_limit_error, estimate_cost_usd
from eval.human_agreement import cohens_kappa, compute_agreement
from eval.metrics_eval import (
    compute_abstention_accuracy,
    compute_retrieval_metrics,
    compute_systems_metrics,
)
from eval.run_benchmark import export_human_review_sample


def test_retrieval_metrics_recall_precision_mrr():
    rows = [
        {
            "ground_truth_chunk_ids": ["PMC1#c0"],
            "retrieved": [{"chunk_id": "X#c0"}, {"chunk_id": "PMC1#c0"}, {"chunk_id": "Y#c0"}],
        },
        {
            "ground_truth_chunk_ids": ["PMC2#c0"],
            "retrieved": [{"chunk_id": "PMC2#c0"}, {"chunk_id": "Z#c0"}],
        },
        {
            "ground_truth_chunk_ids": ["PMC3#c0"],
            "retrieved": [{"chunk_id": "A#c0"}, {"chunk_id": "B#c0"}],
        },
    ]
    m = compute_retrieval_metrics(rows, k=5)
    assert abs(m["recall_at_k"] - 2 / 3) < 1e-4
    assert abs(m["mrr"] - (0.5 + 1.0 + 0.0) / 3) < 1e-4
    assert abs(m["precision_at_k"] - (1 / 3 + 1 / 2 + 0.0) / 3) < 1e-4


def test_abstention_accuracy_and_systems_metrics():
    rows = [
        {"answerable": True, "abstained": False, "latency_ms": 100.0, "total_tokens": 200, "cost_usd": 0.0001},
        {"answerable": True, "abstained": True, "latency_ms": 200.0, "total_tokens": 300, "cost_usd": 0.0002},
        {"answerable": False, "abstained": True, "latency_ms": 300.0, "total_tokens": 400, "cost_usd": 0.0003},
    ]
    abs_m = compute_abstention_accuracy(rows)
    assert abs(abs_m["abstention_accuracy"] - 2 / 3) < 1e-4
    assert abs_m["unanswerable_abstain_rate"] - 1.0 < 1e-4
    assert abs(abs_m["false_abstention_rate"] - 0.5) < 1e-4

    sys_m = compute_systems_metrics(rows)
    assert sys_m["p50_latency_ms"] == 200.0
    assert sys_m["avg_tokens_per_query"] == 300.0
    assert abs(sys_m["cost_per_query_usd"] - 0.0002) < 1e-6


def test_human_agreement_and_cohens_kappa():
    rows = [
        {"judge_label": "pass", "human_label": "pass"},
        {"judge_label": "pass", "human_label": "pass"},
        {"judge_label": "fail", "human_label": "fail"},
        {"judge_label": "pass", "human_label": "fail"},
        {"judge_label": "fail", "human_label": ""},  # unlabeled, ignored
    ]
    res = compute_agreement(rows)
    assert res["n_total"] == 5
    assert res["n_labeled"] == 4
    assert res["percent_agreement"] == 75.0
    assert abs(res["cohens_kappa"] - cohens_kappa(["pass", "pass", "fail", "fail"], ["pass", "pass", "fail", "pass"])) < 1e-4


def test_export_human_review_sample_creates_empty_human_label(tmp_path):
    preds = [
        {
            "qid": f"Q{i}",
            "model": "openai/gpt-oss-120b",
            "answerable": True,
            "question": f"Question {i}?",
            "expected_answer": "Expected",
            "answer_text": "Answer",
            "abstained": False,
            "judge": {
                "judge_label": "pass",
                "faithfulness": 1.0,
                "answer_relevance": 1.0,
                "citation_correctness": 1.0,
                "hallucinated": False,
                "rationale": "ok",
            },
        }
        for i in range(30)
    ]
    out_csv = tmp_path / "human_review_sample.csv"
    export_human_review_sample(preds, out_csv, sample_size=25)
    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 25
    assert all(r["human_label"] == "" for r in rows)


def test_estimate_cost_usd():
    c1 = estimate_cost_usd("openai/gpt-oss-120b", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert abs(c1 - 0.75) < 1e-9

    c2 = estimate_cost_usd("openai/gpt-oss-20b", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert abs(c2 - 0.375) < 1e-9

    c3 = estimate_cost_usd("qwen/qwen3.8-27b", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert abs(c3 - 4.80) < 1e-9


def test_rate_limit_error_detection_and_context_budget():
    class Fake429(Exception):
        status_code = 429

    assert _is_rate_limit_error(Fake429("Too Many Requests"))
    assert _is_rate_limit_error(RuntimeError("Error code: 429 - rate_limit_exceeded"))
    assert not _is_rate_limit_error(ValueError("validation error"))

    long_chunk = {"chunk_id": "PMC1#c0", "text": "word " * 3000}
    formatted = _format_passages([long_chunk], max_context_tokens=1600)
    assert len(formatted.split()) <= 1250
