#!/usr/bin/env python
"""Generate 120 oncology gold Q&A pairs (95 answerable + 25 unanswerable) using Groq."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.groq_client import GroqStructuredCaller
from biomed_rag import data
from biomed_rag.config import DATA, ROOT


class GeneratedAnswerableQA(BaseModel):
    question: str = Field(..., min_length=10)
    expected_answer: str = Field(..., min_length=10)


class GeneratedUnanswerableBatch(BaseModel):
    questions: list[str] = Field(..., min_length=1)


class GoldQAItem(BaseModel):
    qid: str
    question: str
    answerable: bool
    ground_truth_chunk_ids: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    source_doc_id: str = ""
    source_title: str = ""


ANSWERABLE_PROMPT = """You are creating an oncology benchmark evaluation question.
Given the following oncology literature passage, write ONE specific, clinically meaningful question that can be answered directly and completely from this passage alone, plus a concise expected answer grounded strictly in the passage.

Passage [{chunk_id}] ({title} | {section}):
{text}

Respond with valid JSON: {{"question": "...", "expected_answer": "..."}}
"""

UNANSWERABLE_PROMPT = """You are creating out-of-scope / unanswerable oncology evaluation questions to test RAG abstention.
Generate {n} realistic clinical oncology questions that CANNOT be answered from general summaries of breast/lung/colorectal cancer trials (e.g., questions about specific unpublished phase I/II dosing for rare pediatric sarcomas, specific hospital formulary pricing, or fictional/non-existent drug combinations).
Avoid repeating topics: {existing}

Respond with valid JSON: {{"questions": ["...", "..."]}}
"""


def generate_gold_dataset(
    chunks: list[dict],
    n_answerable: int = 95,
    n_unanswerable: int = 25,
    model: str = "openai/gpt-oss-120b",
    seed: int = 20260911,
    api_key: Optional[str] = None,
    call_delay_seconds: float = 2.5,
) -> list[dict]:
    """Generate 95 answerable + 25 unanswerable oncology Q&A items."""
    if not chunks:
        raise ValueError("Cannot generate gold QA dataset from empty chunks list.")

    caller = GroqStructuredCaller(model=model, temperature=0.2, api_key=api_key)
    rng = random.Random(seed)
    eligible = [c for c in chunks if len((c.get("chunk_text") or c.get("text") or "").split()) >= 25]
    if not eligible:
        eligible = chunks

    items: list[GoldQAItem] = []
    for i in range(n_answerable):
        chunk = eligible[i % len(eligible)] if i < len(eligible) else rng.choice(eligible)
        prompt = ANSWERABLE_PROMPT.format(
            chunk_id=chunk["chunk_id"],
            title=chunk.get("title") or chunk.get("source_title") or "Oncology Document",
            section=chunk.get("section_heading") or "Body",
            text=chunk.get("chunk_text") or chunk.get("text") or "",
        )
        parsed, _ = caller.invoke_structured(prompt, GeneratedAnswerableQA, node="gold_gen")
        if call_delay_seconds > 0:
            time.sleep(call_delay_seconds)
        if parsed is None:
            continue
        items.append(
            GoldQAItem(
                qid=f"ONCO-ANS-{len(items) + 1:03d}",
                question=parsed.question.strip(),
                answerable=True,
                ground_truth_chunk_ids=[chunk["chunk_id"]],
                expected_answer=parsed.expected_answer.strip(),
                source_doc_id=chunk.get("doc_id", ""),
                source_title=chunk.get("title") or chunk.get("source_title") or "",
            )
        )

    unans_questions: list[str] = []
    while len(unans_questions) < n_unanswerable:
        need = min(10, n_unanswerable - len(unans_questions))
        prompt = UNANSWERABLE_PROMPT.format(
            n=need,
            existing="; ".join(unans_questions[-5:]) or "none",
        )
        parsed, _ = caller.invoke_structured(prompt, GeneratedUnanswerableBatch, node="gold_unans")
        if parsed is None or not parsed.questions:
            break
        for q in parsed.questions:
            q_clean = q.strip()
            if q_clean and q_clean not in unans_questions:
                unans_questions.append(q_clean)
            if len(unans_questions) >= n_unanswerable:
                break

    for idx, q in enumerate(unans_questions[:n_unanswerable], start=1):
        items.append(
            GoldQAItem(
                qid=f"ONCO-UNA-{idx:03d}",
                question=q,
                answerable=False,
                ground_truth_chunk_ids=[],
                expected_answer="",
            )
        )
    return [it.model_dump() for it in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(DATA / "oncology_chunks.jsonl"))
    ap.add_argument("--out", default=str(DATA / "oncology_gold_qa.json"))
    ap.add_argument("--n-answerable", type=int, default=95)
    ap.add_argument("--n-unanswerable", type=int, default=25)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--seed", type=int, default=20260911)
    ap.add_argument("--delay", type=float, default=2.5)
    args = ap.parse_args()

    chunks = data.read_jsonl(Path(args.chunks))
    dataset = generate_gold_dataset(
        chunks=chunks,
        n_answerable=args.n_answerable,
        n_unanswerable=args.n_unanswerable,
        model=args.model,
        seed=args.seed,
        call_delay_seconds=args.delay,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"Wrote {len(dataset)} Q&A items -> {out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path}")


if __name__ == "__main__":
    main()
