"""LangGraph self-correcting RAG workflow with Pydantic structured outputs & telemetry."""

import json
import time
from typing import Any, Optional, Type, TypeVar, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ValidationError

from biomed_rag.cite import ABSTAIN_TEXT, _extract_json, _locate

from .schemas import (
    AgentResult,
    ClaimItem,
    ClaimVerification,
    GeneratorOutput,
    QueryRewriteOutput,
    TelemetryRecord,
    VerifierOutput,
)

T = TypeVar("T", bound=BaseModel)

GENERATOR_PROMPT = """You are an evidence-grounded oncology question-answering system.
Answer ONLY using the numbered passages below. Do NOT use outside knowledge.

Rules:
1. If the passages do not support an answer, set "abstain": true and "claims": [].
2. Every factual claim must cite exactly one retrieved "chunk_id" and include an "exact_quote" (5-25 words) copied verbatim from that chunk.
3. Reply with valid JSON matching this schema and no prose outside the JSON:
{{
  "abstain": false,
  "reason": "",
  "decision": "yes|no|maybe",
  "claims": [
    {{"statement": "<atomic claim>", "chunk_id": "<chunk_id>", "exact_quote": "<verbatim quote>"}}
  ]
}}

Passages:
{passages}

Question: {question}

JSON:"""

VERIFIER_PROMPT = """You are an independent clinical evidence verifier.
Check whether each claim statement is STRICTLY ENTAILED by its cited passage text.
Do not use outside knowledge. If a claim extrapolates beyond the cited passage, mark "entailed": false.

Claims and their cited passages:
{items}

Reply with valid JSON matching this schema and no prose outside the JSON:
{{
  "verifications": [
    {{"claim_index": 0, "chunk_id": "<chunk_id>", "entailed": true, "reason": "<brief justification>"}}
  ],
  "all_supported": true,
  "summary": "<one-line summary>"
}}

JSON:"""

REWRITE_PROMPT = """You are a biomedical search query optimizer.
The previous query did not retrieve passages that fully verified the answer claims.
Rewrite the query with more specific oncology terms, synonyms, or MeSH keywords to find better evidence.

Original question: {question}
Previous query: {current_query}
Unverified / failed reasons: {failure_reasons}

Reply with valid JSON only:
{{"rewritten_query": "<improved search query>", "rationale": "<why>"}}

JSON:"""


class AgentState(TypedDict):
    question: str
    current_query: str
    query_history: list[str]
    retrieved_chunks: list[dict]
    generator_output: Optional[dict]
    verifications: list[dict]
    verified_claims: list[dict]
    failed_claims: list[dict]
    retry_count: int
    max_retries: int
    abstained: bool
    abstain_reason: str
    final_answer: str
    citations: list[dict]
    parse_ok: bool
    telemetry: list[dict]
    trace: list[dict]


def _invoke_structured(
    llm: Any, prompt: str, schema: Type[T], node: str
) -> tuple[Optional[T], TelemetryRecord, Optional[str]]:
    """Invoke either GroqStructuredCaller (.with_structured_output) or a plain text LLM."""
    if hasattr(llm, "invoke_structured"):
        try:
            parsed, tel = llm.invoke_structured(prompt, schema, node=node)
            if parsed is None:
                return None, tel, "structured output returned None"
            return parsed, tel, None
        except Exception as exc:  # noqa: BLE001
            tel = TelemetryRecord(
                node=node, model=getattr(llm, "model", "groq"), latency_ms=0.0
            )
            return None, tel, str(exc)

    t0 = time.perf_counter()
    if callable(llm):
        raw = str(llm(prompt))
    elif hasattr(llm, "generate"):
        raw = str(llm.generate(prompt))
    else:
        raise TypeError(f"LLM backend must be callable or have .generate/.invoke_structured: {type(llm)}")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    tel = TelemetryRecord(node=node, model=getattr(llm, "name", "custom"), latency_ms=latency_ms)
    obj = _extract_json(raw)
    if obj is None:
        return None, tel, "unparseable JSON"
    try:
        return schema.model_validate(obj), tel, None
    except ValidationError as exc:
        return None, tel, f"schema validation failed: {exc.error_count()} errors"


def _format_passages(chunks: list[dict], max_context_tokens: int = 1800) -> str:
    """Format retrieved chunks while capping total context to ~1,500-2,000 tokens."""
    if not chunks:
        return "(no passages retrieved)"
    # ~0.75 words per token -> ~1,350 words for an 1,800-token context budget
    max_words = max(200, int(max_context_tokens * 0.75))
    per_chunk_words = max(80, max_words // max(1, len(chunks)))
    blocks = []
    used_words = 0
    for c in chunks:
        title = c.get("title") or c.get("source_title") or ""
        heading = c.get("section_heading") or ""
        header = f"[{c['chunk_id']}]"
        if title:
            header += f" ({title}" + (f" | {heading}" if heading else "") + ")"
        text = c.get("chunk_text") or c.get("text") or ""
        words = text.split()
        remaining = max_words - used_words
        if remaining <= 0:
            break
        take = min(len(words), per_chunk_words, remaining)
        if take < len(words):
            text = " ".join(words[:take]) + " ..."
        used_words += take
        blocks.append(f"{header}\n{text}")
    return "\n\n".join(blocks)


def _chunk_text(chunk: dict) -> str:
    return chunk.get("chunk_text") or chunk.get("text") or ""


def build_rag_graph(
    retriever: Any,
    generator_llm: Any,
    verifier_llm: Optional[Any] = None,
    rewriter_llm: Optional[Any] = None,
    k: int = 5,
    max_retries: int = 2,
):
    """Build and compile the LangGraph self-correcting RAG state machine."""
    v_llm = verifier_llm if verifier_llm is not None else generator_llm
    r_llm = rewriter_llm if rewriter_llm is not None else v_llm

    def retriever_node(state: AgentState) -> dict:
        query = state["current_query"]
        hits = retriever.search([query], k=k)[0] if retriever is not None else []
        history = list(state.get("query_history") or [])
        if not history or history[-1] != query:
            history.append(query)
        trace = list(state.get("trace") or [])
        trace.append({
            "step": "retrieve",
            "retry": state["retry_count"],
            "query": query,
            "chunk_ids": [h["chunk_id"] for h in hits],
        })
        return {
            "retrieved_chunks": hits,
            "query_history": history,
            "trace": trace,
        }

    def generator_node(state: AgentState) -> dict:
        chunks = state.get("retrieved_chunks") or []
        prompt = GENERATOR_PROMPT.format(
            passages=_format_passages(chunks),
            question=state["question"],
        )
        parsed, tel, err = _invoke_structured(generator_llm, prompt, GeneratorOutput, node="generate")
        telemetry = list(state.get("telemetry") or []) + [tel.model_dump()]
        trace = list(state.get("trace") or [])
        if parsed is None:
            fallback = GeneratorOutput(abstain=True, reason=err or "generation failed", claims=[])
            trace.append({
                "step": "generate",
                "retry": state["retry_count"],
                "abstain": True,
                "n_claims": 0,
                "reason": fallback.reason,
            })
            return {
                "generator_output": fallback.model_dump(),
                "parse_ok": False,
                "telemetry": telemetry,
                "trace": trace,
            }
        trace.append({
            "step": "generate",
            "retry": state["retry_count"],
            "abstain": parsed.abstain,
            "n_claims": len(parsed.claims),
            "claims": [c.model_dump() for c in parsed.claims],
        })
        return {
            "generator_output": parsed.model_dump(),
            "parse_ok": True,
            "telemetry": telemetry,
            "trace": trace,
        }

    def verifier_node(state: AgentState) -> dict:
        chunks = state.get("retrieved_chunks") or []
        by_id = {c["chunk_id"]: c for c in chunks}
        gen_out = GeneratorOutput.model_validate(state["generator_output"] or {})
        telemetry = list(state.get("telemetry") or [])
        trace = list(state.get("trace") or [])

        if gen_out.abstain or not gen_out.claims:
            trace.append({
                "step": "verify",
                "retry": state["retry_count"],
                "verified": 0,
                "failed": 0,
                "note": "generator abstained or returned no claims",
            })
            return {
                "verifications": [],
                "verified_claims": [],
                "failed_claims": [],
                "telemetry": telemetry,
                "trace": trace,
            }

        pre_checks: list[dict] = []
        items_for_llm: list[dict] = []
        for idx, claim in enumerate(gen_out.claims):
            cid = claim.chunk_id.strip().strip("[]")
            chunk = by_id.get(cid)
            if chunk is None:
                pre_checks.append(
                    ClaimVerification(
                        claim_index=idx,
                        chunk_id=cid,
                        statement=claim.statement,
                        quote_resolved=False,
                        entailed=False,
                        reason="chunk_id not in retrieved set",
                    ).model_dump()
                )
                continue

            chunk_for_locate = {
                "text": _chunk_text(chunk),
                "char_start": chunk.get("char_start", 0),
                "char_end": chunk.get("char_end", len(_chunk_text(chunk))),
            }
            _, _, quote_ok = _locate(claim.exact_quote, chunk_for_locate)
            items_for_llm.append(
                {
                    "claim_index": idx,
                    "chunk_id": cid,
                    "statement": claim.statement,
                    "exact_quote": claim.exact_quote,
                    "quote_resolved": quote_ok,
                    "passage_text": _chunk_text(chunk),
                }
            )

        llm_verifications: dict[int, ClaimVerification] = {}
        if items_for_llm:
            v_prompt = VERIFIER_PROMPT.format(items=json.dumps(items_for_llm, indent=2))
            v_parsed, tel, _ = _invoke_structured(v_llm, v_prompt, VerifierOutput, node="verify")
            telemetry.append(tel.model_dump())
            if v_parsed is not None:
                for item in v_parsed.verifications:
                    llm_verifications[item.claim_index] = item

        all_verifications: list[dict] = list(pre_checks)
        verified: list[dict] = []
        failed: list[dict] = []

        pre_by_idx = {v["claim_index"]: v for v in pre_checks}
        for idx, claim in enumerate(gen_out.claims):
            if idx in pre_by_idx:
                failed.append(claim.model_dump())
                continue
            item_info = next(x for x in items_for_llm if x["claim_index"] == idx)
            lv = llm_verifications.get(idx)
            entailed = bool(lv.entailed) if lv is not None else False
            reason = (
                lv.reason
                if lv is not None
                else "verifier output missing or invalid for claim"
            )
            cv = ClaimVerification(
                claim_index=idx,
                chunk_id=item_info["chunk_id"],
                statement=claim.statement,
                quote_resolved=item_info["quote_resolved"],
                entailed=entailed,
                reason=reason,
            ).model_dump()
            all_verifications.append(cv)
            if entailed:
                verified.append(claim.model_dump())
            else:
                failed.append(claim.model_dump())

        all_verifications.sort(key=lambda v: v["claim_index"])
        trace.append({
            "step": "verify",
            "retry": state["retry_count"],
            "verified": len(verified),
            "failed": len(failed),
            "verifications": all_verifications,
        })
        return {
            "verifications": all_verifications,
            "verified_claims": verified,
            "failed_claims": failed,
            "telemetry": telemetry,
            "trace": trace,
        }

    def rewrite_query_node(state: AgentState) -> dict:
        failed = state.get("failed_claims") or []
        verifications = state.get("verifications") or []
        reasons = [v["reason"] for v in verifications if not v.get("entailed") and v.get("reason")]
        if not reasons:
            gen_reason = (state.get("generator_output") or {}).get("reason")
            if gen_reason:
                reasons = [gen_reason]
        if not reasons and failed:
            reasons = ["Claims were not strictly entailed by retrieved chunks."]

        prompt = REWRITE_PROMPT.format(
            question=state["question"],
            current_query=state["current_query"],
            failure_reasons="; ".join(reasons) or "insufficient evidence",
        )
        rw_parsed, tel, _ = _invoke_structured(r_llm, prompt, QueryRewriteOutput, node="rewrite_query")
        telemetry = list(state.get("telemetry") or []) + [tel.model_dump()]
        rewritten = rw_parsed.rewritten_query.strip() if rw_parsed is not None else ""
        if not rewritten or rewritten == state["current_query"]:
            rewritten = f"{state['question']} clinical evidence treatment outcomes"
        trace = list(state.get("trace") or [])
        trace.append({
            "step": "rewrite_query",
            "retry": state["retry_count"] + 1,
            "rewritten_query": rewritten,
        })
        return {
            "current_query": rewritten,
            "retry_count": state["retry_count"] + 1,
            "telemetry": telemetry,
            "trace": trace,
        }

    def finalize_node(state: AgentState) -> dict:
        chunks = state.get("retrieved_chunks") or []
        by_id = {c["chunk_id"]: c for c in chunks}
        verified = state.get("verified_claims") or []

        citations: list[dict] = []
        rendered: list[str] = []
        for raw_claim in verified:
            claim = ClaimItem.model_validate(raw_claim)
            cid = claim.chunk_id.strip().strip("[]")
            chunk = by_id.get(cid)
            if chunk is None:
                continue
            chunk_for_locate = {
                "text": _chunk_text(chunk),
                "char_start": chunk.get("char_start", 0),
                "char_end": chunk.get("char_end", len(_chunk_text(chunk))),
            }
            cs, ce, ok = _locate(claim.exact_quote, chunk_for_locate)
            citations.append(
                {
                    "sentence": claim.statement,
                    "chunk_id": cid,
                    "doc_id": chunk.get("doc_id", ""),
                    "pubid": chunk.get("pubid", chunk.get("doc_id", "")),
                    "char_start": cs,
                    "char_end": ce,
                    "quote": claim.exact_quote,
                    "resolved": ok,
                    "source_title": chunk.get("title") or chunk.get("source_title") or "",
                    "url": chunk.get("url", ""),
                    "publication_date": chunk.get("pub_date") or chunk.get("publication_date") or "",
                    "section_heading": chunk.get("section_heading", ""),
                }
            )
            rendered.append(f"{claim.statement} [{len(citations)}]")

        trace = list(state.get("trace") or [])
        trace.append({"step": "finalize", "n_citations": len(citations)})
        return {
            "abstained": False,
            "abstain_reason": "",
            "final_answer": " ".join(rendered),
            "citations": citations,
            "trace": trace,
        }

    def abstain_node(state: AgentState) -> dict:
        gen_out = state.get("generator_output") or {}
        reason = gen_out.get("reason") or "no claims passed verification"
        trace = list(state.get("trace") or [])
        trace.append({"step": "abstain", "reason": reason})
        return {
            "abstained": True,
            "abstain_reason": reason,
            "final_answer": ABSTAIN_TEXT,
            "citations": [],
            "trace": trace,
        }

    def route_after_verify(state: AgentState) -> str:
        gen_out = GeneratorOutput.model_validate(state["generator_output"] or {})
        verified = state.get("verified_claims") or []
        failed = state.get("failed_claims") or []
        retry_count = state.get("retry_count", 0)
        limit = state.get("max_retries", max_retries)

        needs_retry = bool(failed) or gen_out.abstain or not gen_out.claims
        if needs_retry and retry_count < limit:
            return "rewrite_query"
        if verified:
            return "finalize"
        return "abstain"

    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retriever_node)
    workflow.add_node("generate", generator_node)
    workflow.add_node("verify", verifier_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("finalize", finalize_node)
    workflow.add_node("abstain", abstain_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "verify")
    workflow.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "rewrite_query": "rewrite_query",
            "finalize": "finalize",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("finalize", END)
    workflow.add_edge("abstain", END)

    return workflow.compile()


class SelfCorrectingRAG:
    """High-level wrapper around the compiled LangGraph self-correcting RAG workflow."""

    def __init__(
        self,
        retriever: Any,
        generator_llm: Any,
        verifier_llm: Optional[Any] = None,
        rewriter_llm: Optional[Any] = None,
        k: int = 5,
        max_retries: int = 2,
    ):
        self.k = k
        self.max_retries = max_retries
        self.graph = build_rag_graph(
            retriever=retriever,
            generator_llm=generator_llm,
            verifier_llm=verifier_llm,
            rewriter_llm=rewriter_llm,
            k=k,
            max_retries=max_retries,
        )

    def run(self, question: str) -> AgentResult:
        """Execute the self-correcting RAG graph for a single oncology question."""
        t0 = time.perf_counter()
        initial_state: AgentState = {
            "question": question,
            "current_query": question,
            "query_history": [],
            "retrieved_chunks": [],
            "generator_output": None,
            "verifications": [],
            "verified_claims": [],
            "failed_claims": [],
            "retry_count": 0,
            "max_retries": self.max_retries,
            "abstained": False,
            "abstain_reason": "",
            "final_answer": "",
            "citations": [],
            "parse_ok": True,
            "telemetry": [],
            "trace": [],
        }
        final_state = self.graph.invoke(initial_state)
        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_out = final_state.get("generator_output") or {}
        tel_records = [
            TelemetryRecord.model_validate(t) for t in final_state.get("telemetry", [])
        ]
        prompt_toks = sum(t.prompt_tokens for t in tel_records)
        comp_toks = sum(t.completion_tokens for t in tel_records)
        cost_usd = round(sum(t.cost_usd for t in tel_records), 8)

        return AgentResult(
            question=question,
            abstained=final_state["abstained"],
            abstain_reason=final_state["abstain_reason"],
            answer_text=final_state["final_answer"],
            decision=gen_out.get("decision", "") if not final_state["abstained"] else "",
            claims=[ClaimItem.model_validate(c) for c in final_state.get("verified_claims", [])],
            draft_claims=[ClaimItem.model_validate(c) for c in gen_out.get("claims", [])],
            verifications=[
                ClaimVerification.model_validate(v) for v in final_state.get("verifications", [])
            ],
            citations=final_state.get("citations", []),
            retrieved=final_state.get("retrieved_chunks", []),
            retry_count=final_state.get("retry_count", 0),
            query_history=final_state.get("query_history", []),
            trace=final_state.get("trace", []),
            telemetry=tel_records,
            latency_ms=total_latency_ms,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            total_tokens=prompt_toks + comp_toks,
            cost_usd=cost_usd,
            parse_ok=final_state.get("parse_ok", True),
        )
