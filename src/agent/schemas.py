"""Strict Pydantic schemas for Generator, Verifier, Query Rewriter, telemetry, and final output."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ClaimItem(BaseModel):
    """Single factual claim grounded in a specific retrieved chunk."""

    statement: str = Field(..., min_length=1, description="One atomic factual claim.")
    chunk_id: str = Field(..., description="Exact chunk_id of the supporting passage.")
    exact_quote: str = Field(
        default="", description="Verbatim quote from the cited chunk supporting the statement."
    )


class GeneratorOutput(BaseModel):
    """Structured output required from GeneratorNode."""

    abstain: bool = False
    reason: str = ""
    decision: Literal["yes", "no", "maybe", ""] = ""
    claims: list[ClaimItem] = Field(default_factory=list)


class ClaimVerification(BaseModel):
    """Verification judgment for a single ClaimItem against its cited chunk."""

    claim_index: int
    chunk_id: str
    statement: str = ""
    quote_resolved: bool = False
    entailed: bool = False
    reason: str = ""


class VerifierOutput(BaseModel):
    """Structured output required from VerifierNode."""

    verifications: list[ClaimVerification] = Field(default_factory=list)
    all_supported: bool = False
    summary: str = ""


class QueryRewriteOutput(BaseModel):
    """Structured output for rewriting a search query after verification failure."""

    rewritten_query: str = Field(..., min_length=1)
    rationale: str = ""


class TelemetryRecord(BaseModel):
    """Per-call LLM latency, token usage, and estimated cost."""

    node: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class AgentResult(BaseModel):
    """Final output compatible with biomed_rag.cite, biomed_rag.metrics, and telemetry."""

    question: str
    abstained: bool
    abstain_reason: str = ""
    answer_text: str
    decision: str = ""
    claims: list[ClaimItem] = Field(default_factory=list)
    draft_claims: list[ClaimItem] = Field(default_factory=list)
    verifications: list[ClaimVerification] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    retrieved: list[dict] = Field(default_factory=list)
    retry_count: int = 0
    query_history: list[str] = Field(default_factory=list)
    trace: list[dict] = Field(default_factory=list)
    telemetry: list[TelemetryRecord] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    parse_ok: bool = True
    error: Optional[str] = None
