"""Groq structured output wrapper with tenacity 429 retry, latency, token, and USD cost telemetry."""

import os
import time
from pathlib import Path
from typing import Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from biomed_rag.cite import _extract_json

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from .schemas import TelemetryRecord

T = TypeVar("T", bound=BaseModel)

# Groq late-2026 production/preview per-1M token pricing (USD)
GROQ_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "qwen/qwen3.8-27b": (0.80, 4.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD cost from Groq per-1M token rates."""
    in_rate, out_rate = GROQ_PRICING_USD_PER_1M.get(model, (0.15, 0.60))
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True for HTTP 429 / Groq rate-limit exceptions."""
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg or "too many requests" in msg


def _extract_token_usage(raw_msg) -> tuple[int, int]:
    """Extract (prompt_tokens, completion_tokens) from LangChain AIMessage metadata."""
    if raw_msg is None:
        return 0, 0
    usage = getattr(raw_msg, "usage_metadata", None) or {}
    if usage:
        p = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        c = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if p or c:
            return p, c
    resp_meta = getattr(raw_msg, "response_metadata", None) or {}
    tok_usage = resp_meta.get("token_usage") or {}
    return (
        int(tok_usage.get("prompt_tokens") or 0),
        int(tok_usage.get("completion_tokens") or 0),
    )


class GroqStructuredCaller:
    """Wraps ChatGroq.with_structured_output(PydanticSchema) with 429 retries and telemetry."""

    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.0,
        api_key: Optional[str] = None,
        max_retries: int = 2,
    ):
        from langchain_groq import ChatGroq

        self.model = model
        self.name = f"groq:{model}"
        self.temperature = temperature
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY is required for GroqStructuredCaller.")
        self.llm = ChatGroq(
            model=model,
            temperature=temperature,
            api_key=key,
            max_retries=max_retries,
        )

    @retry(
        retry=retry_if_exception(_is_rate_limit_error),
        wait=wait_random_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _invoke_with_retry(self, structured_runnable, prompt: str):
        return structured_runnable.invoke(prompt)

    def invoke_structured(
        self, prompt: str, schema: Type[T], node: str = "llm"
    ) -> tuple[Optional[T], TelemetryRecord]:
        """Invoke ChatGroq with .with_structured_output(schema, method='json_mode', include_raw=True)."""
        if "json" not in prompt.lower():
            prompt = f"{prompt.rstrip()}\n\nRespond with valid JSON."
        structured = self.llm.with_structured_output(
            schema, method="json_mode", include_raw=True
        )
        t0 = time.perf_counter()
        result = self._invoke_with_retry(structured, prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed = result.get("parsed") if isinstance(result, dict) else result
        raw_msg = result.get("raw") if isinstance(result, dict) else None
        if parsed is None and raw_msg is not None:
            obj = _extract_json(getattr(raw_msg, "content", "") or "")
            if obj is not None:
                try:
                    parsed = schema.model_validate(obj)
                except ValidationError:
                    parsed = None
        prompt_tokens, completion_tokens = _extract_token_usage(raw_msg)
        cost = estimate_cost_usd(self.model, prompt_tokens, completion_tokens)
        telemetry = TelemetryRecord(
            node=node,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=round(cost, 8),
        )
        return parsed, telemetry
