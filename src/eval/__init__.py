"""Phase 3: Gold dataset generation, multi-model Groq evaluation, and human alignment."""

from .human_agreement import compute_agreement, cohens_kappa
from .metrics_eval import (
    JudgeOutput,
    compute_abstention_accuracy,
    compute_retrieval_metrics,
    compute_systems_metrics,
)

__all__ = [
    "JudgeOutput",
    "cohens_kappa",
    "compute_abstention_accuracy",
    "compute_agreement",
    "compute_retrieval_metrics",
    "compute_systems_metrics",
]
