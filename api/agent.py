from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel


class EnhancedReport(BaseModel):
    """Lightweight report object for downstream integration/tests.

    This is intentionally minimal: it surfaces the staged TNM result and
    confidence derived from an upstream RAG report.
    """

    patient_id: str
    t_stage: str
    n_stage: str
    m_stage: str
    confidence: float = 0.0
    reasoning: Optional[str] = None
    extra: Dict[str, Any] = {}


def generate_enhanced_report(req: Any) -> EnhancedReport:
    """Generate a minimal enhanced report from a request containing a RAG report.

    Expected shape (duck-typed):
    - req.patient_id
    - req.rag_report.recommendation (dict)
    - req.rag_report.confidence (float)
    - req.rag_report.rag_reasoning (str, optional)
    """
    rag_report = getattr(req, "rag_report", None)
    recommendation = getattr(rag_report, "recommendation", {}) or {}

    t = recommendation.get("recommended_t_stage", "TBD") or "TBD"
    n = recommendation.get("recommended_n_stage", "N0") or "N0"
    m = recommendation.get("recommended_m_stage", "M0") or "M0"

    return EnhancedReport(
        patient_id=str(getattr(req, "patient_id", "")),
        t_stage=str(t),
        n_stage=str(n),
        m_stage=str(m),
        confidence=float(getattr(rag_report, "confidence", 0.0) or 0.0),
        reasoning=str(getattr(rag_report, "rag_reasoning", "") or ""),
        extra={"recommendation": recommendation},
    )

