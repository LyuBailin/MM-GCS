from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import logging
import os
import time

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CrossEncoderRerankResult:
    """Result of a rerank call."""

    scores: List[float]
    took_ms: int
    model_name: str
    disabled_reason: Optional[str] = None


def _minmax_normalize(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    vmin = float(min(values))
    vmax = float(max(values))
    if vmax <= vmin:
        return [0.0 for _ in values]
    return [(float(v) - vmin) / (vmax - vmin) for v in values]


class CrossEncoderReranker:
    """Cross-Encoder reranker wrapper (optional dependency).

    Notes:
    - This class is designed to fail open: if sentence-transformers/model is not
      available, it returns a disabled result and callers should fall back to
      their existing ranking.
    - The actual model download happens on first successful construction; callers
      should keep the reranker instance on the engine to reuse it.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        device: Optional[str] = None,
        max_length: Optional[int] = None,
        batch_size: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ):
        self.model_name = model_name or os.getenv("RAG_RERANK_MODEL_NAME", "BAAI/bge-reranker-v2-m3")
        self.device = device or os.getenv("RAG_RERANK_DEVICE")  # optional override
        self.max_length = max_length or int(os.getenv("RAG_RERANK_MAX_LENGTH", "512"))
        self.batch_size = batch_size or int(os.getenv("RAG_RERANK_BATCH_SIZE", "32"))
        self.timeout_s = float(timeout_s) if timeout_s is not None else float(os.getenv("RAG_RERANK_TIMEOUT_S", "30"))

        self._model = None
        self._disabled_reason: Optional[str] = None

        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            t0 = time.time()
            kwargs: Dict[str, Any] = {"max_length": self.max_length}
            if self.device:
                kwargs["device"] = self.device
            self._model = CrossEncoder(self.model_name, **kwargs)
            took_ms = int((time.time() - t0) * 1000)
            logger.info("CrossEncoder loaded: model=%s device=%s max_length=%s load_ms=%s", self.model_name, self.device, self.max_length, took_ms)
        except Exception as e:
            self._model = None
            self._disabled_reason = f"CrossEncoder unavailable: {e}"
            logger.warning("CrossEncoder reranker disabled: %s", self._disabled_reason)

    @property
    def is_enabled(self) -> bool:
        return self._model is not None

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def score(self, pairs: List[Tuple[str, str]]) -> CrossEncoderRerankResult:
        """Score (query, doc) pairs.

        Returns:
            CrossEncoderRerankResult with raw scores (not normalized).
        """
        if not self.is_enabled:
            return CrossEncoderRerankResult(
                scores=[0.0 for _ in pairs],
                took_ms=0,
                model_name=self.model_name,
                disabled_reason=self._disabled_reason or "disabled",
            )

        t0 = time.time()
        try:
            # sentence-transformers CrossEncoder.predict supports batch_size
            scores = self._model.predict(pairs, batch_size=self.batch_size)  # type: ignore[attr-defined]
            # ensure python floats
            scores_list = [float(s) for s in np.array(scores).reshape(-1).tolist()]
            return CrossEncoderRerankResult(
                scores=scores_list,
                took_ms=int((time.time() - t0) * 1000),
                model_name=self.model_name,
            )
        except Exception as e:
            logger.warning("CrossEncoder scoring failed: %s", e)
            return CrossEncoderRerankResult(
                scores=[0.0 for _ in pairs],
                took_ms=int((time.time() - t0) * 1000),
                model_name=self.model_name,
                disabled_reason=str(e),
            )

    def rerank(
        self,
        *,
        query_text: str,
        doc_texts: List[str],
        normalize: bool = True,
    ) -> Tuple[List[float], CrossEncoderRerankResult]:
        pairs = [(query_text, d) for d in doc_texts]
        result = self.score(pairs)
        scores = result.scores
        if normalize:
            scores = _minmax_normalize(scores)
        return scores, result

