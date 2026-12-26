"""End-to-end Retrieval-Augmented Generation (RAG) orchestrator."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from docsearch.hybrid.rrf import HybridRetriever
from docsearch.rag.citations import Citation, verify_citations
from docsearch.rag.ollama_client import OllamaClient
from docsearch.rag.prompt import SYSTEM_PROMPT, build_grounded_prompt
from docsearch.rag.security import sanitize_user_query
from docsearch.rag.synthesizer import synthesize_extractive_answer

logger = logging.getLogger(__name__)


@dataclass
class RAGAnswer:
    question: str
    answer: str
    mode: str  # "ollama_llm" | "extractive_fallback" | "insufficient_context"
    model: str | None
    citations: list[Citation] = field(default_factory=list)
    invalid_citation_markers: list[str] = field(default_factory=list)
    retrieved_count: int = 0
    prompt_injection_flagged: int = 0
    latency_ms: float = 0.0
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["citations"] = [c.to_dict() for c in self.citations]
        return payload


class RAGPipeline:
    """Runs query sanitization → hybrid retrieval → prompt framing → generation → citation checks."""

    def __init__(
        self,
        retriever: HybridRetriever,
        ollama: OllamaClient,
        max_context_chars: int = 9000,
        top_k: int = 6,
        min_relevance_score: float = 0.01,
    ) -> None:
        self.retriever = retriever
        self.ollama = ollama
        self.max_context_chars = max_context_chars
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score

    def answer(
        self,
        question: str,
        version: str | None = None,
        category: str | None = None,
        top_k: int | None = None,
        use_llm: bool = True,
    ) -> RAGAnswer:
        t0 = time.perf_counter()
        clean_q = sanitize_user_query(question)
        if not clean_q:
            return RAGAnswer(
                question="",
                answer="Please enter a non-empty documentation question.",
                mode="insufficient_context",
                model=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        k = top_k or self.top_k
        hits = self.retriever.search(
            query=clean_q,
            top_k=k,
            version=version if version and version != "all" else None,
            category=category if category and category != "all" else None,
        )
        qualified = [h.to_dict() for h in hits if h.score >= self.min_relevance_score]

        if not qualified:
            return RAGAnswer(
                question=clean_q,
                answer=(
                    "I could not find sufficiently relevant documentation sections to answer "
                    "this question reliably. Try rephrasing or widening the Python version filter."
                ),
                mode="insufficient_context",
                model=None,
                retrieved_count=len(hits),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        prompt, included, flagged_count = build_grounded_prompt(
            clean_q,
            qualified,
            max_context_chars=self.max_context_chars,
        )

        warning: str | None = None
        if flagged_count > 0:
            warning = (
                f"Sanitized {flagged_count} instruction-like fragment(s) inside retrieved documentation."
            )

        mode = "extractive_fallback"
        model_used: str | None = None
        answer_text = ""

        if use_llm and self.ollama.is_available():
            try:
                answer_text = self.ollama.generate(prompt=prompt, system=SYSTEM_PROMPT)
                mode = "ollama_llm"
                model_used = self.ollama.model
            except Exception as exc:
                logger.warning("Ollama generation failed (%s); falling back to grounded extractive summary", exc)
                warning = (
                    (warning + " " if warning else "")
                    + f"Ollama request failed ({type(exc).__name__}); showing grounded extractive summary."
                )

        if not answer_text:
            answer_text = synthesize_extractive_answer(clean_q, included)
            mode = "extractive_fallback"
            model_used = None

        citations, invalid_markers = verify_citations(answer_text, included)
        if invalid_markers:
            warning = (
                (warning + " " if warning else "")
                + f"Removed/flagged unverifiable citation marker(s): {', '.join(invalid_markers)}."
            )

        return RAGAnswer(
            question=clean_q,
            answer=answer_text,
            mode=mode,
            model=model_used,
            citations=citations,
            invalid_citation_markers=invalid_markers,
            retrieved_count=len(qualified),
            prompt_injection_flagged=flagged_count,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            warning=warning,
        )
