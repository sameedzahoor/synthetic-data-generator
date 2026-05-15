"""Quality filter — score and filter generated examples by quality heuristics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QualityScore:
    """Quality assessment for a single example."""

    score: float  # 0.0 to 1.0
    reasons: list[str] = field(default_factory=list)
    passed: bool = True


class QualityFilter:
    """Filter generated examples based on quality heuristics.

    Checks:
    - Minimum answer length (too short = likely low quality)
    - Maximum answer length (too long = likely rambling)
    - Repetition detection (repeated phrases)
    - Hallucination markers (common LLM artifacts)
    - Required citation format (for extraction tasks)
    """

    def __init__(
        self,
        *,
        min_answer_length: int = 10,
        max_answer_length: int = 8000,
        max_repetition_ratio: float = 0.3,
        min_score: float = 0.3,
        require_citations: bool = False,
        citation_pattern: str = r"\[.+?,\s*\d+\]",
    ) -> None:
        self.min_answer_length = min_answer_length
        self.max_answer_length = max_answer_length
        self.max_repetition_ratio = max_repetition_ratio
        self.min_score = min_score
        self.require_citations = require_citations
        self.citation_pattern = citation_pattern
        self._stats: dict[str, int] = {}

    def score(self, example: dict[str, Any]) -> QualityScore:
        """Score a single example and determine if it passes quality checks."""
        reasons: list[str] = []
        score = 1.0

        # Extract answer text
        answer = self._get_answer(example)
        question = self._get_question(example)

        # Length checks
        if len(answer) < self.min_answer_length:
            score -= 0.4
            reasons.append(f"answer too short ({len(answer)} chars)")
        if len(answer) > self.max_answer_length:
            score -= 0.2
            reasons.append(f"answer too long ({len(answer)} chars)")

        # Repetition check
        rep_ratio = self._repetition_ratio(answer)
        if rep_ratio > self.max_repetition_ratio:
            score -= 0.3
            reasons.append(f"high repetition ratio ({rep_ratio:.2f})")

        # Hallucination markers
        halluc_markers = self._check_hallucination_markers(answer)
        if halluc_markers:
            score -= 0.2
            reasons.append(f"hallucination markers: {', '.join(halluc_markers[:3])}")

        # Citation check (for extraction tasks)
        if self.require_citations:
            has_citations = bool(re.search(self.citation_pattern, answer))
            if not has_citations and "No relevant information found" not in answer:
                score -= 0.3
                reasons.append("missing required citations")

        # Question quality
        if len(question) < 5:
            score -= 0.3
            reasons.append("question too short")

        score = max(0.0, min(1.0, score))
        passed = score >= self.min_score

        return QualityScore(score=score, reasons=reasons, passed=passed)

    def filter_batch(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter a batch, keeping only examples that pass quality checks."""
        result = []
        for ex in examples:
            qs = self.score(ex)
            if qs.passed:
                result.append(ex)
            else:
                reason_key = qs.reasons[0] if qs.reasons else "unknown"
                self._stats[reason_key] = self._stats.get(reason_key, 0) + 1
        return result

    def _get_answer(self, example: dict[str, Any]) -> str:
        """Extract answer text from various example formats."""
        if "answer" in example:
            return str(example["answer"])
        if "assistant_response" in example:
            return str(example["assistant_response"])
        if "messages" in example:
            for msg in example["messages"]:
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    return str(msg.get("content", ""))
        return ""

    def _get_question(self, example: dict[str, Any]) -> str:
        """Extract question text from various example formats."""
        if "question" in example:
            return str(example["question"])
        if "messages" in example:
            for msg in example["messages"]:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    content = str(msg.get("content", ""))
                    # Extract question from user message
                    if content.startswith("Question:"):
                        return content.split("\n", 1)[0].replace("Question:", "").strip()
                    return content
        return ""

    def _repetition_ratio(self, text: str) -> float:
        """Detect repetition by checking for repeated 5-word sequences."""
        words = text.lower().split()
        if len(words) < 10:
            return 0.0
        n = 5
        ngrams = [" ".join(words[i: i + n]) for i in range(len(words) - n + 1)]
        if not ngrams:
            return 0.0
        unique = len(set(ngrams))
        total = len(ngrams)
        return 1.0 - (unique / total)

    def _check_hallucination_markers(self, text: str) -> list[str]:
        """Check for common LLM hallucination markers."""
        markers = []
        lower = text.lower()
        hallucination_phrases = [
            "as an ai",
            "i don't have access to",
            "i cannot verify",
            "note: this information may not be",
            "please consult",
            "i'm not able to",
            "as of my knowledge cutoff",
        ]
        for phrase in hallucination_phrases:
            if phrase in lower:
                markers.append(phrase)
        return markers

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    def reset_stats(self) -> None:
        self._stats.clear()
