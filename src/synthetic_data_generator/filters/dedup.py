"""Deduplication filter — removes exact and near-duplicate examples."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass
class DedupStats:
    """Statistics from deduplication pass."""

    input_count: int = 0
    exact_duplicates_removed: int = 0
    near_duplicates_removed: int = 0
    output_count: int = 0


class DedupFilter:
    """Filter out exact and near-duplicate training examples.

    Uses content hashing for exact dedup and character n-gram Jaccard
    similarity for near-dedup (no external embedding model required).
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.85,
        ngram_size: int = 5,
        key_fields: tuple[str, ...] = ("question", "answer"),
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.ngram_size = ngram_size
        self.key_fields = key_fields
        self._seen_hashes: set[str] = set()
        self._ngram_index: dict[str, list[int]] = defaultdict(list)
        self._examples: list[dict[str, Any]] = []
        self.stats = DedupStats()

    def _content_key(self, example: dict[str, Any]) -> str:
        """Build a content string from the key fields for hashing."""
        parts = []
        for f in self.key_fields:
            val = example.get(f, "")
            if isinstance(val, str):
                parts.append(val)
            elif isinstance(val, list):
                # For messages format: concatenate all content
                for msg in val:
                    if isinstance(msg, dict):
                        parts.append(msg.get("content", ""))
            else:
                parts.append(str(val))
        return " ".join(parts).lower().strip()

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _ngrams(self, text: str) -> set[str]:
        """Generate character n-grams from text."""
        text = text.lower().strip()
        if len(text) < self.ngram_size:
            return {text}
        return {text[i:i + self.ngram_size] for i in range(len(text) - self.ngram_size + 1)}

    def _jaccard_similarity(self, a: set[str], b: set[str]) -> float:
        """Compute Jaccard similarity between two sets."""
        if not a or not b:
            return 0.0
        intersection = len(a & b)
        union = len(a | b)
        return intersection / union if union > 0 else 0.0

    def is_duplicate(self, example: dict[str, Any]) -> bool:
        """Check if an example is a duplicate of a previously seen example."""
        key = self._content_key(example)

        # Exact dedup
        h = self._hash(key)
        if h in self._seen_hashes:
            return True

        # Near dedup via n-gram Jaccard
        ngrams = self._ngrams(key)
        for existing_idx in range(len(self._examples)):
            existing_key = self._content_key(self._examples[existing_idx])
            existing_ngrams = self._ngrams(existing_key)
            sim = self._jaccard_similarity(ngrams, existing_ngrams)
            if sim >= self.similarity_threshold:
                return True

        return False

    def add(self, example: dict[str, Any]) -> bool:
        """Add an example if it's not a duplicate. Returns True if added."""
        key = self._content_key(example)
        h = self._hash(key)

        if h in self._seen_hashes:
            self.stats.exact_duplicates_removed += 1
            return False

        ngrams = self._ngrams(key)
        for existing_idx in range(len(self._examples)):
            existing_key = self._content_key(self._examples[existing_idx])
            existing_ngrams = self._ngrams(existing_key)
            sim = self._jaccard_similarity(ngrams, existing_ngrams)
            if sim >= self.similarity_threshold:
                self.stats.near_duplicates_removed += 1
                return False

        self._seen_hashes.add(h)
        self._examples.append(example)
        return True

    def filter_batch(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter a batch of examples, removing duplicates."""
        self.stats.input_count += len(examples)
        result = []
        for ex in examples:
            if self.add(ex):
                result.append(ex)
        self.stats.output_count = len(result)
        return result

    def reset(self) -> None:
        """Reset the filter state."""
        self._seen_hashes.clear()
        self._ngram_index.clear()
        self._examples.clear()
        self.stats = DedupStats()
