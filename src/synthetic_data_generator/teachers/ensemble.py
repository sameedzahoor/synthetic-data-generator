"""Multi-teacher ensemble — rotates across multiple Ollama models to reduce style homogenization."""

from __future__ import annotations

import random
from typing import Any, Optional

from synthetic_data_generator.teachers.ollama import OllamaTeacher


class TeacherEnsemble:
    """Manages multiple teacher models and rotates across them.

    Rotation strategies:
    - "round_robin": Cycle through models in order
    - "random": Pick a random model each time
    - "weighted": Pick based on configurable weights
    """

    def __init__(
        self,
        models: list[str],
        *,
        host: str = "http://127.0.0.1:11434",
        strategy: str = "round_robin",
        weights: Optional[list[float]] = None,
        default_temperature: float = 0.7,
        default_num_predict: int = 16384,
        timeout: int = 300,
        max_retries: int = 2,
    ) -> None:
        if not models:
            raise ValueError("At least one model is required")
        self.teachers = [
            OllamaTeacher(
                model=m,
                host=host,
                default_temperature=default_temperature,
                default_num_predict=default_num_predict,
                timeout=timeout,
                max_retries=max_retries,
            )
            for m in models
        ]
        self.strategy = strategy
        self.weights = weights or [1.0] * len(models)
        if len(self.weights) != len(models):
            raise ValueError("weights length must match models length")
        self._cursor = 0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> TeacherEnsemble:
        """Create an ensemble from a config dict."""
        return cls(
            models=config.get("models", []),
            host=config.get("host", "http://127.0.0.1:11434"),
            strategy=config.get("strategy", "round_robin"),
            weights=config.get("weights"),
            default_temperature=config.get("temperature", 0.7),
            default_num_predict=config.get("num_predict", 16384),
            timeout=config.get("timeout", 300),
            max_retries=config.get("max_retries", 2),
        )

    def next_teacher(self) -> OllamaTeacher:
        """Select the next teacher based on the rotation strategy."""
        if self.strategy == "round_robin":
            teacher = self.teachers[self._cursor % len(self.teachers)]
            self._cursor += 1
            return teacher
        elif self.strategy == "random":
            return random.choice(self.teachers)
        elif self.strategy == "weighted":
            return random.choices(self.teachers, weights=self.weights, k=1)[0]
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def teacher_for_index(self, index: int) -> OllamaTeacher:
        """Get teacher for a specific batch/chunk index (deterministic rotation)."""
        return self.teachers[index % len(self.teachers)]

    @property
    def model_names(self) -> list[str]:
        return [t.model for t in self.teachers]

    @property
    def total_calls(self) -> int:
        return sum(t.total_calls for t in self.teachers)

    def __len__(self) -> int:
        return len(self.teachers)

    def __repr__(self) -> str:
        return f"TeacherEnsemble(models={self.model_names}, strategy={self.strategy!r})"
