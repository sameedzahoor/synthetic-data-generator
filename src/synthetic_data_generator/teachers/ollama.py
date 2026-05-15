"""Ollama teacher model — wraps the Ollama /api/generate endpoint."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from synthetic_data_generator.utils import extract_json, ollama_generate


@dataclass
class OllamaCall:
    """Record of a single Ollama API call for provenance tracking."""

    model: str
    prompt_label: str
    temperature: float
    num_predict: int
    elapsed_seconds: float
    response_chars: int
    timestamp: float = field(default_factory=time.time)


class OllamaTeacher:
    """Wraps Ollama generate calls with logging, retry, and JSON extraction."""

    def __init__(
        self,
        model: str,
        *,
        host: str = "http://127.0.0.1:11434",
        default_temperature: float = 0.7,
        default_num_predict: int = 16384,
        timeout: int = 300,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.host = host
        self.default_temperature = default_temperature
        self.default_num_predict = default_num_predict
        self.timeout = timeout
        self.max_retries = max_retries
        self.call_log: list[OllamaCall] = []

    def generate(
        self,
        prompt: str,
        *,
        temperature: Optional[float] = None,
        num_predict: Optional[int] = None,
        label: str = "",
    ) -> str:
        """Generate text from Ollama, with retry on failure."""
        temp = temperature if temperature is not None else self.default_temperature
        np_ = num_predict if num_predict is not None else self.default_num_predict
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = ollama_generate(
                    self.model,
                    prompt,
                    host=self.host,
                    temperature=temp,
                    num_predict=np_,
                    timeout=self.timeout,
                    label=label,
                )
                self.call_log.append(
                    OllamaCall(
                        model=self.model,
                        prompt_label=label,
                        temperature=temp,
                        num_predict=np_,
                        elapsed_seconds=0.0,  # filled by ollama_generate print
                        response_chars=len(response),
                    )
                )
                return response
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    wait = 2 ** attempt
                    print(f"    Retry {attempt + 1}/{self.max_retries} after error: {exc} (waiting {wait}s)")
                    time.sleep(wait)
        raise RuntimeError(f"Ollama call failed after {self.max_retries + 1} attempts: {last_exc}")

    def generate_json(
        self,
        prompt: str,
        *,
        temperature: Optional[float] = None,
        num_predict: Optional[int] = None,
        label: str = "",
    ) -> Any:
        """Generate text and parse as JSON."""
        text = self.generate(
            prompt,
            temperature=temperature,
            num_predict=num_predict,
            label=label,
        )
        return extract_json(text)

    @property
    def total_calls(self) -> int:
        return len(self.call_log)

    def __repr__(self) -> str:
        return f"OllamaTeacher(model={self.model!r}, host={self.host!r})"
