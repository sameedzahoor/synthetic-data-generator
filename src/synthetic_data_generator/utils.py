"""Shared utilities: JSON extraction, text helpers, checkpoint I/O."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict

import requests


def ollama_generate(
    model: str,
    prompt: str,
    *,
    host: str = "http://127.0.0.1:11434",
    temperature: float = 0.7,
    timeout: int = 300,
    num_predict: int = 16384,
    label: str = "",
) -> str:
    """Call Ollama's /api/generate endpoint and return the response text."""
    url = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    tag = f" [{label}]" if label else ""
    print(f"    -> Calling Ollama ({model}){tag}...", end="", flush=True)
    t0 = time.time()
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    elapsed = time.time() - t0
    response = resp.json().get("response", "")
    print(f" done ({elapsed:.1f}s, {len(response)} chars)")
    return response


def extract_json(text: str) -> Any:
    """Extract JSON from LLM response, handling markdown fences and control chars."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        start = 1
        end = len(lines)
        for i in range(1, len(lines)):
            if lines[i].strip() == "```":
                end = i
                break
        text = "\n".join(lines[start:end])
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # LLMs often produce unescaped control chars inside strings.
        def _fix_string_internals(m: re.Match) -> str:
            inner = m.group(0)
            inner = inner.replace("\t", "\\t")
            inner = inner.replace("\r", "\\r")
            inner = inner[0] + inner[1:-1].replace("\n", "\\n") + inner[-1]
            return inner

        fixed = re.sub(r'"(?:[^"\\]|\\.)*"', _fix_string_internals, text, flags=re.DOTALL)
        return json.loads(fixed)


def word_count(text: str) -> int:
    """Count words in text (simple whitespace split)."""
    return len(text.split())


def load_checkpoint(path: Path) -> Dict[str, Any]:
    """Load a generation checkpoint from disk."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    """Persist generation checkpoint to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def parse_model_list(value: str) -> list[str]:
    """Parse a comma-separated Ollama model list, preserving order and deduplicating."""
    models = [part.strip() for part in value.split(",") if part.strip()]
    if not models:
        raise ValueError("Must include at least one model tag")
    return list(dict.fromkeys(models))


def strip_leading_greeting(text: str) -> str:
    """Remove a short first paragraph that looks like a greeting/preamble."""
    stripped = text.lstrip()
    if not stripped:
        return text
    if "\n\n" in stripped:
        first_para, rest = stripped.split("\n\n", 1)
    else:
        lines = stripped.split("\n", 1)
        first_para = lines[0]
        rest = lines[1] if len(lines) > 1 else ""
    if len(first_para) > 220:
        return text
    markers = (
        "olá", "ola,", "hello", "hi,", "hey,", "bom dia", "boa tarde", "boa noite",
        "thanks", "thank you", "obrigad", "como posso ajudar", "happy to help",
        "here is", "sure —", "sure,", "claro!", "com certeza", "a seguir",
        "below is", "i'd be happy", "com base no contexto", "com base nos documentos",
    )
    if any(m in first_para.lower() for m in markers):
        return rest.lstrip() if rest else text
    return text
