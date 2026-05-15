"""Pipeline — orchestrates generation → transform → filter → output."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from synthetic_data_generator.generators.base import BaseGenerator
from synthetic_data_generator.generators.fact_extraction import FactExtractionGenerator
from synthetic_data_generator.teachers.ensemble import TeacherEnsemble


# Registry of available generators
GENERATOR_REGISTRY: dict[str, type[BaseGenerator]] = {
    "fact-extraction": FactExtractionGenerator,
}


def list_tasks() -> list[str]:
    """List available task types."""
    return list(GENERATOR_REGISTRY.keys())


def create_generator(
    task: str,
    *,
    teacher: TeacherEnsemble,
    output_dir: Path,
    **kwargs: Any,
) -> BaseGenerator:
    """Create a generator instance by task name.

    Args:
        task: Task type name (e.g., "fact-extraction")
        teacher: Teacher ensemble to use
        output_dir: Where to write generated data
        **kwargs: Task-specific arguments passed to the generator

    Returns:
        Configured generator instance
    """
    if task not in GENERATOR_REGISTRY:
        available = ", ".join(GENERATOR_REGISTRY.keys())
        raise ValueError(f"Unknown task: {task!r}. Available: {available}")

    cls = GENERATOR_REGISTRY[task]
    return cls(teacher=teacher, output_dir=output_dir, **kwargs)


def run_pipeline(
    task: str,
    *,
    models: list[str],
    host: str = "http://127.0.0.1:11434",
    output_dir: str = "output",
    seed: int = 42,
    num_batches: int = 20,
    num_examples: Optional[int] = None,
    parallel_calls: int = 3,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the full generation pipeline.

    This is the main entry point for programmatic usage.

    Args:
        task: Task type (e.g., "fact-extraction")
        models: List of Ollama model tags for the teacher ensemble
        host: Ollama API host
        output_dir: Output directory path
        seed: Random seed
        num_batches: Number of generation batches
        num_examples: Optional hard cap on total examples
        parallel_calls: Max concurrent Ollama calls
        **kwargs: Task-specific arguments

    Returns:
        Final generation state dict
    """
    teacher = TeacherEnsemble(models=models, host=host)
    out_path = Path(output_dir)

    generator = create_generator(
        task,
        teacher=teacher,
        output_dir=out_path,
        seed=seed,
        num_batches=num_batches,
        num_examples=num_examples,
        parallel_calls=parallel_calls,
        **kwargs,
    )

    return generator.run()
