"""Base generator — abstract interface for all task-specific generators."""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from synthetic_data_generator.teachers.ensemble import TeacherEnsemble
from synthetic_data_generator.filters.coverage import CoverageTracker
from synthetic_data_generator.filters.dedup import DedupFilter
from synthetic_data_generator.filters.quality import QualityFilter
from synthetic_data_generator.utils import load_checkpoint, save_checkpoint


class BaseGenerator(ABC):
    """Abstract base class for synthetic data generators.

    Subclasses must implement:
    - generate_batch(): Generate one batch of examples
    - build_parser_args(): Add task-specific CLI args

    The base class handles:
    - Checkpoint/resume
    - Train/valid splitting
    - Manifest writing
    - Filter pipeline (dedup, quality, coverage)
    """

    def __init__(
        self,
        *,
        name: str,
        teacher: TeacherEnsemble,
        output_dir: Path,
        seed: int = 42,
        num_examples: Optional[int] = None,
        num_batches: int = 20,
        parallel_calls: int = 3,
        enable_dedup: bool = True,
        enable_quality: bool = True,
        enable_coverage: bool = True,
        dedup_similarity_threshold: float = 0.85,
        quality_min_score: float = 0.3,
    ) -> None:
        self.name = name
        self.teacher = teacher
        self.output_dir = output_dir
        self.seed = seed
        self.num_examples = num_examples
        self.num_batches = num_batches
        self.parallel_calls = parallel_calls

        # Filters
        self.dedup_filter = DedupFilter(similarity_threshold=dedup_similarity_threshold) if enable_dedup else None
        self.quality_filter = QualityFilter(min_score=quality_min_score) if enable_quality else None
        self.coverage_tracker = CoverageTracker() if enable_coverage else None

        random.seed(seed)

    @abstractmethod
    def generate_batch(self, batch_idx: int) -> list[dict[str, Any]]:
        """Generate one batch of training examples.

        Returns a list of example dicts. Each must have at minimum:
        - "messages" key (chat format) or "question"/"answer" keys
        - "metadata" key with generation provenance
        """
        ...

    def get_checkpoint_path(self) -> Path:
        return self.output_dir / "checkpoint.json"

    def load_state(self) -> dict[str, Any]:
        return load_checkpoint(self.get_checkpoint_path())

    def save_state(self, state: dict[str, Any]) -> None:
        save_checkpoint(self.get_checkpoint_path(), state)

    def apply_filters(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply the configured filter pipeline to a batch of examples."""
        result = examples
        if self.dedup_filter is not None:
            result = self.dedup_filter.filter_batch(result)
        if self.quality_filter is not None:
            result = self.quality_filter.filter_batch(result)
        if self.coverage_tracker is not None:
            self.coverage_tracker.record_batch(result)
        return result

    def run(self) -> dict[str, Any]:
        """Execute the full generation pipeline with checkpoint/resume."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = self.output_dir / "raw_generated.jsonl"

        state = self.load_state()
        if not state:
            state = {
                "completed_batches": 0,
                "examples_generated": 0,
                "failed_batches": 0,
            }
            if raw_path.exists():
                raw_path.unlink()

        start_batch = state["completed_batches"]
        print(f"Starting {self.name} generation: batch {start_batch + 1} → {self.num_batches}")
        print(f"  Teacher models: {', '.join(self.teacher.model_names)}")
        print(f"  Output: {self.output_dir}")

        for batch_idx in range(start_batch, self.num_batches):
            if self.num_examples is not None and state["examples_generated"] >= self.num_examples:
                break

            try:
                raw_examples = self.generate_batch(batch_idx)
                filtered = self.apply_filters(raw_examples)
            except Exception as exc:
                print(f"  [Batch {batch_idx + 1}] FAILED: {exc}")
                state["failed_batches"] += 1
                self.save_state(state)
                continue

            if not filtered:
                print(f"  [Batch {batch_idx + 1}] No examples after filtering, skipping.")
                self.save_state(state)
                continue

            # Append to raw JSONL
            with open(raw_path, "a", encoding="utf-8") as f:
                for ex in filtered:
                    if self.num_examples is not None and state["examples_generated"] >= self.num_examples:
                        break
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    state["examples_generated"] += 1

            state["completed_batches"] = batch_idx + 1
            self.save_state(state)
            print(f"  [Batch {batch_idx + 1}] {len(filtered)} examples (total: {state['examples_generated']})")

        print(f"\nGeneration complete: {state['examples_generated']} examples")
        self.finalize_dataset(state["examples_generated"])

        if self.coverage_tracker is not None:
            self.coverage_tracker.print_report()

        return state

    def finalize_dataset(self, total_examples: int, train_split: float = 0.9) -> None:
        """Split raw JSONL into train/valid, write manifest."""
        raw_path = self.output_dir / "raw_generated.jsonl"
        if not raw_path.exists():
            print("No raw_generated.jsonl found to finalize.")
            return

        with open(raw_path, "r", encoding="utf-8") as f:
            examples = [json.loads(line) for line in f if line.strip()]

        rng = random.Random(self.seed)
        rng.shuffle(examples)

        split_idx = max(1, int(len(examples) * train_split))
        train_examples = examples[:split_idx]
        valid_examples = examples[split_idx:]
        if not valid_examples and len(train_examples) > 1:
            valid_examples = [train_examples.pop()]

        for name, rows in (("train.jsonl", train_examples), ("valid.jsonl", valid_examples)):
            with open(self.output_dir / name, "w", encoding="utf-8") as f:
                for ex in rows:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        # Build category counts from metadata
        category_counts: dict[str, int] = {}
        for ex in examples:
            cat = ex.get("metadata", {}).get("category", "unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1

        manifest = {
            "dataset_format": "chat",
            "task": self.name,
            "total_examples": len(examples),
            "train_examples": len(train_examples),
            "valid_examples": len(valid_examples),
            "train_split": train_split,
            "seed": self.seed,
            "composition": category_counts,
            "teacher_models": self.teacher.model_names,
        }
        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print(f"\nDataset finalized:")
        print(f"  Train: {len(train_examples)} -> {self.output_dir / 'train.jsonl'}")
        print(f"  Valid: {len(valid_examples)} -> {self.output_dir / 'valid.jsonl'}")
        print(f"  Manifest: {self.output_dir / 'manifest.json'}")
