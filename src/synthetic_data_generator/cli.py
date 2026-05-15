"""CLI entry point for synthetic-data-generator."""

from __future__ import annotations

import argparse

from synthetic_data_generator.pipeline import list_tasks, run_pipeline
from synthetic_data_generator.utils import parse_model_list


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sdg",
        description="Synthetic Data Generator — generic, config-driven framework with Evol-Instruct",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List tasks
    subparsers.add_parser("list", help="List available task types")

    # Generate
    gen_parser = subparsers.add_parser("generate", help="Generate a synthetic dataset")
    gen_parser.add_argument(
        "--task",
        required=True,
        choices=list_tasks(),
        help="Task type to generate",
    )
    gen_parser.add_argument(
        "--ollama-model",
        required=True,
        help="Comma-separated Ollama teacher model list (e.g., devstral-2:123b-cloud,qwen3-coder-next:cloud)",
    )
    gen_parser.add_argument(
        "--ollama-host",
        default="http://127.0.0.1:11434",
        help="Ollama API base URL",
    )
    gen_parser.add_argument(
        "--output-dir",
        default="output",
        help="Output directory for generated dataset",
    )
    gen_parser.add_argument(
        "--num-batches",
        type=int,
        default=20,
        help="Number of generation batches",
    )
    gen_parser.add_argument(
        "--num-examples",
        type=int,
        help="Optional hard cap on total examples",
    )
    gen_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    gen_parser.add_argument(
        "--parallel-calls",
        type=int,
        default=3,
        help="Max concurrent Ollama calls",
    )
    gen_parser.add_argument(
        "--language",
        choices=["pt-br", "en", "both"],
        default="both",
        help="Language for generated examples",
    )
    gen_parser.add_argument(
        "--shared-query-examples",
        type=int,
        default=4,
        help="Shared-query examples per batch",
    )
    gen_parser.add_argument(
        "--cases-per-chunk",
        type=int,
        default=1,
        help="Max extraction cases to keep per chunk",
    )
    gen_parser.add_argument(
        "--none-case-weight",
        type=float,
        default=0.22,
        help="Sampling weight for 'none' cases (others=1.0)",
    )
    gen_parser.add_argument(
        "--max-examples-per-batch",
        type=int,
        default=8,
        help="Max examples per document batch",
    )
    gen_parser.add_argument(
        "--disable-evol",
        action="store_true",
        default=False,
        help="Disable Evol-Instruct complexification (default: enabled)",
    )
    gen_parser.add_argument(
        "--evol-per-batch",
        type=int,
        default=2,
        help="Number of Evol-Instruct evolutions per batch",
    )
    gen_parser.add_argument(
        "--disable-dedup",
        action="store_true",
        default=False,
        help="Disable deduplication filter (default: enabled)",
    )
    gen_parser.add_argument(
        "--disable-quality",
        action="store_true",
        default=False,
        help="Disable quality filter (default: enabled)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "list":
        print("Available tasks:")
        for task in list_tasks():
            print(f"  - {task}")
        return 0

    if args.command == "generate":
        models = parse_model_list(args.ollama_model)
        enable_evol = not args.disable_evol
        enable_dedup = not args.disable_dedup
        enable_quality = not args.disable_quality

        state = run_pipeline(
            task=args.task,
            models=models,
            host=args.ollama_host,
            output_dir=args.output_dir,
            seed=args.seed,
            num_batches=args.num_batches,
            num_examples=args.num_examples,
            parallel_calls=args.parallel_calls,
            language=args.language,
            shared_query_examples=args.shared_query_examples,
            cases_per_chunk=args.cases_per_chunk,
            none_case_weight=args.none_case_weight,
            max_examples_per_batch=args.max_examples_per_batch,
            enable_evol=enable_evol,
            evol_per_batch=args.evol_per_batch,
            enable_dedup=enable_dedup,
            enable_quality=enable_quality,
        )
        print(f"\nDone. Generated {state.get('examples_generated', 0)} examples.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
