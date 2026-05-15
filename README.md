# Synthetic Data Generator

A generic, config-driven framework for generating high-quality synthetic datasets using Ollama LLMs. Built with **Evol-Instruct** at its core to progressively complexify training examples and prevent student model overfitting.

## Architecture

```
synthetic-data-generator/
├── src/synthetic_data_generator/
│   ├── teachers/        # Ollama integration, multi-teacher ensembling
│   ├── generators/      # Task-specific generators (fact extraction, QA, DPO, etc.)
│   ├── transforms/      # Evol-Instruct, paraphrasing, augmentation
│   ├── filters/         # Deduplication, quality scoring, coverage tracking
│   └── pipeline.py      # Orchestrates generation → transform → filter → output
├── config/
│   └── tasks/           # YAML task configs (fact_extraction.yaml, etc.)
└── scripts/
    └── generate.py      # CLI entry point
```

## Quick Start

```bash
# Install
pip install -e .

# Generate fact extraction dataset
sdg generate --config config/tasks/fact_extraction.yaml

# Or use CLI directly
python -m synthetic_data_generator generate --task fact-extraction --ollama-model devstral-2:123b-cloud
```

## Key Features

- **Evol-Instruct**: Progressive complexification (broaden, deepen, constrain, simplify) to prevent overfitting
- **Multi-Teacher Ensembling**: Rotate across multiple Ollama models to reduce style homogenization
- **Quality Filtering Pipeline**: Deduplication, hallucination detection, coverage balancing
- **Config-Driven**: Define tasks, domains, and generation params in YAML
- **Checkpoint & Resume**: Fault-tolerant generation with automatic resume
- **Ollama-Native**: First-class Ollama support with configurable hosts and models

## Task Types

| Task | Description |
|------|-------------|
| `fact-extraction` | Per-chunk fact extraction with complete/partial/ambiguous/none cases |
| `qa` | Question-answer pairs from documents |
| `dpo` | Preference pairs for DPO alignment training |
| `custom` | Define your own via YAML config |

## Design Principles

1. **Generic core** — generators, filters, and transforms are pluggable
2. **Evol-Instruct first** — every task supports progressive complexification
3. **Quality gates** — generated examples pass through filters before output
4. **Reproducible** — seed control, checkpointing, manifest tracking
5. **Compatible output** — produces `train.jsonl`/`valid.jsonl` ready for training