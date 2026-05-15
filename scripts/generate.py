#!/usr/bin/env python3
"""Convenience CLI entry point for synthetic-data-generator.

Usage:
    python scripts/generate.py list
    python scripts/generate.py generate --task fact-extraction --ollama-model devstral-2:123b-cloud
"""

from synthetic_data_generator.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
