"""Task-specific generators — base class and concrete implementations."""

from synthetic_data_generator.generators.base import BaseGenerator
from synthetic_data_generator.generators.fact_extraction import FactExtractionGenerator

__all__ = ["BaseGenerator", "FactExtractionGenerator"]
