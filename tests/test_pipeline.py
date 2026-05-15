"""Tests for pipeline and generator registry."""

import pytest
from synthetic_data_generator.pipeline import list_tasks, GENERATOR_REGISTRY


class TestPipeline:
    """Tests for pipeline module."""

    def test_list_tasks(self):
        tasks = list_tasks()
        assert isinstance(tasks, list)
        assert "fact-extraction" in tasks

    def test_registry_has_fact_extraction(self):
        assert "fact-extraction" in GENERATOR_REGISTRY

    def test_registry_values_are_base_generator_subclasses(self):
        from synthetic_data_generator.generators.base import BaseGenerator
        for name, cls in GENERATOR_REGISTRY.items():
            assert issubclass(cls, BaseGenerator), f"{name} is not a BaseGenerator subclass"
