"""Tests for Evol-Instruct transform."""

from unittest.mock import MagicMock
from synthetic_data_generator.transforms.evol_instruct import EvolInstruct, EvolMethod


class TestEvolMethod:
    """Tests for EvolMethod enum."""

    def test_all_methods(self):
        assert EvolMethod.BROADEN.value == "broaden"
        assert EvolMethod.DEEPEN.value == "deepen"
        assert EvolMethod.CONSTRAIN.value == "constrain"
        assert EvolMethod.SIMPLIFY.value == "simplify"

    def test_method_count(self):
        assert len(EvolMethod) == 4


class TestEvolInstruct:
    """Tests for EvolInstruct class (mocked teacher)."""

    def _make_mock_teacher(self, return_value=None):
        teacher = MagicMock()
        if return_value is not None:
            teacher.generate_json.return_value = return_value
        return teacher

    def test_evolve_broaden(self):
        teacher = self._make_mock_teacher({
            "evolved_question": "What are all the limits and thresholds?",
            "evolved_answer": "The limits are: property $500K, bodily $250K.",
        })
        evol = EvolInstruct(teacher=teacher)
        result = evol.evolve("What is the limit?", "The limit is $500.", method=EvolMethod.BROADEN)
        assert result is not None
        assert result.method == EvolMethod.BROADEN
        assert "limits" in result.evolved_question.lower()
        assert result.generation == 1

    def test_evolve_deepen(self):
        teacher = self._make_mock_teacher({
            "evolved_question": "What is the limit considering all exceptions?",
            "evolved_answer": "The limit is $500K except for flood damage.",
        })
        evol = EvolInstruct(teacher=teacher)
        result = evol.evolve("What is the limit?", "The limit is $500.", method=EvolMethod.DEEPEN)
        assert result is not None
        assert result.method == EvolMethod.DEEPEN

    def test_evolve_returns_none_on_failure(self):
        teacher = MagicMock()
        teacher.generate_json.side_effect = Exception("Ollama error")
        evol = EvolInstruct(teacher=teacher)
        result = evol.evolve("What is the limit?", "The limit is $500.")
        assert result is None

    def test_evolve_returns_none_on_empty_response(self):
        teacher = self._make_mock_teacher({"evolved_question": "", "evolved_answer": ""})
        evol = EvolInstruct(teacher=teacher)
        result = evol.evolve("What is the limit?", "The limit is $500.")
        assert result is None

    def test_evolve_multi(self):
        teacher = MagicMock()
        teacher.generate_json.side_effect = [
            {"evolved_question": "Broader Q", "evolved_answer": "Broader A"},
            {"evolved_question": "Even broader Q", "evolved_answer": "Even broader A"},
        ]
        evol = EvolInstruct(teacher=teacher)
        results = evol.evolve_multi("Q", "A", num_evolutions=2)
        assert len(results) == 2
        assert results[0].generation == 1
        assert results[1].generation == 2
        # Second evolution should be based on first result
        assert results[1].original_question == "Broader Q"

    def test_evolve_multi_stops_on_failure(self):
        teacher = MagicMock()
        teacher.generate_json.side_effect = [
            {"evolved_question": "Broader Q", "evolved_answer": "Broader A"},
            Exception("fail"),
        ]
        evol = EvolInstruct(teacher=teacher)
        results = evol.evolve_multi("Q", "A", num_evolutions=3)
        assert len(results) == 1

    def test_pick_method(self):
        teacher = self._make_mock_teacher()
        evol = EvolInstruct(teacher=teacher)
        # Should always return a valid method
        for _ in range(50):
            method = evol.pick_method()
            assert isinstance(method, EvolMethod)

    def test_evolve_batch(self):
        teacher = MagicMock()
        teacher.generate_json.return_value = {
            "evolved_question": "Evolved Q",
            "evolved_answer": "Evolved A",
        }
        evol = EvolInstruct(teacher=teacher)
        examples = [
            {"question": "Q1", "answer": "A1"},
            {"question": "Q2", "answer": "A2"},
        ]
        results = evol.evolve_batch(examples, evolutions_per_example=1)
        assert len(results) == 2

    def test_evolve_batch_max_total(self):
        teacher = MagicMock()
        teacher.generate_json.return_value = {
            "evolved_question": "Evolved Q",
            "evolved_answer": "Evolved A",
        }
        evol = EvolInstruct(teacher=teacher)
        examples = [
            {"question": f"Q{i}", "answer": f"A{i}"} for i in range(10)
        ]
        results = evol.evolve_batch(examples, evolutions_per_example=1, max_total=3)
        assert len(results) == 3
