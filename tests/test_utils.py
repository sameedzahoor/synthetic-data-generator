"""Tests for utility functions."""

import json
import pytest
from synthetic_data_generator.utils import extract_json, parse_model_list, word_count


class TestExtractJson:
    """Tests for extract_json — handles markdown fences and malformed JSON."""

    def test_plain_json_object(self):
        data = '{"key": "value"}'
        assert extract_json(data) == {"key": "value"}

    def test_plain_json_array(self):
        data = '[1, 2, 3]'
        assert extract_json(data) == [1, 2, 3]

    def test_json_in_markdown_fences(self):
        data = '```json\n{"key": "value"}\n```'
        assert extract_json(data) == {"key": "value"}

    def test_json_in_markdown_fences_no_language(self):
        data = '```\n{"key": "value"}\n```'
        assert extract_json(data) == {"key": "value"}

    def test_json_with_surrounding_text(self):
        data = 'Here is the result:\n```json\n{"key": "value"}\n```\nDone.'
        assert extract_json(data) == {"key": "value"}

    def test_nested_json(self):
        data = '{"outer": {"inner": [1, 2]}}'
        assert extract_json(data) == {"outer": {"inner": [1, 2]}}

    def test_empty_string_raises(self):
        with pytest.raises(Exception):
            extract_json("")

    def test_invalid_json_raises(self):
        with pytest.raises(Exception):
            extract_json("not json at all")

    def test_control_characters_fixed(self):
        """Control chars inside strings should be escaped."""
        data = '{"text": "line1\nline2"}'
        result = extract_json(data)
        assert isinstance(result, dict)
        assert "text" in result


class TestParseModelList:
    """Tests for parse_model_list — comma-separated model tag parsing."""

    def test_single_model(self):
        assert parse_model_list("llama3:8b") == ["llama3:8b"]

    def test_comma_separated(self):
        result = parse_model_list("model-a,model-b,model-c")
        assert result == ["model-a", "model-b", "model-c"]

    def test_deduplication(self):
        result = parse_model_list("model-a,model-b,model-a")
        assert result == ["model-a", "model-b"]

    def test_whitespace_handling(self):
        result = parse_model_list(" model-a , model-b ")
        assert result == ["model-a", "model-b"]

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="Must include at least one model tag"):
            parse_model_list("")

    def test_only_commas_raises(self):
        with pytest.raises(ValueError, match="Must include at least one model tag"):
            parse_model_list(",,,")


class TestWordCount:
    """Tests for word_count."""

    def test_simple(self):
        assert word_count("hello world") == 2

    def test_empty(self):
        assert word_count("") == 0

    def test_whitespace_only(self):
        assert word_count("   ") == 0

    def test_multiline(self):
        assert word_count("line one\nline two") == 4
