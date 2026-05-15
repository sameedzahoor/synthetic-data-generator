"""Tests for filter modules — dedup, quality, coverage."""

from synthetic_data_generator.filters.dedup import DedupFilter
from synthetic_data_generator.filters.quality import QualityFilter
from synthetic_data_generator.filters.coverage import CoverageTracker


class TestDedupFilter:
    """Tests for DedupFilter — exact and near-duplicate detection."""

    def test_exact_duplicate_detected(self):
        f = DedupFilter()
        ex1 = {"messages": [{"role": "user", "content": "What is the limit?"}, {"role": "assistant", "content": "The limit is $500."}]}
        ex2 = {"messages": [{"role": "user", "content": "What is the limit?"}, {"role": "assistant", "content": "The limit is $500."}]}
        assert not f.is_duplicate(ex1)
        f.add(ex1)
        assert f.is_duplicate(ex2)

    def test_near_duplicate_detected(self):
        f = DedupFilter(similarity_threshold=0.85)
        ex1 = {"messages": [{"role": "user", "content": "What is the maximum coverage limit for property damage?"}, {"role": "assistant", "content": "The maximum coverage limit for property damage is $500,000."}]}
        ex2 = {"messages": [{"role": "user", "content": "What is the maximum coverage limit for property damage?"}, {"role": "assistant", "content": "The maximum coverage limit for property damage is $500,000 per occurrence."}]}
        f.add(ex1)
        # These are very similar but not identical
        assert f.is_duplicate(ex2)

    def test_unique_passes(self):
        f = DedupFilter()
        ex1 = {"messages": [{"role": "user", "content": "What is the limit?"}, {"role": "assistant", "content": "The limit is $500."}]}
        ex2 = {"messages": [{"role": "user", "content": "Who approves the budget?"}, {"role": "assistant", "content": "The CFO approves the budget."}]}
        assert not f.is_duplicate(ex1)
        f.add(ex1)
        assert not f.is_duplicate(ex2)

    def test_filter_batch(self):
        f = DedupFilter()
        examples = [
            {"messages": [{"role": "user", "content": f"Question {i}"}, {"role": "assistant", "content": f"Answer {i}"}]}
            for i in range(5)
        ]
        # Add a duplicate
        examples.append(examples[2].copy())
        result = f.filter_batch(examples)
        assert len(result) == 5  # duplicate removed

    def test_reset(self):
        f = DedupFilter()
        ex = {"messages": [{"role": "user", "content": "test"}, {"role": "assistant", "content": "test"}]}
        f.add(ex)
        assert f.is_duplicate(ex)
        f.reset()
        assert not f.is_duplicate(ex)


class TestQualityFilter:
    """Tests for QualityFilter — quality scoring and filtering."""

    def test_good_example_passes(self):
        f = QualityFilter(min_score=0.3)
        ex = {
            "messages": [
                {"role": "user", "content": "What is the policy limit?"},
                {"role": "assistant", "content": "The policy limit is $500,000 for property damage and $250,000 for bodily injury."},
            ]
        }
        score = f.score(ex)
        assert score.passed

    def test_empty_answer_fails(self):
        f = QualityFilter(min_score=0.3)
        ex = {
            "messages": [
                {"role": "user", "content": "What is the policy limit?"},
                {"role": "assistant", "content": ""},
            ]
        }
        score = f.score(ex)
        assert not score.passed

    def test_very_short_answer_fails(self):
        f = QualityFilter(min_score=0.3, min_answer_length=20)
        ex = {
            "messages": [
                {"role": "user", "content": "What is the policy limit?"},
                {"role": "assistant", "content": "Yes."},
            ]
        }
        score = f.score(ex)
        assert not score.passed

    def test_hallucination_markers_detected(self):
        f = QualityFilter(min_score=0.3)
        ex = {
            "messages": [
                {"role": "user", "content": "What is the limit?"},
                {"role": "assistant", "content": "I don't have access to the document, but typically the limit is $500."},
            ]
        }
        score = f.score(ex)
        assert not score.passed
        assert any("hallucination" in r for r in score.failure_reasons)

    def test_filter_batch(self):
        f = QualityFilter(min_score=0.3)
        examples = [
            {
                "messages": [
                    {"role": "user", "content": f"Q{i}"},
                    {"role": "assistant", "content": f"A detailed answer with specific facts and numbers like ${i}00."},
                ]
            }
            for i in range(3)
        ]
        # Add a bad one
        examples.append({
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": ""},
            ]
        })
        result = f.filter_batch(examples)
        assert len(result) == 3


class TestCoverageTracker:
    """Tests for CoverageTracker — domain and category coverage tracking."""

    def test_record_and_report(self):
        ct = CoverageTracker()
        examples = [
            {"metadata": {"domain": "finance", "category": "complete", "language": "en"}},
            {"metadata": {"domain": "finance", "category": "partial", "language": "en"}},
            {"metadata": {"domain": "compliance", "category": "none", "language": "pt-br"}},
        ]
        ct.record_batch(examples)
        report = ct.report()
        assert report.total_examples == 3
        assert "finance" in report.domain_counts
        assert "compliance" in report.domain_counts

    def test_underrepresented_detection(self):
        ct = CoverageTracker(min_domain_ratio=0.3)
        examples = [
            {"metadata": {"domain": "finance", "category": "complete", "language": "en"}},
            {"metadata": {"domain": "finance", "category": "partial", "language": "en"}},
            {"metadata": {"domain": "finance", "category": "none", "language": "en"}},
            {"metadata": {"domain": "compliance", "category": "complete", "language": "en"}},
        ]
        ct.record_batch(examples)
        underrep = ct.is_underrepresented("compliance")
        assert underrep  # 1/4 = 0.25 < 0.3

    def test_empty_report(self):
        ct = CoverageTracker()
        report = ct.report()
        assert report.total_examples == 0
