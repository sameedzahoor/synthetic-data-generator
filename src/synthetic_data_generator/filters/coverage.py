"""Coverage tracker — ensures balanced representation across domains and categories."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CoverageReport:
    """Summary of domain/category coverage in generated data."""

    domain_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    language_counts: dict[str, int] = field(default_factory=dict)
    total: int = 0
    underrepresented_domains: list[str] = field(default_factory=list)
    underrepresented_categories: list[str] = field(default_factory=list)


class CoverageTracker:
    """Track and balance coverage across domains, categories, and languages.

    Ensures the generated dataset has proportional representation and flags
    underrepresented areas for oversampling.
    """

    def __init__(
        self,
        *,
        domain_field: str = "domain",
        category_field: str = "category",
        language_field: str = "language",
        min_domain_ratio: float = 0.02,
        min_category_ratio: float = 0.05,
    ) -> None:
        self.domain_field = domain_field
        self.category_field = category_field
        self.language_field = language_field
        self.min_domain_ratio = min_domain_ratio
        self.min_category_ratio = min_category_ratio
        self._domain_counts: Counter = Counter()
        self._category_counts: Counter = Counter()
        self._language_counts: Counter = Counter()
        self._total = 0

    def record(self, example: dict[str, Any]) -> None:
        """Record an example's metadata for coverage tracking."""
        metadata = example.get("metadata", example)
        domain = str(metadata.get(self.domain_field, "unknown"))
        category = str(metadata.get(self.category_field, "unknown"))
        language = str(metadata.get(self.language_field, "unknown"))

        self._domain_counts[domain] += 1
        self._category_counts[category] += 1
        self._language_counts[language] += 1
        self._total += 1

    def record_batch(self, examples: list[dict[str, Any]]) -> None:
        """Record a batch of examples."""
        for ex in examples:
            self.record(ex)

    def is_underrepresented(self, example: dict[str, Any]) -> bool:
        """Check if an example's domain/category is underrepresented."""
        if self._total == 0:
            return False

        metadata = example.get("metadata", example)
        domain = str(metadata.get(self.domain_field, "unknown"))
        category = str(metadata.get(self.category_field, "unknown"))

        domain_ratio = self._domain_counts.get(domain, 0) / self._total
        category_ratio = self._category_counts.get(category, 0) / self._total

        return domain_ratio < self.min_domain_ratio or category_ratio < self.min_category_ratio

    def report(self) -> CoverageReport:
        """Generate a coverage report."""
        underrep_domains = []
        underrep_categories = []

        if self._total > 0:
            for domain, count in self._domain_counts.items():
                if count / self._total < self.min_domain_ratio:
                    underrep_domains.append(domain)
            for category, count in self._category_counts.items():
                if count / self._total < self.min_category_ratio:
                    underrep_categories.append(category)

        return CoverageReport(
            domain_counts=dict(self._domain_counts),
            category_counts=dict(self._category_counts),
            language_counts=dict(self._language_counts),
            total=self._total,
            underrepresented_domains=underrep_domains,
            underrepresented_categories=underrep_categories,
        )

    def print_report(self) -> None:
        """Print a formatted coverage report to stdout."""
        report = self.report()
        print("\n" + "=" * 50)
        print("COVERAGE REPORT")
        print("=" * 50)
        print(f"Total examples: {report.total}")
        
        if report.domain_counts:
            print("\nDomain distribution:")
            for domain, count in sorted(report.domain_counts.items(), key=lambda x: -x[1]):
                pct = count / report.total * 100 if report.total > 0 else 0
                marker = " ⚠️ UNDER" if domain in report.underrepresented_domains else ""
                print(f"  {domain}: {count} ({pct:.1f}%){marker}")
        
        if report.category_counts:
            print("\nCategory distribution:")
            for cat, count in sorted(report.category_counts.items(), key=lambda x: -x[1]):
                pct = count / report.total * 100 if report.total > 0 else 0
                marker = " ⚠️ UNDER" if cat in report.underrepresented_categories else ""
                print(f"  {cat}: {count} ({pct:.1f}%){marker}")
        
        if report.language_counts:
            print("\nLanguage distribution:")
            for lang, count in sorted(report.language_counts.items(), key=lambda x: -x[1]):
                pct = count / report.total * 100 if report.total > 0 else 0
                print(f"  {lang}: {count} ({pct:.1f}%)")
        
        if report.underrepresented_domains:
            print(f"\n⚠️ Underrepresented domains: {', '.join(report.underrepresented_domains)}")
        if report.underrepresented_categories:
            print(f"⚠️ Underrepresented categories: {', '.join(report.underrepresented_categories)}")
        print("=" * 50)

    def print_report(self) -> None:
        """Print a formatted coverage report."""
        r = self.report()
        print(f"\nCoverage Report ({r.total} examples):")
        print(f"  Domains ({len(r.domain_counts)}):")
        for domain, count in sorted(r.domain_counts.items(), key=lambda x: -x[1]):
            pct = count / max(r.total, 1) * 100
            flag = " ⚠️ UNDERREPRESENTED" if domain in r.underrepresented_domains else ""
            print(f"    {domain}: {count} ({pct:.1f}%){flag}")
        print(f"  Categories ({len(r.category_counts)}):")
        for cat, count in sorted(r.category_counts.items(), key=lambda x: -x[1]):
            pct = count / max(r.total, 1) * 100
            flag = " ⚠️ UNDERREPRESENTED" if cat in r.underrepresented_categories else ""
            print(f"    {cat}: {count} ({pct:.1f}%){flag}")
        if r.language_counts:
            print("  Languages:")
            for lang, count in sorted(r.language_counts.items(), key=lambda x: -x[1]):
                print(f"    {lang}: {count}")

    def reset(self) -> None:
        """Reset all counters."""
        self._domain_counts.clear()
        self._category_counts.clear()
        self._language_counts.clear()
        self._total = 0
