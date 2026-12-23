"""Gold-set loader and accuracy evaluator package (GAPISP v2.0 Task 1)."""

from .gold import (
    DEFAULT_THRESHOLD,
    GoldEntry,
    GoldReport,
    QuestionResult,
    SubjectResult,
    evaluate_gold,
    format_report_table,
    is_synthetic_gold,
    load_gold_dir,
    load_gold_file,
    tolerance_for_entry,
)

__all__ = [
    "DEFAULT_THRESHOLD",
    "GoldEntry",
    "GoldReport",
    "QuestionResult",
    "SubjectResult",
    "evaluate_gold",
    "format_report_table",
    "is_synthetic_gold",
    "load_gold_dir",
    "load_gold_file",
    "tolerance_for_entry",
]
