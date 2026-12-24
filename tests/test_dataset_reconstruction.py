"""Automated validation tests for Phase 1.3 dataset reconstruction."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.reconstruct_datasets import (
    BINARY_LABEL_MAP,
    OFFICIAL_COLUMNS,
    PROCESSED_COLUMNS,
    SIX_CLASS_LABELS,
    normalize_statement,
    reconstruct_datasets,
    sha256_file,
)

BASELINE_SOURCE_HASHES: dict[str, str] = {
    "liar_dataset/train.tsv": "23EF8CB7FF57B25C941100D0744039CEBC595D65A67EA190F72B330A658D8C36",
    "liar_dataset/valid.tsv": "8DD3D7ED1A11E78ED7DF090C9EDDB0F91147F895850C78D49DD7B4E88FD09A16",
    "liar_dataset/test.tsv": "EE41E2C741E0019216952625145AF8C4AA8C8D3057EC68284B134267BB845E6F",
    "train.csv": "9EA03FA756152F2309F6364A38B1D7EDF5EBA63349AAD6A5E95E9799359F7F2E",
    "valid.csv": "DDC65A55B5073C84126F449C2D35F1D6476F1A5964A22CFADE7BB92210EDE940",
    "test.csv": "0A441044C712524A7F316BCDB3D412B3EA5734C41B6AC7133F0ABDC04E94759A",
}


def _read_processed_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _read_raw_tsv(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def test_original_source_files_unchanged() -> None:
    """1. All original CSV and TSV source files must match baseline SHA-256 hashes."""
    for rel_path, expected_hash in BASELINE_SOURCE_HASHES.items():
        file_path = PROJECT_ROOT / rel_path
        assert file_path.exists(), f"Missing original file: {rel_path}"
        assert sha256_file(file_path) == expected_hash, f"Modified original file: {rel_path}"


def test_processed_schema_and_record_counts() -> None:
    """2. Processed CSV files must match expected schema and exact split counts."""
    files_and_counts = {
        "train_clean.csv": 10231,
        "validation_clean.csv": 1284,
        "test_clean.csv": 1283,
    }
    for filename, expected_count in files_and_counts.items():
        headers, rows = _read_processed_csv(PROJECT_ROOT / "data" / "processed" / filename)
        assert headers == PROCESSED_COLUMNS
        assert all(col in headers for col in OFFICIAL_COLUMNS)
        assert "binary_label" in headers
        assert "source_row_number" in headers
        assert len(rows) == expected_count


def test_labels_and_binary_mapping() -> None:
    """3 & 4. All labels must be valid 6-class values and map accurately to binary_label."""
    for filename in ("train_clean.csv", "validation_clean.csv", "test_clean.csv"):
        _, rows = _read_processed_csv(PROJECT_ROOT / "data" / "processed" / filename)
        for row in rows:
            assert row["label"] in SIX_CLASS_LABELS
            assert row["binary_label"] in {"TRUE", "FALSE"}
            assert row["binary_label"] == BINARY_LABEL_MAP[row["label"]]


def test_no_cross_split_leakage_or_train_duplicates() -> None:
    """5 & 6. Train must have zero overlap with validation/test and zero normalized duplicates."""
    _, train_rows = _read_processed_csv(PROJECT_ROOT / "data" / "processed" / "train_clean.csv")
    _, valid_rows = _read_processed_csv(PROJECT_ROOT / "data" / "processed" / "validation_clean.csv")
    _, test_rows = _read_processed_csv(PROJECT_ROOT / "data" / "processed" / "test_clean.csv")

    train_norms = [normalize_statement(r["statement"]) for r in train_rows]
    valid_norms = {normalize_statement(r["statement"]) for r in valid_rows}
    test_norms = {normalize_statement(r["statement"]) for r in test_rows}

    assert len(train_norms) == len(set(train_norms))
    assert len(set(train_norms) & valid_norms) == 0
    assert len(set(train_norms) & test_norms) == 0
    assert len(valid_norms & test_norms) == 0


def test_validation_and_test_preserved_intact() -> None:
    """7. Processed validation and test records must exactly match raw TSV records."""
    for proc_name, raw_name in (
        ("validation_clean.csv", "valid.tsv"),
        ("test_clean.csv", "test.tsv"),
    ):
        _, proc_rows = _read_processed_csv(PROJECT_ROOT / "data" / "processed" / proc_name)
        raw_rows = _read_raw_tsv(PROJECT_ROOT / "liar_dataset" / raw_name)
        assert len(proc_rows) == len(raw_rows)
        for idx, (proc_row, raw_row) in enumerate(zip(proc_rows, raw_rows), start=1):
            assert int(proc_row["source_row_number"]) == idx
            for col_idx, col_name in enumerate(OFFICIAL_COLUMNS):
                assert proc_row[col_name] == raw_row[col_idx]


def test_reports_exist_and_are_consistent() -> None:
    """Quality and summary reports exist and reconcile with processed counts."""
    summary_path = PROJECT_ROOT / "data" / "reports" / "dataset_summary.json"
    quality_path = PROJECT_ROOT / "data" / "reports" / "data_quality_report.json"
    dup_path = PROJECT_ROOT / "data" / "reports" / "duplicate_analysis.csv"

    assert summary_path.exists()
    assert quality_path.exists()
    assert dup_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))

    assert summary["source_splits"]["train"]["record_count"] == 10269
    assert summary["processed_splits"]["train_clean"]["record_count"] == 10231
    assert quality["duplicate_and_conflict_summary"]["train_removed_total"] == 38
    assert summary["cross_split_overlap_normalized_keys"]["after_cleaning"] == {
        "train_valid": 0,
        "train_test": 0,
        "valid_test": 0,
    }


def test_reconstruction_is_deterministic() -> None:
    """8 & 9. Re-running reconstruction produces byte-for-byte identical outputs."""
    tracked_outputs = [
        PROJECT_ROOT / "data" / "processed" / "train_clean.csv",
        PROJECT_ROOT / "data" / "processed" / "validation_clean.csv",
        PROJECT_ROOT / "data" / "processed" / "test_clean.csv",
        PROJECT_ROOT / "data" / "reports" / "dataset_summary.json",
        PROJECT_ROOT / "data" / "reports" / "data_quality_report.json",
        PROJECT_ROOT / "data" / "reports" / "duplicate_analysis.csv",
    ]
    before_hashes = {p.name: sha256_file(p) for p in tracked_outputs}
    reconstruct_datasets(PROJECT_ROOT)
    after_hashes = {p.name: sha256_file(p) for p in tracked_outputs}
    assert before_hashes == after_hashes
