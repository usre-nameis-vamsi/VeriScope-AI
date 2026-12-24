"""Deterministic LIAR dataset reconstruction and data-quality reporting.

Reads the original untouched TSV files in ``liar_dataset/`` using ``csv.QUOTE_NONE``
(preventing unclosed quotation marks from merging rows), verifies schema and
label integrity, applies leak-free duplicate/conflict handling on the training
split while preserving validation and test splits intact, and writes clean
processed CSV datasets plus JSON/CSV quality reports.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

OFFICIAL_COLUMNS: list[str] = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job_title",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

COUNT_COLUMNS: tuple[str, ...] = (
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
)

SIX_CLASS_LABELS: tuple[str, ...] = (
    "true",
    "mostly-true",
    "half-true",
    "barely-true",
    "false",
    "pants-fire",
)

BINARY_LABEL_MAP: dict[str, str] = {
    "true": "TRUE",
    "mostly-true": "TRUE",
    "half-true": "TRUE",
    "barely-true": "FALSE",
    "false": "FALSE",
    "pants-fire": "FALSE",
}

PROCESSED_COLUMNS: list[str] = [
    "source_row_number",
    "id",
    "label",
    "binary_label",
    "statement",
    "subject",
    "speaker",
    "speaker_job_title",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

DUPLICATE_REPORT_COLUMNS: list[str] = [
    "normalized_statement",
    "splits_present",
    "record_count_total",
    "record_count_train",
    "record_count_valid",
    "record_count_test",
    "distinct_six_class_labels",
    "distinct_binary_labels",
    "has_six_class_conflict",
    "has_binary_conflict",
    "has_cross_split_overlap",
    "source_rows_summary",
    "resolution_action",
    "resolution_reason",
]

ORIGINAL_SOURCE_FILES: tuple[str, ...] = (
    "liar_dataset/train.tsv",
    "liar_dataset/valid.tsv",
    "liar_dataset/test.tsv",
    "train.csv",
    "valid.csv",
    "test.csv",
)


def normalize_statement(text: str) -> str:
    """Normalize statement text for deterministic duplicate/overlap detection."""
    lowered = text.lower()
    alnum_only = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return re.sub(r"\s+", " ", alnum_only).strip()


def sha256_file(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_tsv_split(path: Path, split_name: str) -> list[dict[str, Any]]:
    """Load an official LIAR TSV file with ``csv.QUOTE_NONE`` and validate schema."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="strict", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row_num, raw_row in enumerate(reader, start=1):
            if len(raw_row) != len(OFFICIAL_COLUMNS):
                raise ValueError(
                    f"{path}: line {row_num} expected {len(OFFICIAL_COLUMNS)} columns, "
                    f"got {len(raw_row)}"
                )
            record: dict[str, Any] = {
                col: raw_row[idx] for idx, col in enumerate(OFFICIAL_COLUMNS)
            }
            if record["label"] not in BINARY_LABEL_MAP:
                raise ValueError(
                    f"{path}: line {row_num} has invalid label {record['label']!r}"
                )
            for count_col in COUNT_COLUMNS:
                if not record[count_col].isdigit():
                    raise ValueError(
                        f"{path}: line {row_num} non-integer {count_col}={record[count_col]!r}"
                    )
            record["source_row_number"] = row_num
            record["source_split"] = split_name
            record["binary_label"] = BINARY_LABEL_MAP[record["label"]]
            record["normalized_statement"] = normalize_statement(record["statement"])
            records.append(record)
    return records


def compute_split_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute deterministic distribution and completeness statistics for a split."""
    six_counts = Counter(r["label"] for r in records)
    bin_counts = Counter(r["binary_label"] for r in records)
    missing_counts = {
        col: sum(1 for r in records if str(r[col]).strip() == "")
        for col in OFFICIAL_COLUMNS
    }
    full_tuples = [tuple(r[col] for col in OFFICIAL_COLUMNS) for r in records]
    exact_stmts = [r["statement"] for r in records]
    norm_stmts = [r["normalized_statement"] for r in records]
    ids = [r["id"] for r in records]

    return {
        "record_count": len(records),
        "unique_ids": len(set(ids)),
        "exact_full_record_duplicates": len(full_tuples) - len(set(full_tuples)),
        "exact_statement_duplicates": len(exact_stmts) - len(set(exact_stmts)),
        "normalized_statement_duplicates": len(norm_stmts) - len(set(norm_stmts)),
        "six_class_distribution": {k: six_counts.get(k, 0) for k in SIX_CLASS_LABELS},
        "binary_distribution": {
            "TRUE": bin_counts.get("TRUE", 0),
            "FALSE": bin_counts.get("FALSE", 0),
        },
        "empty_field_counts": {k: v for k, v in missing_counts.items() if v > 0},
    }


def write_processed_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a processed split deterministically using standard CSV quoting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow(PROCESSED_COLUMNS)
        for rec in records:
            writer.writerow([rec[col] for col in PROCESSED_COLUMNS])


def reconstruct_datasets(project_root: Path | None = None) -> dict[str, Any]:
    """Run the full deterministic LIAR reconstruction and reporting pipeline."""
    root = project_root or Path(__file__).resolve().parent.parent

    source_hashes = {
        rel_path: sha256_file(root / rel_path)
        for rel_path in ORIGINAL_SOURCE_FILES
        if (root / rel_path).exists()
    }

    raw_train = load_tsv_split(root / "liar_dataset" / "train.tsv", "train")
    raw_valid = load_tsv_split(root / "liar_dataset" / "valid.tsv", "valid")
    raw_test = load_tsv_split(root / "liar_dataset" / "test.tsv", "test")

    valid_norm_set = {r["normalized_statement"] for r in raw_valid}
    test_norm_set = {r["normalized_statement"] for r in raw_test}

    train_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_train:
        train_by_norm[rec["normalized_statement"]].append(rec)

    all_by_norm: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"train": [], "valid": [], "test": []}
    )
    for split_name, split_rows in (
        ("train", raw_train),
        ("valid", raw_valid),
        ("test", raw_test),
    ):
        for rec in split_rows:
            all_by_norm[rec["normalized_statement"]][split_name].append(rec)

    clean_train: list[dict[str, Any]] = []
    removed_records: list[dict[str, Any]] = []
    removal_reason_counts: Counter[str] = Counter()

    for rec in raw_train:
        key = rec["normalized_statement"]
        group = train_by_norm[key]
        distinct_six_labels = {item["label"] for item in group}

        in_valid = key in valid_norm_set
        in_test = key in test_norm_set

        if in_valid and in_test:
            reason = "cross_split_overlap_valid_and_test"
        elif in_valid:
            reason = "cross_split_overlap_valid"
        elif in_test:
            reason = "cross_split_overlap_test"
        elif len(distinct_six_labels) > 1:
            reason = "conflicting_labels_within_train"
        elif rec["source_row_number"] != group[0]["source_row_number"]:
            reason = "consistent_duplicate_in_train_drop_non_first"
        else:
            clean_train.append(rec)
            continue

        removal_reason_counts[reason] += 1
        removed_records.append(
            {
                "source_row_number": rec["source_row_number"],
                "id": rec["id"],
                "label": rec["label"],
                "binary_label": rec["binary_label"],
                "statement": rec["statement"],
                "normalized_statement": key,
                "reason": reason,
            }
        )

    # Validation and test splits are preserved completely intact.
    clean_valid = list(raw_valid)
    clean_test = list(raw_test)

    # Write processed CSV datasets.
    processed_dir = root / "data" / "processed"
    write_processed_csv(processed_dir / "train_clean.csv", clean_train)
    write_processed_csv(processed_dir / "validation_clean.csv", clean_valid)
    write_processed_csv(processed_dir / "test_clean.csv", clean_test)

    # Build duplicate & overlap analysis table.
    duplicate_rows: list[dict[str, Any]] = []
    for norm_key in sorted(all_by_norm):
        per_split = all_by_norm[norm_key]
        tr_rows = per_split["train"]
        va_rows = per_split["valid"]
        te_rows = per_split["test"]
        total = len(tr_rows) + len(va_rows) + len(te_rows)
        splits_present = [s for s in ("train", "valid", "test") if per_split[s]]

        if total <= 1:
            continue

        all_recs = tr_rows + va_rows + te_rows
        six_labels = sorted({r["label"] for r in all_recs})
        bin_labels = sorted({r["binary_label"] for r in all_recs})
        has_cross = len(splits_present) > 1
        has_six_conflict = len(six_labels) > 1
        has_bin_conflict = len(bin_labels) > 1

        if has_cross:
            action = "removed_from_train_preserved_eval"
            reason = f"Cross-split overlap ({'+'.join(splits_present)}); kept eval intact"
        elif tr_rows and has_six_conflict:
            action = "removed_all_from_train"
            reason = f"Conflicting original labels in train: {six_labels}"
        elif tr_rows:
            action = "kept_first_in_train_dropped_rest"
            reason = "Consistent duplicate within train; retained lowest source_row_number"
        else:
            action = "preserved_in_eval"
            reason = "Duplicate inside validation split; evaluation split preserved intact"

        row_summary = "; ".join(
            f"{r['source_split']}:{r['source_row_number']}:{r['id']}:{r['label']}"
            for r in all_recs
        )
        duplicate_rows.append(
            {
                "normalized_statement": norm_key,
                "splits_present": "|".join(splits_present),
                "record_count_total": total,
                "record_count_train": len(tr_rows),
                "record_count_valid": len(va_rows),
                "record_count_test": len(te_rows),
                "distinct_six_class_labels": "|".join(six_labels),
                "distinct_binary_labels": "|".join(bin_labels),
                "has_six_class_conflict": str(has_six_conflict),
                "has_binary_conflict": str(has_bin_conflict),
                "has_cross_split_overlap": str(has_cross),
                "source_rows_summary": row_summary,
                "resolution_action": action,
                "resolution_reason": reason,
            }
        )

    reports_dir = root / "data" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    dup_csv_path = reports_dir / "duplicate_analysis.csv"
    with dup_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=DUPLICATE_REPORT_COLUMNS,
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(duplicate_rows)

    # Cross-split overlap summary before and after cleaning.
    raw_sets = {
        "train": {r["normalized_statement"] for r in raw_train},
        "valid": valid_norm_set,
        "test": test_norm_set,
    }
    clean_sets = {
        "train": {r["normalized_statement"] for r in clean_train},
        "valid": {r["normalized_statement"] for r in clean_valid},
        "test": {r["normalized_statement"] for r in clean_test},
    }

    summary_payload: dict[str, Any] = {
        "dataset": "LIAR (ACL 2017, William Yang Wang)",
        "parsing_strategy": {
            "delimiter": "tab",
            "quoting": "csv.QUOTE_NONE",
            "encoding": "utf-8",
            "rationale": (
                "Raw TSV statements contain unescaped double quotes that cause default "
                "CSV quoting to merge consecutive rows and corrupt columns."
            ),
        },
        "binary_mapping": BINARY_LABEL_MAP,
        "source_splits": {
            "train": compute_split_stats(raw_train),
            "valid": compute_split_stats(raw_valid),
            "test": compute_split_stats(raw_test),
        },
        "processed_splits": {
            "train_clean": compute_split_stats(clean_train),
            "validation_clean": compute_split_stats(clean_valid),
            "test_clean": compute_split_stats(clean_test),
        },
        "cross_split_overlap_normalized_keys": {
            "before_cleaning": {
                "train_valid": len(raw_sets["train"] & raw_sets["valid"]),
                "train_test": len(raw_sets["train"] & raw_sets["test"]),
                "valid_test": len(raw_sets["valid"] & raw_sets["test"]),
            },
            "after_cleaning": {
                "train_valid": len(clean_sets["train"] & clean_sets["valid"]),
                "train_test": len(clean_sets["train"] & clean_sets["test"]),
                "valid_test": len(clean_sets["valid"] & clean_sets["test"]),
            },
        },
    }

    quality_payload: dict[str, Any] = {
        "source_sha256": source_hashes,
        "processing_rules": [
            "Parse liar_dataset/{train,valid,test}.tsv using csv.QUOTE_NONE and UTF-8.",
            "Validate exact 14-column LIAR schema, permitted 6-class labels, and integer credit counts.",
            "Preserve all 14 original columns plus source_row_number and binary_label.",
            "Preserve validation (1,284) and test (1,283) splits completely intact.",
            "Remove any training record whose normalized statement appears in validation or test.",
            "Remove all training records for any normalized statement with conflicting 6-class labels.",
            "For consistent duplicate statements in train, retain only the first occurrence by source_row_number.",
        ],
        "duplicate_and_conflict_summary": {
            "duplicate_or_overlap_groups_total": len(duplicate_rows),
            "train_removed_total": len(removed_records),
            "train_removed_by_reason": dict(sorted(removal_reason_counts.items())),
            "valid_internal_duplicate_groups": sum(
                1 for r in duplicate_rows if r["record_count_valid"] > 1
            ),
            "valid_internal_duplicate_note": (
                "Validation contains one consistent duplicate pair ('Martin Luther King Jr. was a "
                "Republican.' / '!') retained to preserve the official validation split intact."
            ),
        },
        "removed_training_records": removed_records,
    }

    (reports_dir / "dataset_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "data_quality_report.json").write_text(
        json.dumps(quality_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "summary": summary_payload,
        "quality": quality_payload,
    }


if __name__ == "__main__":
    result = reconstruct_datasets()
    proc = result["summary"]["processed_splits"]
    print(
        "Reconstructed datasets:",
        f"train_clean={proc['train_clean']['record_count']}",
        f"validation_clean={proc['validation_clean']['record_count']}",
        f"test_clean={proc['test_clean']['record_count']}",
    )
