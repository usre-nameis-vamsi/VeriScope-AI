# LIAR Dataset Reconstruction & Integrity Documentation

## 1. Dataset Origin

- **Source:** LIAR: A Benchmark Dataset for Fake News Detection (William Yang Wang, ACL 2017), provided unmodified in [liar_dataset/](../liar_dataset/README).
- **Original Split Files:**
  - [liar_dataset/train.tsv](../liar_dataset/train.tsv): **10,269** records
  - [liar_dataset/valid.tsv](../liar_dataset/valid.tsv): **1,284** records
  - [liar_dataset/test.tsv](../liar_dataset/test.tsv): **1,283** records
- **Official 14-Column Schema:**
  1. `id` (`[ID].json`)
  2. `label` (`true`, `mostly-true`, `half-true`, `barely-true`, `false`, `pants-fire`)
  3. `statement` (text claim)
  4. `subject` (topic tags)
  5. `speaker`
  6. `speaker_job_title`
  7. `state_info`
  8. `party_affiliation`
  9. `barely_true_counts`
  10. `false_counts`
  11. `half_true_counts`
  12. `mostly_true_counts`
  13. `pants_on_fire_counts`
  14. `context` (venue/location)

Processed CSV files in `data/processed/` retain all 14 official columns and add `source_row_number` (1-based line number in the source `.tsv`) and `binary_label` (`TRUE` or `FALSE`).

---

## 2. Original Six-Class Labels & Binary Mapping

### Six-Class Distribution (Source TSVs)

| Original Label | `train.tsv` | `valid.tsv` | `test.tsv` | Binary Mapping |
|---|---:|---:|---:|:---:|
| `true` | 1,683 | 169 | 211 | `TRUE` |
| `mostly-true` | 1,966 | 251 | 249 | `TRUE` |
| `half-true` | 2,123 | 248 | 267 | `TRUE` |
| `barely-true` | 1,657 | 237 | 214 | `FALSE` |
| `false` | 1,998 | 263 | 250 | `FALSE` |
| `pants-fire` | 842 | 116 | 92 | `FALSE` |
| **Total** | **10,269** | **1,284** | **1,283** | — |

### How Binary Mapping Changes the Task

Collapsing the six PolitiFact truthfulness ratings into `TRUE` vs. `FALSE` (per the original project `README.md`) simplifies the problem into a binary classification baseline suitable for Slash Mark, **but changes the semantic meaning of the task**:
- `half-true` ("partially accurate, leaves out important details") is grouped under `TRUE`, while `barely-true` ("contains an element of truth but ignores critical facts") is grouped under `FALSE`.
- Consequently, borderline/mixed statements sit on opposite sides of a sharp binary boundary, introducing natural label noise and making text-only classification harder than distinguishing clear fabrication from clear fact.
- Preserving both `label` (6-class) and `binary_label` (2-class) in `data/processed/*.csv` allows VeriScope AI to support both the binary baseline and future calibrated / multi-class truthfulness modeling.

---

## 3. Parsing Decisions

- Raw LIAR `.tsv` files contain **unescaped double quotation marks** (`"`) inside statements (e.g., `train.tsv` lines 2143 and 9376).
- Parsing with default CSV quoting (`csv.QUOTE_MINIMAL`) causes unclosed quotes to swallow subsequent rows, reducing `train.tsv` from 10,269 to 10,240 rows and `test.tsv` from 1,283 to 1,267 rows (which originally corrupted the legacy `train.csv` and `test.csv`).
- Therefore, [scripts/reconstruct_datasets.py](../scripts/reconstruct_datasets.py) parses all `.tsv` files strictly with `delimiter="\t"` and `quoting=csv.QUOTE_NONE` in UTF-8, yielding exact 14-column alignment across every single row (`10,269`, `1,284`, `1,283`).
- Legacy `train.csv`, `valid.csv` (which also contained an unresolved Git merge conflict), and `test.csv` (which contained `valid.tsv` concatenated onto `test.tsv`) are **never used** for processed outputs and remain untouched on disk.

---

## 4. Duplicate Handling & Leakage Prevention

Normalized keys are generated via `normalize_statement(text)` (lowercasing, replacing non-alphanumeric characters with spaces, collapsing whitespace).

1. **Evaluation Splits Preserved Intact:**
   - `validation_clean.csv` preserves all **1,284** `valid.tsv` rows.
   - `test_clean.csv` preserves all **1,283** `test.tsv` rows.
   - `valid.tsv` and `test.tsv` have **0** overlapping normalized statements.
2. **Cross-Split Leakage Removal (`12` training rows removed):**
   - `6` training rows matched normalized statements in `valid.tsv` (`cross_split_overlap_valid`).
   - `6` training rows (across 5 statements, including 2 occurrences of `"On a cap-and-trade plan."`) matched normalized statements in `test.tsv` (`cross_split_overlap_test`).
   - Removing these from training guarantees `train_clean ∩ validation_clean = 0` and `train_clean ∩ test_clean = 0`.
3. **Conflicting-Label Removal Within Training (`14` training rows removed):**
   - `6` normalized statement keys in `train.tsv` appeared multiple times with conflicting 6-class labels (4 of which also conflicted on `binary_label`: `"On abortion"`, `"On support for gay marriage."`, `"On the status of illegal immigrants"`, and `"Some 20,000 Delphi salaried retirees..."`; 2 conflicted within `TRUE`: `"On torture."` and `"Four balanced budgets in a row..."`).
   - Rather than arbitrarily picking a label, all `14` rows from those conflicting keys were excluded from `train_clean.csv`.
4. **Consistent Duplicate Deduplication (`12` training rows removed):**
   - Across `11` remaining normalized statement keys in `train.tsv` with consistent 6-class labels, the first occurrence (lowest `source_row_number`) was retained and `12` subsequent duplicate occurrences were removed.
5. **Resulting Processed Splits:**
   - `train_clean.csv`: **10,231** rows (`TRUE`: 5,756 | `FALSE`: 4,475)
   - `validation_clean.csv`: **1,284** rows (`TRUE`: 668 | `FALSE`: 616)
   - `test_clean.csv`: **1,283** rows (`TRUE`: 727 | `FALSE`: 556)

---

## 5. Known Dataset Limitations

1. **Short Political Claims vs. Long-Form News:** LIAR consists of short PolitiFact statements (typically 1–2 sentences) rather than full news articles.
2. **Partial Missing Optional Metadata:** `speaker_job_title`, `state_info`, and `context` have empty values on some rows (in `train_clean.csv`: 2,896, 2,206, and 97 empty strings respectively), whereas `id`, `label`, `statement`, `subject`, `speaker`, `party_affiliation`, and all five credit history counts are 100% populated.
3. **Vague Placeholder Statements:** Several short topic-like statements (e.g., `"On abortion"`, `"On Common Core."`) reflect PolitiFact summary phrasing rather than self-contained claims, which explains why some short statements received conflicting labels in different contexts.
4. **One Internal Validation Duplicate:** `validation_clean.csv` contains one consistent duplicate pair (`"Martin Luther King Jr. was a Republican."` / `"!"`, both labeled `false`), intentionally retained so the official validation split remains unaltered.
