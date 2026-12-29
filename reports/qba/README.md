# Frozen aggregate results

These JSON/CSV files are copied from the current manuscript workspace without changing their numerical contents. `audit-strict.json` is the main independent-calibration encoder protocol; `audit.json` preserves the separate archived development-calibrated protocol and external checks. Do not combine their encoder numbers as if they were the same run protocol.

| File | Meaning |
|---|---|
| `audit-strict.json` | Four main settings, primary independent-calibration encoder results and paired question-clustered uncertainty |
| `audit.json` | Archived encoder controls, shared Qwen results and external checks |
| `verification-strict.json` | Frozen configuration, split, calibration-alignment and hash verification record |
| `allocation.csv` | Fixed top-k versus adaptive threshold, k=1,2,3; gained and lost coverage; area and B90 |
| `contrasts.csv` | Paired system differences, conditional intervals and per-family Holm corrections |
| `risk.csv` | LAC versus B2 singleton errors, review fraction and set-size distribution |
| `all_curves.csv` | Coverage on a 0.05 mean-size budget grid |
| `scale_check.csv` | 62 gamma=32 scaling checks on saved probabilities |
| `allocation_inputs.json` | Original input hashes, not hashes of the text-free exports |

There are 28 model/setting combinations and 84 model-budget rows in `allocation.csv`. Main comparison families have 12 comparisons per metric/per integer k. The saved tests check that, at k=2, fixed top-2 has 12 significant system differences and adaptive coverage has 10; this is not a claim of 10 statistically significant ranking reversals. Bootstrap draws condition on saved fitted runs/calibration sets. MNLI is a three-class boundary comparison, not one of the main 12.

`risk.csv` counts pooled repeated seed decisions, not independent students. Review includes empty and multi-label sets. `single_risk` is undefined/blank when there are no singleton predictions. B90 uses true labels and is a descriptive diagnostic, unlike selecting a threshold at a given budget without labels.

Original input hashes in the audit records require local original files for verification. Public numeric-export hashes are in `frozen/export_manifest.json`. The standalone public verifier does not change either set of hashes.
