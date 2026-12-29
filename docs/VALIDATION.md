# Packaging validation

Run locally on 2026-12-19 with Python 3.13.5 and the versions in `requirements.txt`.

## Public numeric-only folder

- `python scripts/verify_frozen.py`: PASS. 122 export hashes and numeric-only field schemas; 84 model-budget rows; all LAC/B2 singleton-risk rows; 62 scaling checks. Four primary settings plus MNLI/Mohler boundary point estimates matched the saved outputs.
- `python code/test_qba.py MathTests`: PASS, 6 tests.
- `python code/test_qba_allocation.py`: PASS, 4 tests.

## Complete local-only backup

- All 469 copied original data/experiment files matched their SHA-256 and size records.
- Full `test_qba.py`: PASS, 9 tests including the three original-data/archive tests. For this non-destructive packaging check, `cgap.data.PUB`, `qba_audit.PUB`, `qba_audit.ROOT` and `qba_audit.EXP` were redirected in memory to the sibling `local_only` backup, and `qba_audit.OUT` to the public frozen reports. No original files or frozen reports were overwritten, and no raw inputs were restored into the public folder. The restoration helper offers the equivalent expected directory layout for later local use.

## Release-copy change

Only `code/build_overleaf_zip.py` differs from its source copy: author-specific terms in an anonymity-check blacklist were removed, retaining generic path/email-pattern checks. This is a packaging utility, not numerical experiment logic. The original workspace file is unchanged. All other copied experimental Python scripts are byte-identical to their originals.

## What was not performed

No training, LLM inference, bootstrap rerun, new experiments, plot generation, exact integer-cross-product rerun, independent upstream license verification, new dataset download, or external publication. Source files were syntax parsed; this does not mean all 112 original scripts were executed or that all legacy dependencies/reports are supplied.

The 10 public tests and full 9-test run overlap in six mathematical tests; these are not 19 independent tests. The unique test count is 13, plus the standalone export/result checker.
