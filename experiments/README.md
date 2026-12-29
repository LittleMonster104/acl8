# Experiment inputs

This directory is intentionally empty of original records in the public candidate.
Original predictions may contain full question text, dataset row IDs, object/pickled arrays and machine paths. Do not commit them directly.

Numeric-only derivatives used by `scripts/verify_frozen.py` are under `frozen/experiments/`. The original filenames/relative run hierarchy are preserved there, but exported bytes differ and text fields have been removed or recoded. See `frozen/export_manifest.json` for the exact differences.

Full local restoration creates ignored files here. The old workspace `experiments/README.md` was an obsolete pre-experiment template and was deliberately not used as a description of this release.
