# Dataset inventory (no raw corpus text in this upload folder)

`dataset_manifest.json` records relative paths, row counts, schema, sizes and SHA-256 for the 13 public benchmark parquet files found in the workspace. These are byte-level fingerprints, not download URLs or permissions.

- Beetle and SciEntsBank: existing loader cites `nkazi/Beetle` and `nkazi/SciEntsBank` on Hugging Face. Its header reports CC-BY-4.0, but this handoff does not independently verify the complete upstream rights chain. The manifest provides the inferred landing pages, not a fabricated pinned revision.
- MNLI: existing scripts cite `nyu-mll/glue`, configuration MNLI. The train parquet is retained only in the local backup; external analyses use matched/mismatched validation files.
- Mohler cleaned open-ended data and the historical ASAG2024 file: the exact download source and preprocessing revision are not recorded in the available local provenance. Authors must confirm them before a public fresh-download workflow can be called complete.
- The deprecated `data/raw/gaps_answers` copy and derived text-containing pilot datasets are local-only. A source manifest explicitly says that the former has no confirmed redistribution license and was not used in the current paper.

To reproduce with the author's existing lawful research copies, see `scripts/restore_local_inputs.py` and `docs/REPRODUCIBILITY.md`. No source corpus text or row-ID map is supplied in this folder. Do not solve a hash mismatch by changing a saved reference hash: investigate dataset revision and row ordering first.

A complete fresh-machine data downloader is intentionally **not claimed**. Exact revisions and provenance for all files are not recoverable from the supplied workspace. The local-only handoff preserves original bytes for the author, while the public candidate can independently verify numeric predictions without those texts.
