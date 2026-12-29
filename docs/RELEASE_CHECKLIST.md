# Release checklist

This folder is an **upload candidate**, not permission to publish automatically.

## Packaging controls already applied

- Original workspace files were copied, not moved or deleted.
- No model/checkpoint weights, cache files, AppleDouble sidecars, compiled Python or corpus text were included in `github_upload`.
- Frozen probability exports contain only numeric arrays; readable question strings were recoded to local group numbers, raw string IDs removed, object/pickled arrays omitted without loading.
- Primary encoder configs omit machine paths. Original metric records and split IDs remain local-only.
- Original/export file fingerprints, dataset inventory, analysis dependency versions and a standalone numeric verifier are provided.
- No git init, commit, push, repository creation or upload was performed.

## Author decisions still required before public upload

- [ ] Choose a software license after confirming code ownership/contributor permissions. No license was added on your behalf. Without an explicit grant, others do not automatically have permission to reuse the code.
- [ ] Confirm rights to release derived probabilities, labels and aggregate outputs under each dataset/model's terms. Absence of answer text does not resolve all licensing conditions.
- [ ] Review whether numeric arrays and preserved row order permit linkage to public student answers; this is not a guarantee of anonymity or differential privacy.
- [ ] Confirm dataset provenance and revisions, especially Mohler and historical ASAG2024; document a lawful acquisition/preprocessing recipe if offering full public training reproduction.
- [ ] Confirm model revisions and actual training package versions. Config-file `transformers_version` is not reliable evidence of the version that ran the experiment.
- [ ] If anonymous ACL review is ongoing, use an appropriate anonymous artifact repository and remove identifying GitHub account/commit metadata. This packaging does not anonymise a future account or its history.
- [ ] Review legacy scripts and tables; do not present exploratory pilots as independently verified support for the main protocol.
- [ ] Create a repository from `github_upload` only, not its parent. Never upload `local_only`, original corpora, split UID lists or model caches.
- [ ] Run `git status --short` and inspect staged files before any future commit. `.gitignore` does not protect files already tracked or archives uploaded directly via a browser.

The local private-data backup is deliberately outside this repository root. The public ZIP contains only `github_upload/`.
