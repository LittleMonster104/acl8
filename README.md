# Reproducibility and evidence boundaries

## 1. Numeric verification included in the public folder

Run from the repository root:

```bash
python scripts/verify_frozen.py
python code/test_qba.py MathTests
python code/test_qba_allocation.py
```

These commands require NumPy, SciPy, scikit-learn and pandas (see the pinned analysis requirements). They do not download data, train models or alter saved results. `verify_frozen.py` uses the original coverage/allocation functions with a reader redirected to `frozen/experiments/` in that process only.

The exported archives preserve numeric values. Unicode question strings are replaced by consecutive, **archive-local** group codes from sorted factorisation, preserving cluster equality and sorted order within that archive. They are not shared student identifiers. Existing object/pickled arrays were omitted without unpickling; these include some question and ID fields in old Mohler and prompt runs. This limits what identity alignment can be checked publicly. Export hashes differ from the original hashes by design, and both are recorded. Numeric arrays and public benchmark row ordering may remain linkable, so this is text removal/data minimisation, not a guarantee of anonymity.

The standalone verifier checks the four primary settings and the MNLI/Mohler boundary point estimates against the frozen CSVs, all singleton-risk rows and 62 log-domain/direct-power saturation checks. It does not rerun the 4,000 bootstrap draws or the exact integer-cross-product calculation. Those implementations and their frozen results remain available in the original analysis scripts.

## 2. Full audit with original local inputs

The handoff contains a separate `local_only` sibling with original data and experimental records. Do not publish it. From this repository root, the optional restoration helper copies these into the expected ignored paths and refuses conflicting content:

```bash
python scripts/restore_local_inputs.py --source ../local_only
python code/test_qba.py
```

The second command additionally checks original hashes, raw row/question isolation, and frozen audit consistency. It requires the full benchmark files with their original row order. All original files copied by the restoration helper remain excluded by `.gitignore`.

For a deliberate **analysis rerun**, these original scripts overwrite the corresponding generated reports. Make a separate working copy first if preserving the release snapshot:

```bash
python code/qba_audit.py --suffix strict
python code/qba_audit.py
python code/qba_verify_strict.py
python code/qba_allocation.py
```

They perform audit computation from saved probabilities, not new training. `qba_render.py` can separately render research-rewrite tables/plots from the audited JSON; it also modifies generated assets and is not run by the packaging checks. Research-rewrite table numbering does not match the V5.1 submission. The manuscript has inline tables and is not included in this experiment-only folder.

## 3. Training and inference are separate, not newly verified here

The main entry points are `train_neural.py`, `run_main_v4.py`, `llm_probs.py`, `scientsbank_ud_llm.py`, `v5_mohler_cv.py`, `v5_mohler_llm.py`, `mnli_genre_shift.py`, `mnli_external.py`, and `v5_prompt_robustness.py`. Original scripts are preserved, not silently modernised. Some headers and defaults describe earlier development protocols. Use the saved primary configuration and the current paper rather than treating every historical docstring as current methodology.

Primary strict encoder runs use question-disjoint train/validation/calibration partitions, 6 epochs, batch size 16, learning rate 2e-5, calibration fraction 0.1, validation fraction 0.1, and nondeterministic CUDA execution. Max length is 96 on Beetle and 144 on SciEntsBank. Seeds are 0–4 on Beetle and 0–2 on SciEntsBank. Saved configurations are in `configs/primary_encoder_runs.json`.

Examples for a **new output suffix** (not run during packaging):

```bash
python code/run_main_v4.py --settings beetle:test_ua,beetle:test_uq --models roberta-base --seeds 0,1,2,3,4 --device cuda --max-len 96 --epochs 6 --cal-frac 0.1 --suffix reproduction --dry-run
python code/run_main_v4.py --settings scientsbank:test_uq,scientsbank:test_ud --models roberta-base --seeds 0,1,2 --device cuda --max-len 144 --epochs 6 --cal-frac 0.1 --suffix reproduction --dry-run
```

Remove `--dry-run` only when intentionally starting training. The audit accepts `--suffix reproduction` for those new encoder runs. Model loading is primarily offline from `models/`; obtain models under their own terms. Local folder names include `roberta-base`, `roberta-large-mnli`, `Qwen__Qwen2.5-1.5B-Instruct`, and `Qwen__Qwen2.5-7B-Instruct`. No model weights or adapters are included. Exact original model revisions and a complete training software lockfile were not captured by the supplied artifacts, so bitwise training reproduction is not promised. `requirements-training.txt` is explicitly not a verified training environment.

Qwen calibration row identities were not saved in every original archive. Reconstructing them from the historical RNG and matching label sequences is weaker than verifying saved original IDs. Neither packaging nor text-free export removes this limitation.

## 4. Legacy scripts and absent reports

The complete original Python source collection is retained to avoid losing appendix and pilot implementations. It includes obsolete orchestration, manuscript utilities, smoke-test probes and negative/exploratory pilots. Many historical report generators expect reports or manuscript files not present in this experiment-only handoff; they are **not** all certified standalone commands. The supported verified entry points are those in section 1, and original full-data tests in section 2. A script inventory is in `docs/code_inventory.json`.

Current paper figures, manuscript/PDF and original artwork are not copied or modified. Saved table fragments are evidence artifacts, not proof that every historical row supports the current main claim.
