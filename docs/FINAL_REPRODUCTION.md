# Final reproduction and verification

## Quick checks without data or weights

From the repository root:

```bash
python scripts/audit_submission.py
python -m scripts.verify_models
```

The first command requires only Python's standard library. It checks subset identity, nesting and held-out separation, verifies CER error-component sums, and compares the data-efficiency summaries with the independent evaluation JSON records. It exports `results/submission_audit/reference_to_prediction_metrics.csv` without rewriting the original outputs.

The second command requires the model dependencies in `requirements.txt`, including `lightning-bolts` for the scheduler comparison. It checks actual TDS/BiLSTM/unidirectional forward and CTC backward passes, variable-length BiLSTM padding behavior, the inherited metric convention, parameter counts, and all 4,800 updates against the original Bolts scheduler class. These are synthetic-input checks, not measured CER reproduction. The recorded local environment used macOS CPU, Python 3.11, PyTorch/torchaudio 2.3.0, Lightning 1.8.6, torchmetrics 0.11.4, NumPy 1.26.4, and Bolts 0.7.0. Use `setuptools==69.5.1` with this older Lightning version.

## Dataset and trained-model evaluation

Follow `docs/baseline_reproduction.md` to obtain subject 89335547 and validate all 18 course sessions. See `results/README.md` and the two member3 result READMEs for existing Drive checkpoint folders. The TDS backup locations/hashes are in the baseline and matched-step `backup_manifest.json` files. They are backup records, not remotely verified download links.

To evaluate a retrieved full-data BiLSTM checkpoint:

```bash
python scripts/run_baseline.py evaluate --variant bilstm \
  --data-root /absolute/path/to/data \
  --checkpoint /absolute/path/to/best.ckpt \
  --run-dir logs/final_bilstm_verification
```

Use `--variant no_augmentation`, `--variant unidirectional`, or `--variant tds` for the corresponding checkpoint. Use distinct output directories. For a reduced-data matched-update model:

```bash
python scripts/run_baseline.py evaluate --variant bilstm --match-full-data-steps \
  --train-sessions-file results/member3_matched_steps_seed1501_4800steps/subsets/train_4_sessions.json \
  --data-root /absolute/path/to/data \
  --checkpoint /absolute/path/to/best.ckpt \
  --run-dir logs/final_bilstm_4session_verification
```

Replace `bilstm` with `tds` for the matching TDS model. For independent retraining, use `train` rather than `evaluate`, remove `--checkpoint`, and preserve the full-data update schedule and batch size. Training commands already appear in the TDS matched-step README and recurrent notebooks.

## Before submitting

- Retrieve and verify external weights if submitting pretrained evaluation artifacts; do not assume that a hash or local Windows path makes the binary accessible to graders.
- Confirm checkpoint-folder access from the intended recipient account. No access permissions were changed during this final audit.
- If weights are unavailable, the source/configuration supports retraining, but the final local audit must not be described as independent inference reproduction.
- Do not rerun hyperparameter selection against the test set. Preserve the original validation-based selection.

## Report build

The `report/` folder contains the official NeurIPS 2024 style, `main.tex`, and its figure. Build from that directory with PDFLaTeX twice, or upload the report source ZIP to Overleaf. The main text occupies five pages; statements and references start on page six. No reduced fonts or margins were used to meet the seven-page limit.
