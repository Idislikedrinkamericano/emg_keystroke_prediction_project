# TDS training data efficiency at 4,800 updates

The 4- and 8-session TDS models were trained from scratch on subject `89335547`
with batch size 32, seed 1501, the course preprocessing and augmentation, and
greedy CTC decoding. They use the same nested [session lists and durations][subsets]
as the BiLSTM experiment. The official validation and test sessions are shared
across all conditions.

Each reduced-data model trained for 4,800 optimizer updates. Validation ran
every 120 updates, and the checkpoint with the lowest validation CER was used
for final test evaluation. The update-based learning-rate schedule was checked
against the original full-data TDS schedule at every update. The 16-session TDS
reference completed 40 epochs of 120 updates each.

| Training sessions | EMG minutes | TDS validation CER | TDS test CER | BiLSTM test CER |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 68.13 | 35.42% | 36.22% | 31.14% |
| 8 | 129.81 | 27.05% | 28.36% | 29.93% |
| 16 | 256.14 | 22.82% | 24.85% | 28.57% |

From 16 to 4 sessions, test CER changed by +11.37 percentage points for
TDS and +2.57 points for BiLSTM. These are measurements from one
subject, one nested set of training sessions, and one training seed.

![Test CER at a matched optimizer update budget](cer_vs_training_sessions.png)

The two new runs used an NVIDIA L4, PyTorch 2.3.0 with CUDA 12.1, and Lightning
1.8.6. The training source is commit `2f5b1245da863a949a777b919647a93967acd5da`. The [full-data TDS
record](../tds_89335547_seed1501_40ep/README.md) and the [BiLSTM comparison
at 4,800 updates](../member3_matched_steps_seed1501_4800steps/README.md) provide
the reference measurements.

The [summary CSV](summary.csv) and [validation traces](validation_curves.csv)
contain the exact measurements. Each reduced-data folder contains training and
evaluation metadata, Hydra overrides, and the selected checkpoint hash. The
[backup manifest](backup_manifest.json) records the separately saved weights
and complete logs.

Use the [course setup guide](../../docs/baseline_reproduction.md) to prepare the
environment and data. To reproduce the 8-session run from the repository root,
point `DATA_DIR` to the folder of course HDF5 files and run the following
commands. Set `sessions=4` for the other subset.

```bash
sessions=8
subset="results/member3_matched_steps_seed1501_4800steps/subsets/train_${sessions}_sessions.json"
run="logs/tds_matched_${sessions}"
python scripts/run_baseline.py train --variant tds --match-full-data-steps \
  --train-sessions-file "$subset" --data-root "$DATA_DIR" --run-dir "$run/training"
checkpoint="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$run/training/results.json")"
python scripts/run_baseline.py evaluate --variant tds --match-full-data-steps \
  --train-sessions-file "$subset" --data-root "$DATA_DIR" --run-dir "$run/evaluation" \
  --checkpoint "$checkpoint"
```

[subsets]: ../member3_matched_steps_seed1501_4800steps/subsets/subset_manifest.json
