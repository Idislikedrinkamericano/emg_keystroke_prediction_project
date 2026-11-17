# Measured course TDS baseline

This run trained the course TDS model from scratch for 40 epochs on subject
`89335547`, using the unchanged course split: 16 training sessions, one validation
session, and one held-out test session. Training and final evaluation completed
on November 17, 2026. These are measured results from this project.

| Split | CER (%) | CTC loss |
| --- | ---: | ---: |
| Validation | 22.8179 | 0.742157 |
| Held-out test | 24.8541 | 0.788978 |

CER is character error rate; lower is better. The checkpoint was selected by the
lowest validation CER, at **epoch 36** (zero-based epoch 35, optimizer step 4320).
All 40 training epochs completed. Test batches were disabled during training;
the selected checkpoint was then evaluated once on the whole test session using
the upstream batch-size-one test protocol. No test result was used for selection.

## Configuration and provenance

- Training source: commit `47d2461853d80279c7c822f966f6d5400a034c3a`, clean worktree.
- Course baseline: [Calvin-Pang/emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty),
  commit `376923bcb4892d8cddae0ca7cd3d472ae11d93aa`.
- Model, preprocessing, CTC loss, metric code, and split are unchanged from that
  baseline. The explicit training budget is 40 epochs; the course default is 150.
- Seed `1501`, training batch size `32`, four data workers, greedy CTC decoder.
  No pretrained weights or language-model decoding were used.
- One NVIDIA L4; Google Cloud `g2-standard-4` (4 vCPU, 16 GB RAM), Ubuntu 22.04.
- Python 3.10.12, PyTorch 2.3.0+cu121, CUDA runtime 12.1, Lightning 1.8.6.
- Training plus post-training validation: **1,787.68 seconds** (29m 47.68s).
  Separate final validation/test evaluation: **20.83 seconds**. These durations
  exclude VM provisioning, environment installation, and file transfers.

This is one run with one seed; it does not estimate variation across seeds.
The [reproduction guide](../../docs/baseline_reproduction.md) gives setup,
download, training, and evaluation commands.

## Evidence and curves

- [Measured metrics and evaluated checkpoint SHA-256](measured_metrics.json).
- [Training result](training/results.json), [run record](training/run_metadata.json),
  [environment](training/environment.txt), and
  [Hydra configuration](training/hydra_configs/config.yaml).
- [Final evaluation result](evaluation/results.json),
  [run record](evaluation/run_metadata.json), and
  [Hydra configuration](evaluation/hydra_configs/config.yaml).
- [Runtime and GPU details](runtime.json), [NVIDIA driver report](nvidia-smi.txt),
  and [KenLM source archive hash](kenlm_source.json).
- [All exported TensorBoard scalars](training_scalars.csv) and
  [plotting script](plot_learning_curves.py).

The raw evaluation result retains the upstream callback's empty `best_checkpoint`
field because that invocation only evaluates. The actual evaluated checkpoint is
recorded in `measured_metrics.json` and in the evaluation command in the run record.

![Training and validation learning curves](learning_curves.png)

Both y axes use logarithmic scales so the early CTC initialization and later
convergence remain visible. CER can exceed 100% when insertions are numerous.
The curves exclude the extra validation pass after loading the selected model.
The CSV retains all logged measurements, including that final validation pass.

To regenerate this image with Matplotlib:

```bash
python results/tds_89335547_seed1501_40ep/plot_learning_curves.py
```

## Checkpoint backup

Weights, complete TensorBoard/console logs, and setup logs are retained separately
from Git in `baseline_run_backup.tar.gz`. Its size is 117,843,217 bytes. See the
[backup manifest](backup_manifest.json) for the local/VM locations and SHA-256
hashes. The archive and the selected checkpoint inside it were verified after
download. Raw HDF5 data and checkpoint binaries are excluded from this repository.
