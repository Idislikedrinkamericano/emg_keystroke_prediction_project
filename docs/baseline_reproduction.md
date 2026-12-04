# Course TDS baseline reproduction

## Provenance and scope

The baseline source, configuration, dependency files, setup notebook, and license
were imported from [Calvin-Pang/emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty)
at commit `376923bcb4892d8cddae0ca7cd3d472ae11d93aa`.
The imported model, preprocessing, CTC loss, CER metric, and course data split are
unchanged. The root README describes our team project. Pretrained checkpoints and
language-model binaries are not included; the first reproduction uses greedy CTC
decoding and trains from scratch.

**Status: reproduced.** The first 40-epoch run achieved **22.82% validation CER**
and **24.85% held-out test CER**. See the [measured results and learning
curves](../results/tds_89335547_seed1501_40ep/README.md) for the exact run records.

## Cloud prerequisites

Redeem the course education credit in Google Cloud, associate the project with
the education billing account, and check global and regional GPU quotas. Use one
GPU for this first baseline. Verify `nvidia-smi` on the VM before installing the
Python environment. The commands below target a Linux VM with Python 3.10 and a
working NVIDIA driver; they do not create a VM or alter billing settings.

## Environment

Run from the repository root in a terminal on the Ubuntu 22.04 GPU VM. The setup
script uses the system Python 3.10/3.11, separately from the DLVM conda Python:

```bash
bash scripts/setup_baseline_vm.sh
source .venv/bin/activate
```

The course requirements pin PyTorch 2.3.0, torchaudio 2.3.0, Lightning 1.8.6,
and torchmetrics 0.11.4. Use a separate environment rather than replacing an
existing environment. The original upstream decoder imported KenLM even for greedy decoding; the integrated decoder now imports it only when a language-model decoder needs it. The setup script still builds the full upstream dependency set. Its source build requires a C++ toolchain and
CMake and the Python development headers (`Python.h`). If absent on an Ubuntu VM,
the setup script installs `build-essential`, `cmake`, `python3-venv`, and
`python3-dev` through the OS package manager before building the dependencies.

## Single-subject data

Use the [course Box download](https://ucla.box.com/s/3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg)
for subject `89335547`, rather than downloading the full multi-subject dataset.
Extract the files on the VM. `DATA_DIR` below means the directory containing
the `.hdf5` session files directly.

Alternatively, download all 18 files directly on the VM. The manifest records
the file IDs and names visible in the course's publicly shared Box folder. The
downloader verifies each response's byte count and HDF5 signature before
completing the file; it does not require a Box account or token.

```bash
/usr/bin/python3 scripts/download_baseline_data.py --data-root data/89335547
```

Keep `config/user/single_user.yaml` unchanged: it specifies 16 training sessions,
one validation session, and one test session.

```bash
python scripts/check_baseline_data.py --data-root /path/to/DATA_DIR --verify-hdf5
```

## 1. Smoke run

This trains on only two batches and validates on two batches. It does not evaluate
the test set and must not be reported as baseline performance.

```bash
python scripts/run_baseline.py smoke \
  --data-root /path/to/DATA_DIR \
  --run-dir logs/tds_smoke_seed1501
```

## 2. Full baseline training

The first baseline uses 40 epochs, batch size 32, seed 1501, and the course
preprocessing, TDS architecture, and greedy decoder. The course default is 150
epochs; this command explicitly sets 40, matching the guideline's example budget.
The reported reference of about 30% validation CER is not a guaranteed result.

```bash
python scripts/run_baseline.py train \
  --data-root /path/to/DATA_DIR \
  --run-dir logs/tds_40ep_seed1501
```

Select the checkpoint with the lowest validation CER. The runner saves its path
in `results.json` as `best_checkpoint`. Test batches are disabled during training.
If GPU memory requires reducing batch size, record that change with
`--batch-size 16` (or a smaller value) and use a distinct run directory.

## 3. Final evaluation

Only after selecting the model using validation results, evaluate that checkpoint:

```bash
python scripts/run_baseline.py evaluate \
  --data-root /path/to/DATA_DIR \
  --checkpoint /absolute/path/to/best.ckpt \
  --run-dir logs/tds_40ep_seed1501_final
```

This preserves the upstream test protocol: batch size one and the whole test
session at once. Validation and test metrics are exported to `results.json`.

Each run also saves `run_metadata.json`, `environment.txt`, `console.log`, and
Hydra configuration snapshots under its run directory. Use a new directory for
each run; the runner refuses to overwrite an existing run. A `--dry-run` prints
the command without requiring downloaded data or starting training.

Use `tmux` or another persistent session for a long SSH training run. After
training, save the outputs and stop the GPU VM when it is no longer needed.

## What to commit after reproduction

Commit source code, commands/configuration, the measured result summary, training
curves, and environment/provenance information. Create a small `results/` entry
only after the real run is complete. Raw data, full logs, virtual environments,
and checkpoint binaries are ignored by Git. Keep the checkpoint in separate
storage and document its location for the team.
