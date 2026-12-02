# BiLSTM-CTC and ablation results

The three Colab runs use subject **89335547** and the course split of 16 training sessions, one validation session, and one held-out test session. Each model was trained for 40 epochs with batch size 32 and seed 1501. The checkpoint with the lowest validation CER was selected before evaluating on the held-out session. Evaluation uses greedy CTC decoding.

| Experiment | Validation CER | Test CER | Parameters |
| --- | ---: | ---: | ---: |
| Course TDS baseline | 22.82% | 24.85% | |
| Two-layer BiLSTM | 29.53% | 28.57% | 4,135,331 |
| Unidirectional LSTM | 100.00% | 100.00% | 2,008,739 |
| BiLSTM with training augmentation disabled | 23.39% | 25.68% | 4,135,331 |

The unidirectional condition switches off bidirectionality while keeping 256 hidden units per direction. Its parameter count changes alongside the available temporal context. Its 100% CER warrants inspection of the training and decoding behavior before drawing conclusions about the architecture.

The augmentation condition disables training-window jitter, band rotation, temporal alignment jitter, and SpecAugment together. Its test CER was 2.90 percentage points below the default BiLSTM in this run. These are single-seed results.

The Colab run exported summary.csv and summary.json, with per-condition training and independent evaluation records, Hydra configurations, environment details, and TensorBoard files. Smoke results validate execution and use only a few batches. The TDS reference is recorded separately under results/tds_89335547_seed1501_40ep on the baseline branch.

The notebook at the repository root bundles the source and obtains the course data from UCLA Box. Saved checkpoint paths in the original JSON refer to the Colab Drive mount used during training. The trained weights are available in the following Drive directories.

| Experiment | Best checkpoint | Drive folder |
| --- | --- | --- |
| BiLSTM | epoch=39-step=4800.ckpt | [Checkpoints](https://drive.google.com/drive/folders/1RVgXFsD7vU8sZ-YuEjLccK4levN2162O) |
| Unidirectional | epoch=1-step=240.ckpt | [Checkpoints](https://drive.google.com/drive/folders/1cZZosZJIdtZkPEj5EtPuZ6FkHaxa7HjA) |
| No augmentation | epoch=38-step=4680.ckpt | [Checkpoints](https://drive.google.com/drive/folders/1tkZMHckXXqjm5mzDjzISvS4d7he4JvCF) |

[Original Colab outputs](https://drive.google.com/drive/folders/1kFynmXzFJZIhXdu0lYwdUcsfXobLs8LZ)
