# Report materials for sEMG keystroke prediction

**Prepared by dunken.**

The course TDS-CTC baseline achieved the lowest held-out test CER at **24.85%**. The default BiLSTM reached **28.57%**, and disabling training augmentation reduced it to **25.68%**. In the matched-update BiLSTM comparison, the 4- and 8-session models achieved **31.14%** and **29.93%** test CER, respectively.

## Methods

- **Data.** Course subject `89335547`, bilateral wrist sEMG recorded at 2 kHz with 16 channels per wrist. The full course split has 16 training sessions, one validation session, and one held-out test session. The nested 4-, 8-, and 16-session training subsets are fixed by the same session manifest in both data-efficiency protocols. The percentages by session count are 25%, 50%, and 100%, corresponding to approximately 26.60%, 50.68%, and 100% of recorded training duration. [Subset manifest](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/member3_matched_steps_seed1501_4800steps/subsets/subset_manifest.json)
- **Models.** The course TDS-CTC baseline is compared to a two-layer BiLSTM-CTC with 256 hidden units per direction. The recurrent models use the course log-spectrogram frontend and rotation-invariant per-wrist MLPs, followed by the recurrent encoder and CTC classifier. Spectrograms use a 64-sample FFT and a 16-sample hop. Training windows span 4 s with 900 ms of preceding and 100 ms of following context.
- **Optimization and ablations.** Full-data models train from scratch for 40 epochs with batch size 32 and seed 1501, using Adam with peak learning rate 0.001, linear warmup, and cosine decay. The unidirectional setting keeps 256 hidden units and reduces total parameters from 4.14M to 2.01M. The augmentation ablation jointly removes training-window jitter, random band rotation, temporal alignment jitter, and SpecAugment.
- **Evaluation.** Select the lowest-validation-CER checkpoint and run greedy CTC decoding on the whole held-out session. CER is the total number of character substitutions, insertions, and deletions divided by reference characters, expressed as a percentage. The TDS run used an NVIDIA L4, and recurrent runs used a Colab NVIDIA T4. Hardware differs, so wall-clock figures are recorded for reproducibility without using them as an architecture speed benchmark.

## Architecture and augmentation results

| Full-data condition | Trainable parameters | Validation CER | Test CER | Source |
| --- | ---: | ---: | ---: | --- |
| Course TDS-CTC | — | 22.82% | 24.85% | [Record](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/baseline/tds-reproduction/results/tds_89335547_seed1501_40ep/measured_metrics.json) |
| BiLSTM-CTC | 4,135,331 | 29.53% | 28.57% | [Record](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/bilstm/evaluation/attempt-20261202T005416835711/results.json) |
| Unidirectional LSTM-CTC | 2,008,739 | 100.00% | 100.00% | [Record](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/unidirectional/evaluation/attempt-20261202T015925202333/results.json) |
| BiLSTM-CTC without augmentation | 4,135,331 | 23.39% | 25.68% | [Record](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/no_augmentation/evaluation/attempt-20261202T025558280641/results.json) |

The default BiLSTM's test CER is **3.72 percentage points** above TDS. Disabling augmentation reduces the BiLSTM's test CER by **2.90 points**, leaving a **0.82-point** gap to TDS. This joint ablation measures the effect of the augmentation bundle in a single run. Testing its components individually or repeating the run across seeds would be necessary to estimate component effects or run-to-run variation.

## BiLSTM data efficiency under two training budgets

| Training sessions | EMG minutes | Updates at 40 epochs | Validation / test CER at 40 epochs | Validation / test CER at 4,800 updates |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 68.13 | 1,280 | 100.00% / 100.00% | 31.35% / 31.14% |
| 8 | 129.81 | 2,440 | 99.11% / 99.18% | 29.93% / 29.93% |
| 16 | 256.14 | 4,800 | 29.53% / 28.57% | 29.53% / 28.57% |

The fixed-epoch budget yielded 1,280, 2,440, and 4,800 optimizer updates for 4, 8, and 16 sessions. In the matched-update runs, both reduced subsets trained for 4,800 updates. Learning rate follows the full-data schedule at each update, and validation runs every 120 updates. The full-data reference is reused in both comparisons.

Under the matched schedule and update budget, 4 and 8 sessions are **2.57** and **1.36 percentage points** above full data on the held-out session. The large difference between the two protocols motivates reporting the update budget and learning-rate schedule alongside the data fraction. The comparison changes both the update count and the schedule experienced per update relative to the 40-epoch runs. It supports a single-subject, single-seed conclusion for these fixed subsets.

![Test CER by training budget](test_cer_by_training_budget.svg)

![Validation CER by optimizer updates](validation_cer_by_updates.svg)

## TDS and BiLSTM at 4,800 updates

Both models use the same nested training subsets, validation session, and
held-out test session. Each reduced-data run follows its full-data learning-rate
schedule by optimizer update, validates every 120 updates, and selects the
lowest-validation-CER checkpoint for testing. The 16-session rows reuse the
full-data runs, which completed 4,800 updates in 40 epochs.

| Training sessions | EMG minutes | TDS validation CER | TDS test CER | BiLSTM validation CER | BiLSTM test CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 68.13 | 35.42% | 36.22% | 31.35% | 31.14% |
| 8 | 129.81 | 27.05% | 28.36% | 29.93% | 29.93% |
| 16 | 256.14 | 22.82% | 24.85% | 29.53% | 28.57% |

TDS had the lower test CER with 8 and 16 sessions. With 4 sessions, BiLSTM
had the lower test CER by **5.08 percentage points**. From 16 to 4 sessions,
test CER increased by **11.37 points for TDS** and **2.57 points for BiLSTM**.
This smaller increase measures BiLSTM's lower sensitivity to reduced training
data on this subject and these subsets.

![TDS and BiLSTM test CER by training sessions](../tds_matched_steps_seed1501_4800steps/cer_vs_training_sessions.png)

[Comparison CSV](../tds_matched_steps_seed1501_4800steps/summary.csv) ·
[Run records and reproduction commands](../tds_matched_steps_seed1501_4800steps/README.md)

## Error analysis and metric convention

| Full-data condition | Substitutions | Insertions | Deletions |
| --- | ---: | ---: | ---: |
| Course TDS-CTC | 16.47% | 2.51% | 5.88% |
| BiLSTM-CTC | 18.61% | 2.55% | 7.41% |
| Unidirectional LSTM-CTC | 0.00% | 0.00% | 100.00% |
| BiLSTM-CTC without augmentation | 16.58% | 2.25% | 6.85% |

The metric implementation calls `Levenshtein.editops(prediction.text, target.text)`. For the report's reference-to-prediction convention, use raw `DER` for insertions and raw `IER` for deletions. Substitution rates and CER totals are unaffected by the direction. [Baseline metric implementation](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/baseline/tds-reproduction/emg2qwerty/metrics.py)

The unidirectional full-data run and the 4-session fixed-epoch run returned empty held-out decoded text, as established by 100% reference-to-prediction deletions and zero insertions or substitutions. The 8-session fixed-epoch output length was about 0.82% of the reference, derived from the net difference between insertions and deletions. The unidirectional result also coincides with a reduction in parameter count, so the comparison alone does not isolate the effect of removing future context. The largest component of the no-augmentation gain over default BiLSTM was the reduction in substitution errors, approximately **2.03 percentage points**.

For TDS at 4,800 updates, reducing the training set from 16 to 4 sessions
increased test deletions by **6.68 percentage points** and substitutions by
**4.65 points**. Insertions rose by 0.04 points. Deletions contributed the
largest share of the 11.37-point CER increase.
[Full-data evaluation](../tds_89335547_seed1501_40ep/evaluation/results.json) ·
[4-session evaluation](../tds_matched_steps_seed1501_4800steps/train_4_sessions/evaluation/results.json)

## Source records and limitations

- [TDS reproduction](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/tree/baseline/tds-reproduction/results/tds_89335547_seed1501_40ep)
- [Full-data BiLSTM and ablations](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/summary.json)
- [Fixed-epoch data efficiency](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/member3_data_efficiency_seed1501_40ep/summary.json)
- [Matched-update data efficiency](https://github.com/Idislikedrinkamericano/emg_keystroke_prediction_project/blob/bilstm/results/member3_matched_steps_seed1501_4800steps/summary.json)
- [TDS matched-update data efficiency](../tds_matched_steps_seed1501_4800steps/README.md)
- [Machine-readable metrics and validation traces](report_data.json)

All headline values are from one subject and one seed. The test set comprises one held-out session. The data-efficiency comparisons use one set of nested subsets and reuse the full-data run for each model.
