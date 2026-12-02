# BiLSTM training data efficiency at 4,800 updates

The 4- and 8-session models train from scratch on the same nested subsets used in the 40-epoch experiment. Both runs use the default BiLSTM and training augmentation, batch size 32, seed 1501, and the course validation and test sessions. Training stops at 4,800 optimizer updates. Validation runs every 120 updates, and the learning-rate schedule matches the full-data run at the same update. The lowest-validation-CER checkpoint is evaluated on the held-out test session. The 16-session result is reused from the original full-data run.

| Training sessions | EMG minutes | Validation CER at 4,800 steps | Test CER at 4,800 steps | Test CER at 40 epochs |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 68.13 | 31.35% | 31.14% | 100.00% |
| 8 | 129.81 | 29.93% | 29.93% | 99.18% |
| 16 | 256.14 | 29.53% | 28.57% | 28.57% |

With matched updates and schedule, the 4- and 8-session runs were 2.57 and 1.36 percentage points above the 16-session reference on the held-out test set. These results reflect one subject, one subset selection and one training seed.

The CSV and JSON contain measured CERs and links or relative paths to their source. Per-condition folders include run metadata, training and evaluation records, and Hydra configs. The subset manifest records the exact session files. The root-level Notebook bundles the runnable code and fetches the course data from UCLA Box.

[Original Colab outputs](https://drive.google.com/drive/folders/1Aa73wO9qugU1y15iKPipMWswvWPPT3U4) · [4-session weights](https://drive.google.com/drive/folders/1GzlzkbHDL9KiQDygEyWlglFVA4Lc-uZ-) · [8-session weights](https://drive.google.com/drive/folders/1Z2kxptLjQf48s62y481MtLxbnlUvY4Gg) · [16-session reference](https://drive.google.com/file/d/1-RXbeUzomgzI7pJ1bjOLiSBmxHKfCwjH/view)
