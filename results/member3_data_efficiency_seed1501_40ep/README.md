# BiLSTM training data efficiency

The experiment uses nested subsets of subject 89335547's 16 course training sessions. Subset selection uses seed 1501, and the selected session IDs are recorded in `subsets/subset_manifest.json`. All conditions use the same course validation and test sessions.

The new 4- and 8-session BiLSTM models start from scratch with the default augmentation, greedy CTC decoding, batch size 32, seed 1501, and 40 training epochs. The checkpoint with the lowest validation CER is used for final testing. The 16-session row reuses the earlier default BiLSTM run.

| Training sessions | EMG minutes | Validation CER | Test CER |
| ---: | ---: | ---: | ---: |
| 4 | 68.13 | 100.00% | 100.00% |
| 8 | 129.81 | 99.11% | 99.18% |
| 16 | 256.14 | 29.53% | 28.57% |

Both reduced-data runs yielded near-100% CER at 40 epochs. The smaller subsets supply fewer batches per epoch, so data volume and optimizer update count change together. The results represent one subset selection and one training seed.

`summary.csv` and `summary.json` record the CER measurements and provenance. The plot is available as PNG and PDF. The two experiment directories contain the training configuration, final evaluation, TensorBoard logs, and smoke checks. Reproduce the analysis using the root-level `247A_Member3_Data_Efficiency.ipynb` notebook.

[Colab output directory](https://drive.google.com/drive/folders/1meho_0H7Gg7X6i2q0vMHcr47dH8YUP4w) · [4-session weights](https://drive.google.com/drive/folders/1Qqh5q5iaEsgZWwvBSAWuDjSmTiYT_Tbs) · [8-session weights](https://drive.google.com/drive/folders/18fZQ-U_sgVBMlhVxDcCVKYg-_3eWUc-f) · [16-session reference](https://drive.google.com/file/d/1-RXbeUzomgzI7pJ1bjOLiSBmxHKfCwjH/view)
