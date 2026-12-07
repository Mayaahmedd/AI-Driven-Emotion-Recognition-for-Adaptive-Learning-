# Exp42: exp38 with engagement = level 3 only

This is exp38 (ResNet-50 + SE + 2-layer BiLSTM + temporal attention, T = 24) with **one change**: how the Engagement label is binarised.

| Label | exp38 | exp42 |
|---|---|---|
| Engagement | levels {2,3} → 1 (95.1 % of test clips positive) | level 3 → 1 (45.6 % positive) |
| Boredom, Confusion, Frustration | levels {2,3} → 1 | unchanged |

Why: under the exp38 rule almost every clip is "engaged", so a model that always answers "engaged" gets the same scores as exp38 did (test TN = 0). With level 3 only, engagement becomes a balanced, learnable task ("very high engagement" vs the rest).

Everything else is identical to exp38: hyperparameters, oversampling, thresholds grid, seed and splits. `evaluate_exp42.py` also reports per-label ROC-AUC.

## Run on Kaggle (GPU T4)

1. Upload the folder `labels/` as a new Kaggle dataset named **`daisee-labels-exp42`**. It contains `train/val/test_multilabel_exp42.csv`, built by `build_labels_exp42.py` from the official DAiSEE label files.
2. Attach both datasets to the notebook: your existing `daisee-farmes` (frames) and `daisee-labels-exp42`. Check the mount path. The scripts expect `/kaggle/input/datasets/mayaahmedd59/daisee-labels-exp42`; if Kaggle shows another path, edit `LABEL_DIR` at the top of the three scripts.
3. Upload `src_exp42/` to `/kaggle/working/FER_Project/src_exp42`, then run:

```bash
python /kaggle/working/FER_Project/src_exp42/make_balanced_csv_exp42.py
python /kaggle/working/FER_Project/src_exp42/train_exp42.py
python /kaggle/working/FER_Project/src_exp42/evaluate_exp42.py
```

4. Download `checkpoints/exp42_.../test_report.json`, `test_predictions.csv` and `train_log.json` into `results/` here. Expect roughly the same runtime as exp38.
